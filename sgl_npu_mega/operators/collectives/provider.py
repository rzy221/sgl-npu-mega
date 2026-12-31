# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# BladeRT is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Share the A5 SDK communication domains across Blade graph sessions."""

from __future__ import annotations

import ctypes
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from bladert.graph.compile.cache_paths import CACHE_ROOT

import logging
from pathlib import Path
import sys
from threading import RLock
from typing import NamedTuple
import weakref

import torch
import torch.distributed as dist
try:
    import torch_npu
except ImportError:
    torch_npu = None

from .._device import _vector_core_count, is_fatal_device_error
from .build import build_p2p_mhc_post, build_p2p_top1, build_p2p_twoshot, build_p2p_twoshot_mhc_post, build_sdk_hccl
from bladert.graph.compile.native_resources import child_vector_resources
from bladert.graph.compile.tiled_arguments import tensor_layout
from bladert.graph.ops.tiled import _toolkit

logger = logging.getLogger(__name__)
_LOCK = RLock()
_FAILED_SERVICES = []


# Config values and the SDK query enum are different namespaces.
_AIV_EXPANSION = 3
_CCU_SCHED_EXPANSION = 6
_AIV_QUERY_MODE = 1
_AIV_REDUCTIONS = {
    b'AivAllReduceSoleMeshOneShot': 'oneshot',
    b'AivAllReduceSoleMeshTwoShot': 'twoshot',
}
_MIB = 1024 * 1024
_MAX_TRANSFER_BYTES = 256 * _MIB
_CCU_BUFFER_TIERS_MIB = (32, 64, 128, 200, 256)
# Each ping-pong slot spans 2 MiB and flags stride 64 cores. Check per-core UB separately.
_P2P_MAX_BYTES = 1280 * 1024
_P2P_MAX_UB_BYTES = 248 * 1024
_P2P_BUFFER_BYTES = 6 * _MIB
_P2P_MAX_BLOCKS = 64
# Disjoint P2P Direct-Push TwoShot channel: 9 MiB symmetric buffer with static 32 KiB/core slots
# supporting up to min(2 MiB, blocks * 32 KiB) BF16 payloads across up to 64 active AIV cores and 8 ranks.
_P2P_TWOSHOT_MAX_CORE_BYTES = 32 * 1024
_P2P_TWOSHOT_MAX_BYTES = 2 * _MIB
_P2P_TWOSHOT_BUFFER_BYTES = 9 * _MIB
_P2P_TWOSHOT_MAX_BLOCKS = 64
_PROVIDERS = weakref.WeakKeyDictionary()
_REUSE_ONLY = ContextVar('native_collectives_reuse_only', default=False)
_P2P_FIXED_LANES = ContextVar('native_p2p_fixed_lanes', default=False)
_P2P_MAX_BYTES_OVERRIDE = ContextVar('native_p2p_max_bytes', default=None)
_P2P_TWOSHOT_MAX_BYTES_OVERRIDE = ContextVar('native_p2p_twoshot_max_bytes', default=0)
_CONTROL_GROUP_BINDING = ContextVar('native_collectives_control_group', default=None)


@contextmanager
def _with_context_vars(*pairs):
    tokens = [(var, var.set(val)) for var, val in pairs]
    try:
        yield
    finally:
        for var, tok in reversed(tokens):
            var.reset(tok)


def bind_control_group(device_group, cpu_group, *, verified: bool = False):
    """Bind a device ProcessGroup to its matching CPU Gloo control group in this context (supports non-WORLD TP subgroups).

    When ``verified=True``, the caller has already verified matching rank membership and order via
    cross-rank Gloo voting, so resolution returns ``cpu_group`` directly and never silently falls
    back to the device group.
    """
    return _with_context_vars((_CONTROL_GROUP_BINDING, (device_group, cpu_group, bool(verified))))


def current_p2p_policy():
    """Return the active context's P2P OneShot/TwoShot policy snapshot for TP preflight agreement."""
    return (
        _P2P_MAX_BYTES_OVERRIDE.get(),
        _P2P_TWOSHOT_MAX_BYTES_OVERRIDE.get(),
        _P2P_FIXED_LANES.get(),
    )


def override_p2p_max_bytes(max_bytes, *, p2p_twoshot_max_bytes=0):
    """Temporarily override BF16 P2P OneShot and optional TwoShot payload ceilings."""
    return _with_context_vars(
        (_P2P_MAX_BYTES_OVERRIDE, max_bytes),
        (_P2P_TWOSHOT_MAX_BYTES_OVERRIDE, int(p2p_twoshot_max_bytes)),
    )


def use_prepared_collectives(*, p2p_fixed_lanes=False, p2p_max_bytes=None, p2p_twoshot_max_bytes=None):
    """Disallow communicator initialization inside a rank-local capture."""
    pairs = [(_P2P_FIXED_LANES, p2p_fixed_lanes)]
    if p2p_max_bytes is not None:
        pairs.append((_P2P_MAX_BYTES_OVERRIDE, p2p_max_bytes))
    if p2p_twoshot_max_bytes is not None:
        pairs.append((_P2P_TWOSHOT_MAX_BYTES_OVERRIDE, int(p2p_twoshot_max_bytes)))
    pairs.append((_REUSE_ONLY, True))
    return _with_context_vars(*pairs)


def _select_ccu_buffer_mib(transfer_bytes: int) -> int:
    for tier_mib in _CCU_BUFFER_TIERS_MIB:
        if transfer_bytes <= tier_mib * _MIB:
            return tier_mib
    raise NotImplementedError('Unsupported tensor for SDK AllGather')


class CollectiveKernel(NamedTuple):
    """Compiled SDK collective kernel descriptor ready for Blade OpNode capture."""

    entry: str
    artifact: Path
    blocks: int
    resources: object
    domain: object
    inputs: list
    input_names: list[str]
    outputs: list[tuple[str, tuple[int, ...], torch.dtype]]
    workspace: tuple[int, ...] = ()
    sync_all: bool = False
    service: object = None
    fixed_vector_lanes: bool = False


class _ServiceOwner:
    def __init__(self, library, group, comm, tiling, device):
        self.library, self.group, self.device = library, group, device
        self.state = ctypes.c_void_p()
        result = library.mk_sdk_service_create(comm, tiling, len(tiling), ctypes.byref(self.state))
        if result:
            raise RuntimeError(f'SDK communication service creation failed: {result}')

    @property
    def callbacks(self):
        functions = (self.library.mk_sdk_service_begin, self.library.mk_sdk_service_end,
                     self.library.mk_sdk_service_fail)
        return (self.state.value, *(ctypes.cast(fn, ctypes.c_void_p).value for fn in functions))

    def __del__(self):
        if sys.is_finalizing():
            return
        state = getattr(self, 'state', None)
        if state and state.value:
            self.state = ctypes.c_void_p()
            try:
                with torch.npu.device(self.device):
                    result = self.library.mk_sdk_service_destroy(state)
                    if result:
                        _FAILED_SERVICES.append(self)
                        logger.error('SDK service retained after failed close (%s); worker must exit', result)
            except Exception:
                _FAILED_SERVICES.append(self)
                logger.exception('Releasing SDK communication service')


def _hccl_comm_handle(group, device) -> int:
    """Return the integer HCCL communicator handle for ``device``."""
    if isinstance(device, int):
        npu_dev, dev_idx = torch.device('npu', device), device
    else:
        npu_dev = device
        dev_idx = getattr(device, 'index', None)
        if dev_idx is None:
            dev_idx = torch.npu.current_device()
    comm = group._get_backend(npu_dev).get_hccl_comm(dev_idx)
    if not isinstance(comm, int) or isinstance(comm, bool):
        raise NotImplementedError(
            f'ProcessGroupHCCL.get_hccl_comm({dev_idx}) returned {type(comm).__name__}, expected int'
        )
    return comm


def _agree_across_ranks(group, local_error: str | None) -> list[str | None]:
    """Exchange per-rank setup errors so one failing rank never hangs peers."""
    if not dist.is_initialized() or not isinstance(group, dist.ProcessGroup):
        return [local_error]
    ctrl = _control_group(group)
    world = dist.get_world_size(ctrl)
    if world <= 1:
        return [local_error]
    outcomes = [None] * world
    dist.all_gather_object(outcomes, local_error, group=ctrl)
    return outcomes


def _aiv_setup_error(exc: Exception) -> str:
    # Classify before serialization so wrapped device errors survive the TP vote.
    severity = 'fatal' if is_fatal_device_error(exc) else 'unsupported'
    return f'{severity}: {type(exc).__name__}: {exc}'


class _Domain:
    def __init__(self, library, artifact, group, dtype, device, buffer_mib=32):
        self.group, self.dtype, self.device, self.buffer_mib = group, dtype, device, buffer_mib
        comm = _hccl_comm_handle(group, device)
        tiling = ctypes.create_string_buffer(library.mk_sdk_hccl_tiling_bytes())
        context, stage = ctypes.c_void_p(), ctypes.c_int()
        stream = torch_npu._C._npu_getCurrentRawStream(device)
        result = library.mk_sdk_hccl_prepare_tiling(comm, stream, dtype == torch.bfloat16,
            tiling, len(tiling), ctypes.byref(context), ctypes.byref(stage))
        if result or not context.value:
            raise RuntimeError(f'SDK communication context failed: stage={stage.value}, error={result}')
        self.owner = _ServiceOwner(library, group, comm, tiling, device)
        self.context = torch.tensor([context.value], dtype=torch.int64, device=f'npu:{device}')
        self.tiling = torch.tensor(list(tiling.raw), dtype=torch.uint8, device=self.context.device)
        self.identity = context.value
        name = str(dtype).removeprefix('torch.')
        entry = f'mk_sdk_allgather_{name}'
        self.artifact = artifact
        self.entry = entry
        self.facts = child_vector_resources(artifact, entry, 0)
        self.counts = {}


def _library(path):
    library = ctypes.CDLL(str(path))
    library.mk_sdk_hccl_tiling_bytes.restype = ctypes.c_size_t
    library.mk_sdk_hccl_query_mode.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
    library.mk_sdk_hccl_prepare_tiling.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_bool,
        ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_int)]
    library.mk_sdk_service_create.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
                                            ctypes.POINTER(ctypes.c_void_p)]
    library.mk_sdk_service_destroy.argtypes = [ctypes.c_void_p]
    library.mk_sdk_service_destroy.restype = ctypes.c_int
    library.mk_sdk_prepare_allreduce.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_bool,
        ctypes.c_uint32, ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_uint64)]
    library.aclrtMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    library.aclrtFree.argtypes = [ctypes.c_void_p]
    library.mk_p2p_get_bare_tgid.argtypes = [ctypes.POINTER(ctypes.c_int32)]
    library.mk_p2p_malloc.argtypes = [ctypes.c_uint64, ctypes.POINTER(ctypes.c_void_p)]
    library.mk_p2p_free.argtypes = [ctypes.c_void_p]
    library.mk_p2p_memset.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int32]
    library.mk_p2p_export.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_char_p, ctypes.c_uint64]
    library.mk_p2p_set_import_pids.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_uint64]
    library.mk_p2p_enable_peer.argtypes = [ctypes.c_int32]
    library.mk_p2p_import.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
    library.mk_p2p_close.argtypes = [ctypes.c_char_p]
    for phase in ('begin', 'end', 'fail'):
        getattr(library, 'mk_sdk_service_' + phase).argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    return library


def _same_rank_gloo(cpu, group) -> bool:
    if cpu is None:
        return False
    try:
        return (
            dist.get_backend(cpu) == "gloo"
            and dist.get_process_group_ranks(cpu) == dist.get_process_group_ranks(group)
        )
    except (AttributeError, RuntimeError, ValueError):
        return False


def _resolve_control_group(group):
    """Resolve ``(control_group, is_gloo)``; verified bindings return ``(cpu, True)`` directly without re-checking backend or falling back to the device group."""
    bound = _CONTROL_GROUP_BINDING.get()
    if bound is not None and bound[0] is group:
        cpu, verified = bound[1], bound[2]
        if verified:
            if cpu is None:
                raise RuntimeError("Verified Gloo control group binding is missing cpu_group")
            return cpu, True
        if _same_rank_gloo(cpu, group):
            return cpu, True
        # Never fall back silently to the device group if an explicit binding fails,
        # otherwise ranks can split between Gloo and HCCL and deadlock.
        raise RuntimeError("Bound Gloo control group does not match device group")
    try:
        from sglang.srt.runtime_context import get_parallel
        cpu = get_parallel().tp_group.cpu_group
    except (ImportError, AttributeError, RuntimeError):
        return group, False
    if _same_rank_gloo(cpu, group):
        return cpu, True
    return group, False


def _control_group(group):
    """Reuse the host TP control plane only for exactly the same rank order (including TP subgroups)."""
    return _resolve_control_group(group)[0]


def _gloo_control_group(group):
    """Return a confirmed CPU Gloo control group, or None if unavailable."""
    ctrl, is_gloo = _resolve_control_group(group)
    if ctrl is None:
        return None
    if not is_gloo:
        try:
            is_gloo = dist.get_backend(ctrl) == 'gloo'
        except (AttributeError, RuntimeError, TypeError, ValueError):
            is_gloo = False
    return ctrl if is_gloo else None


def _is_nd_tensor(tensor, *, device, dtype, numel=None, shape=None) -> bool:
    return (
        isinstance(tensor, torch.Tensor)
        and tensor.device == device
        and tensor.dtype == dtype
        and tensor.is_contiguous()
        and (numel is None or tensor.numel() == numel)
        and (shape is None or tuple(tensor.shape) == shape)
        and tensor_layout(tensor) == 'ND'
    )


_MHC_POST_SPECS = {
    'oneshot_row_pre4': (lambda: build_p2p_mhc_post(CACHE_ROOT, _toolkit(), row_align=True, fuse_pre4=True),
                         'mk_p2p_allreduce_mhc_row_pre4_bfloat16'),
    'oneshot_row': (lambda: build_p2p_mhc_post(CACHE_ROOT, _toolkit(), row_align=True),
                    'mk_p2p_allreduce_mhc_row_bfloat16'),
    'oneshot': (lambda: build_p2p_mhc_post(CACHE_ROOT, _toolkit()),
                'mk_p2p_allreduce_mhc_post_bfloat16'),
    'twoshot': (lambda: build_p2p_twoshot_mhc_post(CACHE_ROOT, _toolkit()),
                'mk_p2p_allreduce_push_twoshot_mhc_post_bfloat16'),
}


class NativeCollectives:
    """Share SDK domains per ProcessGroup; graphs and compilers retain their owners."""
    def __init__(self, reference_group, *, agree=None):
        # A peer can fail to load the SDK before entering the first device collective.
        try:
            self._reference_group = weakref.ref(reference_group)
            self.world = dist.get_world_size(reference_group)
            self.device = torch.npu.current_device()
            self._root = build_sdk_hccl(CACHE_ROOT, _toolkit())
            self._library = _library(self._root / 'host.so')
        except Exception:
            if agree is not None:
                agree("failed")
            raise
        if agree is not None and not agree("new"):
            raise NotImplementedError("TP ranks disagree on collective initialization")
        # P2P exchanges only host metadata. Warming WORLD or querying its
        # communicator here would allocate an otherwise unused HCCL domain.
        # The AIV and CCU paths initialize their own expansion-specific groups.
        self.aiv_allreduce = None
        logger.info('MK SDK collectives: ranks=%d, artifacts=%s', self.world, self._root)
        self.domains = {}
        self._aiv_group = None
        self._aiv_parameters = {}
        self._p2p_state = None  # False when unavailable, or dict once initialized
        self._p2p_metas = {}
        self._p2p_domain = object()
        self._p2p_twoshot_state = None  # Physically disjoint TwoShot channel
        self._p2p_twoshot_metas = {}
        self._p2p_twoshot_domain = object()
        self._p2p_top1_state = None
        self._p2p_top1_metas = {}
        self._p2p_top1_domain = object()
        self._p2p_mhc_post_binaries = {}
        self._p2p_pending_exports = []
        self._p2p_unconfirmed_exports = []
        self._p2p_pending_keys = []

    @property
    def reference_group(self):
        return self._reference_group()

    def _new_group(self, reference_group, expansion, buffer_size):
        # Complete local allocation and vote on the control plane before any HCCL collective so a single-rank failure cannot hang peers.
        warmup = options = ranks = local_err = None
        try:
            options = torch_npu._C._distributed_c10d.ProcessGroupHCCL.Options()
            options.hccl_config = {'hccl_op_expansion_mode': expansion, 'hccl_buffer_size': buffer_size}
            ranks = dist.get_process_group_ranks(reference_group)
            warmup = torch.zeros(1, dtype=torch.float32, device=f'npu:{self.device}')
        except Exception as exc:  # pylint: disable=broad-exception-caught
            local_err = exc
        ctrl = _gloo_control_group(reference_group)
        if dist.is_initialized() and ctrl is not None:
            peers = [None] * self.world
            dist.all_gather_object(peers, local_err is None, group=ctrl)
            if local_err is not None:
                raise local_err
            if not all(peers):
                raise RuntimeError('A TP peer failed local setup before HCCL communicator warmup')
        elif local_err is not None:
            raise local_err
        group = None
        warmup_err = None
        try:
            group = dist.new_group(ranks=ranks, backend='hccl', pg_options=options, use_local_synchronization=True)
            dist.all_reduce(warmup, group=group)
            torch.npu.synchronize()
        except Exception as exc:  # pylint: disable=broad-exception-caught
            warmup_err = exc
        if dist.is_initialized() and ctrl is not None:
            peers = [None] * self.world
            dist.all_gather_object(peers, warmup_err is None, group=ctrl)
            if warmup_err is not None or not all(peers):
                if group is not None:
                    dist.destroy_process_group(group)
                if warmup_err is not None:
                    raise warmup_err
                raise RuntimeError('A TP peer failed HCCL communicator warmup')
        elif warmup_err is not None:
            if group is not None:
                dist.destroy_process_group(group)
            raise warmup_err
        return group

    def _find_domain(self, dtype, transfer_bytes):
        for (dom_dtype, dom_mib), domain in sorted(self.domains.items(), key=lambda kv: kv[0][1]):
            if dom_dtype == dtype and transfer_bytes <= dom_mib * _MIB:
                return domain
        return None

    def _domain(self, dtype, reference_group, transfer_bytes, buffer_mib=None):
        with _LOCK:
            existing = self._find_domain(dtype, transfer_bytes)
            if existing is not None:
                return existing
            if _REUSE_ONLY.get():
                raise NotImplementedError('A5 AllGather communication domain was not prepared')
            selected_mib = buffer_mib if buffer_mib is not None else _select_ccu_buffer_mib(transfer_bytes)
            group = self._new_group(reference_group, _CCU_SCHED_EXPANSION, selected_mib)
            domain = None
            local_err = None
            try:
                name = str(dtype).removeprefix('torch.')
                domain = _Domain(
                    self._library, self._root / f'{name}.bin', group, dtype, self.device,
                    buffer_mib=selected_mib,
                )
            except Exception as exc:  # pylint: disable=broad-exception-caught
                local_err = f'{type(exc).__name__}: {exc}'
            outcomes = _agree_across_ranks(reference_group, local_err)
            if any(err is not None for err in outcomes):
                domain = None
                dist.destroy_process_group(group)
                raise NotImplementedError(
                    f'SDK CCU AllGather domain initialization failed across ranks: {outcomes}'
                )
            self.domains[(dtype, selected_mib)] = domain
            return domain

    def _agree_domain_tier(self, group, dtype, eligible, transfer_bytes, device) -> int:
        local_tier = 0
        if eligible and transfer_bytes <= _MAX_TRANSFER_BYTES:
            local_tier = _select_ccu_buffer_mib(transfer_bytes)
        ref_fn = getattr(self, "_reference_group", None)
        is_ref = ref_fn is None or group is ref_fn()
        if (self._find_domain(dtype, transfer_bytes) is None and not _REUSE_ONLY.get() and is_ref
                and dist.is_initialized() and isinstance(group, dist.ProcessGroup)):
            # Prefer negotiating the CCU tier on the CPU Gloo control plane; verified bindings go straight to Gloo and never fall back to HCCL (H3).
            ctrl = _gloo_control_group(group)
            if ctrl is not None:
                peers = [None] * self.world
                dist.all_gather_object(peers, int(local_tier), group=ctrl)
                if any(tier is None or tier <= 0 for tier in peers):
                    raise NotImplementedError('Unsupported tensor for SDK AllGather')
                return max(peers)
            # Fallback when Gloo is unavailable: run all_reduce on CPU if a non-device control group exists.
            control = _control_group(group)
            state = torch.tensor(
                [1 if local_tier > 0 else 0, -local_tier],
                dtype=torch.int64,
                device=device if control is group else "cpu",
            )
            dist.all_reduce(state, op=dist.ReduceOp.MIN, group=control)
            if int(state[0].item()) <= 0:
                raise NotImplementedError('Unsupported tensor for SDK AllGather')
            return -int(state[1].item())
        if local_tier <= 0:
            raise NotImplementedError('Unsupported tensor for SDK AllGather')
        return local_tier

    @classmethod
    def supports_group(cls, group):
        if (not torch.npu.get_device_name().startswith('Ascend950')
                or dist.get_world_size(group) not in (2, 4, 8)):
            return False
        backend = group._get_backend(torch.device('npu', torch.npu.current_device()))
        return (type(backend) is torch_npu._C._distributed_c10d.ProcessGroupHCCL
                and hasattr(backend, 'get_hccl_comm'))

    @classmethod
    def create(cls, group, *, agree=None):
        """Optionally coordinate local SDK readiness before the first HCCL warmup."""
        if _REUSE_ONLY.get():
            with _LOCK:
                return _PROVIDERS.get(group, {}).get(torch.npu.current_device())
        try:
            supported = cls.supports_group(group)
            device = torch.npu.current_device() if supported else None
        except Exception:
            if agree is not None:
                agree("failed")
            raise
        if not supported:
            if agree is not None:
                agree("unsupported")
            return None
        with _LOCK:
            # CCU contexts belong to the process group and survive graph eviction.
            providers = _PROVIDERS.setdefault(group, {})
            if device not in providers:
                providers[device] = cls(group) if agree is None else cls(group, agree=agree)
            elif agree is not None:
                # A cached domain skips TP setup. All ranks must skip the same collectives.
                cached = providers[device]
                if not agree(("cached", cached._aiv_group is not None, sorted(map(str, cached.domains)),
                              type(cached._p2p_state).__name__, type(cached._p2p_twoshot_state).__name__,
                              type(cached._p2p_top1_state).__name__)):
                    return None
            return providers[device]

    def _eligible(self, tensor, group):
        return (group is self.reference_group and type(tensor) is torch.Tensor
                and not torch.is_grad_enabled() and not tensor.requires_grad
                and not tensor.is_conj() and not tensor.is_neg()
                and tensor.device.type == 'npu' and tensor.device.index == self.device
                and tensor.dtype in (torch.bfloat16, torch.float32) and tensor.is_contiguous() and tensor.numel() > 0
                and tensor.numel() * tensor.element_size() <= _MAX_TRANSFER_BYTES
                and tensor_layout(tensor) == 'ND')

    def _cleanup_p2p(self, local_ptr=None, imported_keys=(), *, record_pending: bool = False) -> bool:
        has_export = bool(getattr(local_ptr, 'value', None))
        keys = list(imported_keys)
        if not has_export and not keys:
            return True
        lib = getattr(self, '_library', None)
        if lib is None:
            if record_pending:
                self._retain_pending_p2p(local_ptr if has_export else None, keys)
            return False
        npu = getattr(torch, 'npu', None)
        is_initialized = getattr(npu, 'is_initialized', None)
        pending_keys = list(keys)
        remaining_keys, remaining_ptr, ok = [], local_ptr if has_export else None, True
        try:
            ctx = npu.device(self.device) if callable(is_initialized) and is_initialized() else nullcontext()
            with ctx:
                while pending_keys:
                    key = pending_keys.pop(0)
                    try:
                        if lib.mk_p2p_close(key) != 0:
                            remaining_keys.append(key)
                            ok = False
                    except Exception:
                        remaining_keys.append(key)
                        ok = False
                if has_export:
                    try:
                        if lib.mk_p2p_free(local_ptr) == 0:
                            remaining_ptr = None
                        else:
                            ok = False
                    except Exception:
                        ok = False
        except Exception:
            # Retain only keys not yet attempted; never re-queue already closed keys.
            remaining_keys.extend(pending_keys)
            ok = False
        if not ok:
            if record_pending:
                self._retain_pending_p2p(remaining_ptr, remaining_keys)
            logger.warning('[sgl_npu_mega] MK P2P cleanup failed on NPU %s', self.device)
        return ok

    def _retain_pending_p2p(self, local_ptr=None, imported_keys=(), *, unconfirmed_export: bool = False) -> None:
        if imported_keys:
            pending_keys = self.__dict__.setdefault('_p2p_pending_keys', [])
            for key in imported_keys:
                if key not in pending_keys:
                    pending_keys.append(key)
        if bool(getattr(local_ptr, 'value', None)):
            attr = '_p2p_unconfirmed_exports' if unconfirmed_export else '_p2p_pending_exports'
            target = self.__dict__.setdefault(attr, [])
            if all(getattr(p, 'value', None) != local_ptr.value for p in target):
                target.append(local_ptr)

    def close(self) -> None:
        # Collect active channels and previously failed pending handles, release each, and retain failures for retry.
        # Exports in _p2p_unconfirmed_exports whose peer imports were not confirmed closed are never freed in close() to prevent remote use-after-free.
        pending_keys = list(self.__dict__.get('_p2p_pending_keys', ()))
        pending_exports = list(self.__dict__.get('_p2p_pending_exports', ()))
        if '_p2p_pending_keys' in self.__dict__:
            self._p2p_pending_keys = []
        if '_p2p_pending_exports' in self.__dict__:
            self._p2p_pending_exports = []
        for state_attr, metas_attr in (('_p2p_state', '_p2p_metas'), ('_p2p_twoshot_state', '_p2p_twoshot_metas'),
                                       ('_p2p_top1_state', '_p2p_top1_metas')):
            state = getattr(self, state_attr, None)
            if isinstance(state, dict):
                setattr(self, state_attr, False)
                getattr(self, metas_attr, {}).clear()
                self._cleanup_p2p(state.get('local_ptr'), state.get('imported_keys', ()), record_pending=True)
        if pending_keys:
            self._cleanup_p2p(None, pending_keys, record_pending=True)
        for ptr in pending_exports:
            self._cleanup_p2p(ptr, (), record_pending=True)
        unconfirmed = self.__dict__.get('_p2p_unconfirmed_exports', ())
        if unconfirmed:
            logger.warning(
                '[sgl_npu_mega] MK P2P close skipped %d export(s) with unconfirmed peer import close on NPU %s',
                len(unconfirmed), self.device,
            )

    def __del__(self) -> None:
        if sys.is_finalizing():
            return
        try:
            self.close()
        except Exception:
            pass

    def _init_p2p_channel(self, group, *, state_attr, artifact_resolver, entry, buffer_bytes, label):
        current = getattr(self, state_attr, False)
        if current is False:
            return None
        if current is not None:
            return current
        if _REUSE_ONLY.get():
            return None
        lib = self._library
        group = _control_group(group)
        rank = dist.get_rank(group)
        local_ptr = ctypes.c_void_p()
        imported_keys = []

        def _exchange(local):
            peers = [None] * self.world
            try:
                dist.all_gather_object(peers, local, group=group)
            except Exception as exc:
                logger.info('[sgl_npu_mega] MK %s setup exchange failed: %s', label, type(exc).__name__)
                return None
            return peers

        def _abort(*, free_export=True, failed_stage=None, local_closed=None):
            setattr(self, state_attr, False)
            if free_export:
                self._cleanup_p2p(local_ptr, record_pending=True)
            else:
                self._retain_pending_p2p(local_ptr, unconfirmed_export=True)
                logger.warning(
                    '[sgl_npu_mega] MK P2P channel disabled, retaining export after incomplete TP rollback: '
                    'rank=%d device=%s channel=%s buffer_bytes=%d stage=%s imported_peers=%d '
                    'local_closed=%s close_confirmed=%s',
                    rank, self.device, entry, buffer_bytes, failed_stage, len(imported_keys),
                    local_closed, free_export,
                )
            return None

        # Even a failed rank must join the same status exchange after leaving its device context.
        # Explicit CANN 9.2.0 unsupported-feature return codes (safe to downgrade to HCCL across ranks);
        # fatal device errors such as ACL_ERROR_UNINITIALIZE(100001) and ACL_ERROR_RT_MEMORY_ALLOCATION(207001) must propagate across the group.
        unsupported_rcs = frozenset({200001, 200006, 207000, 207021})
        # aclrtDeviceEnablePeerAccess only tolerates success and the official already-enabled codes (100002 / 207015).
        peer_already_enabled_rcs = frozenset({0, 100002, 207015})

        def _check_p2p_rc(op_name: str, rc: int) -> None:
            if rc == 0:
                return
            if rc in unsupported_rcs:
                raise NotImplementedError(f'{op_name} unsupported (rc={rc})')
            raise RuntimeError(f'aclrt {op_name} failed (rc={rc})')

        def _run_stage(stage_name, fn, *, ok_pred=lambda x: x is True, fail_val=False, fatal_val='fatal',
                       is_fatal_item=lambda x: x == 'fatal', on_fail=None):
            fatal_exc = None
            val = fail_val
            try:
                val = fn()
            except Exception as exc:
                if is_fatal_device_error(exc):
                    fatal_exc = exc
                    val = fatal_val
                logger.info('[sgl_npu_mega] MK %s %s failed on rank=%d: %s', label, stage_name, rank, exc)
            peers = _exchange(val)
            if peers is not None and all(ok_pred(item) for item in peers):
                return peers
            if on_fail is not None:
                on_fail(peers)
            else:
                _abort()
            if fatal_exc is not None or (peers is not None and any(is_fatal_item(item) for item in peers)):
                raise RuntimeError(f'MK {label} fatal device error during {stage_name}') from fatal_exc
            return None

        artifact = metadata = my_key = None

        def _stage_export():
            nonlocal artifact, metadata, my_key
            artifact = artifact_resolver()
            if artifact is None or not artifact.is_file() or not hasattr(lib, 'mk_p2p_malloc'):
                raise NotImplementedError('P2P binary or IPC symbols unavailable')
            metadata = child_vector_resources(artifact, entry, 0)
            with torch._C._DisableTorchDispatch(), torch.npu.device(self.device):
                _check_p2p_rc('mk_p2p_malloc', int(lib.mk_p2p_malloc(buffer_bytes, ctypes.byref(local_ptr))))
                _check_p2p_rc('mk_p2p_memset', int(lib.mk_p2p_memset(local_ptr, buffer_bytes, 0)))
                key_buf = ctypes.create_string_buffer(65)
                _check_p2p_rc('mk_p2p_export', int(lib.mk_p2p_export(local_ptr, buffer_bytes, key_buf, 65)))
                bare = ctypes.c_int32()
                _check_p2p_rc('mk_p2p_get_bare_tgid', int(lib.mk_p2p_get_bare_tgid(ctypes.byref(bare))))
                my_key = key_buf.value
            return (True, bare.value, int(self.device), my_key)

        all_info = _run_stage(
            'local export', _stage_export,
            ok_pred=lambda item: item is not None and item[0],
            fail_val=(False,), fatal_val=(False, 'fatal'),
            is_fatal_item=lambda item: item is not None and len(item) == 2 and item[1] == 'fatal',
        )
        if all_info is None:
            return None

        # Authorize every rank before any peer imports.
        def _stage_pids():
            with torch._C._DisableTorchDispatch(), torch.npu.device(self.device):
                all_pids = (ctypes.c_int32 * self.world)(*[p for _, p, _, _ in all_info])
                _check_p2p_rc('mk_p2p_set_import_pids', int(lib.mk_p2p_set_import_pids(my_key, all_pids, self.world)))
            return True

        if _run_stage('PID setup', _stage_pids) is None:
            return None

        peer_ptrs = []

        def _stage_import():
            with torch._C._DisableTorchDispatch(), torch.npu.device(self.device):
                for r in range(self.world):
                    if r == rank:
                        peer_ptrs.append(local_ptr.value)
                    else:
                        _, _, peer_dev, peer_key = all_info[r]
                        rc_peer = int(lib.mk_p2p_enable_peer(peer_dev))
                        if rc_peer not in peer_already_enabled_rcs:
                            _check_p2p_rc(f'mk_p2p_enable_peer(dev={peer_dev})', rc_peer)
                        elif rc_peer != 0:
                            logger.debug('[sgl_npu_mega] mk_p2p_enable_peer(dev=%d) already enabled (rc=%d)', peer_dev, rc_peer)
                        ptr = ctypes.c_void_p()
                        _check_p2p_rc(f'mk_p2p_import(peer={r}, enable_peer_rc={rc_peer})', int(lib.mk_p2p_import(peer_key, ctypes.byref(ptr))))
                        imported_keys.append(peer_key)
                        peer_ptrs.append(ptr.value)
            return True

        def _rollback_imports(import_oks):
            # Peers may hold imports even when local initialization failed.
            closed = self._cleanup_p2p(imported_keys=imported_keys, record_pending=True)
            close_oks = _exchange(closed) if import_oks is not None else None
            _abort(
                failed_stage='import_exchange' if import_oks is None else 'close_exchange',
                local_closed=closed, free_export=close_oks is not None and all(close_oks),
            )

        if _run_stage('peer import', _stage_import, on_fail=_rollback_imports) is None:
            return None

        state = {
            'rank': rank,
            'local_ptr': local_ptr,
            'peer_ptrs': peer_ptrs,
            'imported_keys': imported_keys,
            'artifact': artifact,
            'entry': entry,
            'resources': metadata,
        }
        setattr(self, state_attr, state)
        logger.info('[sgl_npu_mega] MK %s enabled: ranks=%d, rank=%d', label, self.world, rank)
        return state

    def _ensure_p2p(self, group):
        return self._init_p2p_channel(
            group,
            state_attr='_p2p_state',
            artifact_resolver=lambda: self._root / 'p2p_allreduce_bfloat16.bin',
            entry='mk_p2p_allreduce_bfloat16',
            buffer_bytes=_P2P_BUFFER_BYTES,
            label='P2P AllReduce',
        )

    def prepare_p2p_top1(self, group, rows, device):
        """Establish the P2P top-1 channel after group-wide eligibility voting; capture only binds live inputs (1..16 rows)."""
        if self.world != 8 or group is not self.reference_group or not 1 <= rows <= 16:
            return None
        state = self._init_p2p_channel(
            group, state_attr='_p2p_top1_state',
            artifact_resolver=lambda: build_p2p_top1(CACHE_ROOT, _toolkit()),
            entry='mk_p2p_top1_allgather_select', buffer_bytes=4096, label='Draft P2P Top1',
        )
        if state is None:
            return None
        meta = self._p2p_meta(state, self._p2p_top1_metas, rows, 1, device)
        return CollectiveKernel(
            entry=state['entry'], artifact=state['artifact'], blocks=1, fixed_vector_lanes=False,
            resources=state['resources'], domain=self._p2p_top1_domain,
            inputs=[meta], input_names=['meta', 'scores', 'ids'], outputs=[('tokens', (rows,), torch.int64)],
        )

    def _ensure_p2p_twoshot(self, group):
        return self._init_p2p_channel(
            group,
            state_attr='_p2p_twoshot_state',
            artifact_resolver=lambda: build_p2p_twoshot(CACHE_ROOT, _toolkit()),
            entry='mk_p2p_allreduce_push_twoshot_bfloat16',
            buffer_bytes=_P2P_TWOSHOT_BUFFER_BYTES,
            label='P2P Direct-Push TwoShot AllReduce',
        )

    def _p2p_meta(self, state, metas, numel, blocks, device):
        """Cache symmetric-memory metadata tensors for P2P kernels by (numel, blocks, device)."""
        meta_key = (numel, blocks, device)
        meta = metas.get(meta_key)
        if meta is None:
            padded_peers = [*state['peer_ptrs'], *([0] * (8 - self.world))]
            meta = torch.tensor(
                [*padded_peers, state['rank'], numel, blocks, self.world, 0, 0, 0, 0],
                dtype=torch.int64, device=device,
            )
            metas[meta_key] = meta
        return meta

    def _p2p_channel_state(self, group, channel: str):
        state = self._ensure_p2p(group) if channel == 'oneshot' else self._ensure_p2p_twoshot(group)
        if state is None:
            return None, None, None, False
        if channel == 'oneshot':
            return state, self._p2p_metas, self._p2p_domain, _P2P_FIXED_LANES.get()
        return state, self._p2p_twoshot_metas, self._p2p_twoshot_domain, True

    def _p2p_kernel(self, state, metas, domain, source, blocks, *, fixed_vector_lanes):
        meta = self._p2p_meta(state, metas, source.numel(), blocks, source.device)
        return CollectiveKernel(
            entry=state['entry'], artifact=state['artifact'], blocks=blocks,
            resources=state['resources'], domain=domain,
            inputs=[meta, source], input_names=['meta', 'source'],
            outputs=[('sum', source.shape, source.dtype)], sync_all=False,
            fixed_vector_lanes=fixed_vector_lanes,
        )

    @staticmethod
    def _p2p_oneshot_ub_fits(numel, blocks, world):
        # Mirror p2p_allreduce.cpp.in: flags, eight poll slots, BF16 peers and two FP32 chunks.
        total_vec = numel // 16
        # All launched cores must advance their ping-pong epochs together.
        if blocks <= 0 or total_vec < blocks:
            return False
        max_chunk = ((total_vec + blocks - 1) // blocks) * 16
        ub_bytes = 64 + 8 * 64 + (2 * world + 8) * max_chunk
        return ub_bytes <= _P2P_MAX_UB_BYTES

    @classmethod
    def p2p_channel(cls, source, blocks, world, *, mhc_post=False):
        """Select a candidate without touching IPC so preflight can check its runtime requirements."""
        payload_bytes = source.numel() * source.element_size()
        p2p_limit = _P2P_MAX_BYTES_OVERRIDE.get()
        p2p_blocks = blocks
        if p2p_limit is None or (
                mhc_post and blocks > _P2P_MAX_BLOCKS and world == 8 and len(source.shape) == 2
                and 4 <= source.shape[0] <= 8 and source.shape[1] == 4096):
            # Small TP8 MhcPost can use ordinary OneShot within the 64 flag slots.
            p2p_blocks = min(blocks, _P2P_MAX_BLOCKS)
        effective_p2p_max = _P2P_MAX_BYTES if p2p_limit is None else min(_P2P_MAX_BYTES, int(p2p_limit))
        if (source.dtype == torch.bfloat16 and source.numel() % 16 == 0
                and payload_bytes <= effective_p2p_max
                and p2p_blocks <= _P2P_MAX_BLOCKS
                and cls._p2p_oneshot_ub_fits(source.numel(), p2p_blocks, world)):
            return 'oneshot', p2p_blocks
        twoshot_limit = _P2P_TWOSHOT_MAX_BYTES_OVERRIDE.get()
        effective_twoshot_max = (
            min(int(twoshot_limit), _P2P_TWOSHOT_MAX_BYTES, blocks * _P2P_TWOSHOT_MAX_CORE_BYTES)
            if twoshot_limit > 0 else 0
        )
        rank_stride = _P2P_TWOSHOT_MAX_CORE_BYTES // world if world > 0 else 0
        if (effective_twoshot_max > 0
                and source.dtype == torch.bfloat16
                and 2 <= world <= 8
                and 0 < blocks <= _P2P_TWOSHOT_MAX_BLOCKS
                and payload_bytes > effective_p2p_max
                and payload_bytes <= effective_twoshot_max
                and source.numel() % (blocks * world * 16) == 0
                and (payload_bytes // (blocks * world)) <= rank_stride):
            return 'twoshot', blocks
        # An uneven rank split can still fit the OneShot hardware budget.
        if (effective_twoshot_max > 0
                and effective_p2p_max > 0
                and source.dtype == torch.bfloat16
                and effective_p2p_max < payload_bytes <= min(_P2P_MAX_BYTES, effective_twoshot_max)
                and p2p_blocks <= _P2P_MAX_BLOCKS
                and source.numel() % 16 == 0
                and cls._p2p_oneshot_ub_fits(source.numel(), p2p_blocks, world)):
            return 'oneshot', p2p_blocks
        return None, blocks

    def _resolve_mhc_post_binary(self, channel: str):
        binaries = self.__dict__.setdefault('_p2p_mhc_post_binaries', {})
        if channel in binaries:
            return binaries[channel]
        if _REUSE_ONLY.get():
            return None
        builder, entry = _MHC_POST_SPECS.get(channel, _MHC_POST_SPECS['twoshot'])
        try:
            artifact = builder()
            if artifact is None or not artifact.is_file():
                binaries[channel] = None
                return None
            metadata = child_vector_resources(artifact, entry, 0)
        except Exception as exc:
            if is_fatal_device_error(exc):
                raise
            logger.info('[sgl_npu_mega] MK P2P %s MhcPost binary unavailable: %s', channel, exc)
            binaries[channel] = None
            return None
        resolved = (artifact, entry, metadata)
        binaries[channel] = resolved
        return resolved

    def prepare_mhc_post(self, source):
        """Prewarm and return the resolved P2P OneShot/TwoShot MhcPost binary descriptor, or None."""
        blocks = _vector_core_count(self.device)
        channel, p2p_blocks = self.p2p_channel(source, blocks, self.world, mhc_post=True)
        if channel not in ('oneshot', 'twoshot'):
            return None
        use_blocks = p2p_blocks if channel == 'oneshot' else blocks
        if not self._mhc_post_ub_fits(channel, source.numel(), use_blocks, self.world):
            return None
        with _LOCK:
            return self._resolve_mhc_post_binary(channel)

    @staticmethod
    def _mhc_post_ub_fits(channel: str, numel: int, blocks: int, world: int) -> bool:
        if channel in ('oneshot_row', 'oneshot_row_pre4'):
            # Supports 4..8 rows (max 512 elems/core); RowAlign uses the register epilogue only and allocates no fallback FP32 buffers.
            if (blocks, world) != (64, 8) or numel % 4096 != 0 or not (4 <= numel // 4096 <= 8):
                return False
            ub_bytes = 64 + 8 * 64 + 256 + 128 + (2 * world + 8) * 512 + 4 * 512 * 2
            if channel == 'oneshot_row_pre4':
                ub_bytes += 16 * 512 * 4 + (16 + 24 + 64) * 4
            return ub_bytes <= _P2P_MAX_UB_BYTES
        if blocks <= 0 or numel <= 0 or numel % 4096 != 0:
            return False
        if channel == 'oneshot':
            total_vec = numel // 16
            active_blocks = min(total_vec, blocks)
            if active_blocks <= 0:
                return False
            max_chunk = ((total_vec + active_blocks - 1) // active_blocks) * 16
            if (max_chunk + 4095) // 4096 + 1 > 4:
                return False
            # Mirrors p2p_allreduce.cpp.in -DMK_FUSE_MHC_POST (x_ub BF16 + tile buffers, kTileElems=512).
            ub_bytes = 64 + 8 * 64 + 256 + 128 + (2 * world + 8 + 8) * max_chunk + (4 * 512 * 4 + 4 * 512 * 2 + 512 * 4)
            return ub_bytes <= _P2P_MAX_UB_BYTES
        # TwoShot: numel % (blocks * world * 16) == 0 already verified by p2p_channel.
        chunk = numel // blocks
        sub = chunk // world
        if (chunk + 4095) // 4096 + 1 > 4:
            return False
        # Mirrors p2p_allreduce_twoshot.cpp.in -DMK_FUSE_MHC_POST (x_ub BF16 + tile buffers, kTileElems=1024).
        ub_bytes = (
            64 + 8 * 64 + 256 + 128
            + 2 * chunk * 2 + 2 * sub * 4
            + 4 * chunk * 2
            + (4 * 1024 * 4 + 4 * 1024 * 2 + 1024 * 4)
        )
        return ub_bytes <= _P2P_MAX_UB_BYTES

    def prepare_mhc_row_align(self, source, *, fuse_pre4: bool = False):
        # Verify before capture that all cores on the channel can execute this layout to prevent mid-graph tiling changes.
        variant = 'oneshot_row_pre4' if fuse_pre4 else 'oneshot_row'
        if (self.world != 8 or source.ndim != 2 or not (4 <= int(source.shape[0]) <= 8)
                or int(source.shape[1]) != 4096 or source.dtype != torch.bfloat16
                or self.p2p_channel(source, _vector_core_count(self.device), self.world) != ('oneshot', 64)
                or not self._mhc_post_ub_fits(variant, source.numel(), 64, self.world)):
            return None
        with _LOCK:
            return self._resolve_mhc_post_binary(variant)

    def prepare_all_reduce_mhc_post(self, source, residual, h_res, h_post, group, *, row_align=False, next_phi=None):
        """Prepare fused P2P AllReduce + 4-stream MhcPost sharing the existing P2P IPC channel."""
        if not self._eligible(source, group):
            raise NotImplementedError('Fused AllReduce+MhcPost requires an eligible P2P BF16 tensor')
        if source.dtype != torch.bfloat16 or source.ndim != 2 or source.shape[1] != 4096:
            raise NotImplementedError('Fused AllReduce+MhcPost requires [rows, 4096] BF16 hidden')
        rows, dev = int(source.shape[0]), source.device
        if not (
            _is_nd_tensor(residual, device=dev, dtype=torch.bfloat16, numel=rows * 4 * 4096)
            and _is_nd_tensor(h_res, device=dev, dtype=torch.float32, numel=rows * 16)
            and _is_nd_tensor(h_post, device=dev, dtype=torch.float32, numel=rows * 4)
        ):
            raise NotImplementedError('Fused AllReduce+MhcPost tensor shapes/dtypes unsupported')
        blocks = _vector_core_count(self.device)
        channel, p2p_blocks = self.p2p_channel(source, blocks, self.world, mhc_post=True)
        if channel not in ('oneshot', 'twoshot'):
            raise NotImplementedError('Fused AllReduce+MhcPost requires active P2P OneShot or TwoShot channel')
        use_blocks = p2p_blocks if channel == 'oneshot' else blocks
        if not self._mhc_post_ub_fits(channel, source.numel(), use_blocks, self.world):
            raise NotImplementedError('Fused AllReduce+MhcPost exceeds per-core UB budget')
        with _LOCK:
            state, metas, domain, fixed = self._p2p_channel_state(group, channel)
            if state is None:
                raise NotImplementedError('P2P symmetric channel unavailable for fused AllReduce+MhcPost')
            if row_align:
                row_ok = (
                    fixed and channel == 'oneshot' and 4 <= rows <= 8
                    and self.world == 8 and blocks == use_blocks == 64
                )
                if not row_ok:
                    raise NotImplementedError('Row-aligned AllReduce+MhcPost requires fixed-lane TP8 64-core OneShot 4..8 rows')
                if next_phi is not None:
                    if not (
                        _is_nd_tensor(next_phi, device=dev, dtype=torch.float32, shape=(24, 16384))
                        and self._mhc_post_ub_fits('oneshot_row_pre4', source.numel(), use_blocks, self.world)
                    ):
                        raise NotImplementedError('Pre4-fused Row-aligned AllReduce+MhcPost inputs or UB unsupported')
                    variant, use_pre4 = 'oneshot_row_pre4', True
                else:
                    if not self._mhc_post_ub_fits('oneshot_row', source.numel(), use_blocks, self.world):
                        raise NotImplementedError('Row-aligned AllReduce+MhcPost exceeds per-core UB budget')
                    variant, use_pre4 = 'oneshot_row', False
            else:
                if next_phi is not None:
                    raise NotImplementedError('Pre4 fusion requires row_align=True')
                variant, use_pre4 = channel, False
            # Never unilaterally downgrade across incompatible P2P variants (e.g. oneshot_row_pre4 -> oneshot_row -> oneshot),
            # because they share flag slots with different per-core tiling or Direct-Push/Pull offsets.
            resolved = self._resolve_mhc_post_binary(variant)
            if resolved is None:
                raise NotImplementedError(f'Fused AllReduce+MhcPost binary unavailable for variant={variant}')
            artifact, entry, resources = resolved
            meta = self._p2p_meta(state, metas, source.numel(), use_blocks, source.device)
        inputs = [meta, source, residual.view(rows, 4, 4096), h_res.view(rows, 4, 4), h_post.view(rows, 4)]
        input_names = ['meta', 'source', 'residual', 'h_res', 'h_post']
        outputs = [('y', (rows, 4, 4096), torch.bfloat16)]
        if use_pre4:
            inputs.append(next_phi)
            input_names.append('phi')
            outputs.append(('pre_partials', (rows, 16, 8), torch.float32))
        return CollectiveKernel(
            entry=entry, artifact=artifact, blocks=use_blocks, resources=resources, domain=domain,
            inputs=inputs, input_names=input_names, outputs=outputs, sync_all=False, fixed_vector_lanes=fixed,
        )

    def prepare_all_reduce(self, source, group, *, prepare_mhc_post: bool = False):
        if not self._eligible(source, group):
            raise NotImplementedError('A5 static AllReduce requires a supported tensor and HCCL AIV policy')
        blocks = _vector_core_count(self.device)
        payload_bytes = source.numel() * source.element_size()
        channel, p2p_blocks = self.p2p_channel(source, blocks, self.world, mhc_post=prepare_mhc_post)
        if channel in ('oneshot', 'twoshot'):
            use_blocks = p2p_blocks if channel == 'oneshot' else blocks
            with _LOCK:
                state, metas, domain, fixed = self._p2p_channel_state(group, channel)
                if state is not None:
                    if prepare_mhc_post and not _REUSE_ONLY.get():
                        self._resolve_mhc_post_binary(channel)
                    return self._p2p_kernel(state, metas, domain, source, use_blocks, fixed_vector_lanes=fixed)
        elif blocks > _P2P_MAX_BLOCKS and (_P2P_MAX_BYTES_OVERRIDE.get() or _P2P_TWOSHOT_MAX_BYTES_OVERRIDE.get()):
            logger.debug(
                'MK P2P override declined: blocks=%d exceeds fixed lane limit=%d, falling back to SDK AllReduce',
                blocks, _P2P_MAX_BLOCKS,
            )
        if self.aiv_allreduce is False:
            raise NotImplementedError('A5 static AllReduce requires a supported tensor and HCCL AIV policy')
        # Keep all lanes resident for SDK synchronization; only the data work
        # uses fewer lanes for medium TP8 BF16 messages.
        compute_blocks = 32 if (blocks == 64 and self.world == 8 and source.dtype == torch.bfloat16
                                and 48 * 1024 <= payload_bytes <= 384 * 1024) else blocks
        key = (source.dtype, source.numel(), blocks, compute_blocks)
        with _LOCK, torch.npu.device(source.device):
            if key in self._aiv_parameters:
                descriptor, entry, blocks, artifact, metadata, aiv_group = self._aiv_parameters[key]
                return CollectiveKernel(
                    entry=entry, artifact=artifact, blocks=blocks, resources=metadata, domain=aiv_group,
                    inputs=[descriptor, source], input_names=['context', 'source'],
                    outputs=[('sum', source.shape, source.dtype)], sync_all=True,
                )
            if self.aiv_allreduce is False:
                raise NotImplementedError('A5 static AllReduce requires HCCL AIV expansion on _aiv_group')
            if _REUSE_ONLY.get():
                raise NotImplementedError('A5 AllReduce tensor parameters were not prepared')
            if self._aiv_group is None:
                # Lite and ordinary HCCL replay have separate flag sequences.
                aiv_group = self._new_group(group, _AIV_EXPANSION, 32)
                mode = ctypes.c_int(-1)
                result = -1
                local_err = local_exc = None
                try:
                    aiv_comm = _hccl_comm_handle(aiv_group, source.device)
                    result = self._library.mk_sdk_hccl_query_mode(aiv_comm, ctypes.byref(mode))
                    if result != 0 or mode.value != _AIV_QUERY_MODE:
                        local_err = f'aiv_mode={mode.value}, query_result={result}'
                except Exception as exc:  # pylint: disable=broad-exception-caught
                    local_exc = exc
                    local_err = _aiv_setup_error(exc)
                outcomes = _agree_across_ranks(group, local_err)
                if any(err is not None for err in outcomes):
                    dist.destroy_process_group(aiv_group)
                    self.aiv_allreduce = False
                    if any(err and err.startswith('fatal:') for err in outcomes):
                        raise RuntimeError(f'SDK AIV AllReduce mode query failed across ranks: {outcomes}') from local_exc
                    logger.info('MK SDK AIV AllReduce disabled: ranks=%d, outcomes=%s',
                                self.world, outcomes)
                    raise NotImplementedError('A5 static AllReduce requires HCCL AIV expansion on _aiv_group')
                self._aiv_group = aiv_group
                self.aiv_allreduce = True
                logger.info('MK SDK AIV AllReduce enabled: ranks=%d, aiv_mode=%d',
                            self.world, mode.value)
            context, size = ctypes.c_void_p(), ctypes.c_uint64()
            algorithm = ctypes.create_string_buffer(256)
            library = self._library
            descriptor = entry = artifact = metadata = None
            local_err = local_exc = None
            try:
                try:
                    comm = _hccl_comm_handle(self._aiv_group, source.device)
                    result = library.mk_sdk_prepare_allreduce(comm, key[1], key[0] == torch.bfloat16,
                        compute_blocks, algorithm, ctypes.byref(context), ctypes.byref(size))
                    if result or not context.value or not size.value:
                        raise RuntimeError(f'SDK AllReduce preparation failed: error={result}, algorithm={algorithm.value!r}')
                    scheme = _AIV_REDUCTIONS.get(algorithm.value)
                    suffix = f'{scheme}_{str(source.dtype).removeprefix("torch.")}'
                    artifact = self._root / f'allreduce_{suffix}.bin'
                    if scheme is None or not artifact.is_file():
                        raise NotImplementedError(f'Missing SDK AllReduce device object for {algorithm.value!r}, {source.dtype}')
                    descriptor = torch.empty(size.value, dtype=torch.uint8, device=source.device)
                    # aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_DEVICE
                    result = library.aclrtMemcpy(descriptor.data_ptr(), size.value, context, size.value, 3)
                    if result:
                        raise RuntimeError(f'aclrtMemcpy for SDK AllReduce parameters failed: {result}')
                    entry = f'mk_sdk_allreduce_{suffix}'
                    metadata = child_vector_resources(artifact, entry, 0)
                finally:
                    if context.value and (result := library.aclrtFree(context)):
                        raise RuntimeError(f'aclrtFree for SDK AllReduce parameters failed: {result}')
            except Exception as exc:  # pylint: disable=broad-exception-caught
                local_exc = exc
                local_err = _aiv_setup_error(exc)
            outcomes = _agree_across_ranks(group, local_err)
            if any(err is not None for err in outcomes):
                if any(err and err.startswith('fatal:') for err in outcomes):
                    raise RuntimeError(f'SDK AIV AllReduce preparation failed across ranks: {outcomes}') from local_exc
                raise NotImplementedError(f'SDK AIV AllReduce preparation failed across ranks: {outcomes}')
            self._aiv_parameters[key] = descriptor, entry, blocks, artifact, metadata, self._aiv_group
            return CollectiveKernel(
                entry=entry, artifact=artifact, blocks=blocks, resources=metadata, domain=self._aiv_group,
                inputs=[descriptor, source], input_names=['context', 'source'],
                outputs=[('sum', source.shape, source.dtype)], sync_all=True,
            )

    def prepare_all_gather(self, source, group):
        eligible = self._eligible(source, group)
        size = source.numel() if hasattr(source, "numel") else 0
        elem_size = source.element_size() if hasattr(source, "element_size") else 0
        transfer_bytes = self.world * size * elem_size
        tier_mib = self._agree_domain_tier(
            group, source.dtype, eligible, transfer_bytes, source.device,
        )
        domain = self._domain(source.dtype, group, transfer_bytes, buffer_mib=tier_mib)
        with _LOCK:
            if size not in domain.counts:
                if _REUSE_ONLY.get():
                    raise NotImplementedError('A5 AllGather tensor count was not prepared')
                domain.counts[size] = torch.tensor([size], dtype=torch.int64, device=source.device)
                logger.info("MK CCU AllGather dtype=%s ranks=%d bytes=%d buffer_mib=%d",
                            source.dtype, self.world, transfer_bytes, domain.buffer_mib)
            count = domain.counts[size]
        return CollectiveKernel(
            entry=domain.entry, artifact=domain.artifact, blocks=1, resources=domain.facts, domain=domain,
            inputs=[source, domain.context, domain.tiling, count],
            input_names=['source', 'context', 'tiling', 'count'],
            outputs=[
                ('gathered', (self.world * source.shape[0], *source.shape[1:]), source.dtype),
                ('status', (4,), torch.int32),
            ],
            workspace=(1,), service=domain.owner,
        )
