"""GLM-5.3-Flash logits, graph bindings, capture and replay for Target Verify and Decode."""

from __future__ import annotations

import logging
import math
import sys
from contextlib import contextmanager
from copy import copy
from dataclasses import fields, is_dataclass
from functools import partial

from typing import NamedTuple

import torch
from torch.nn import functional as F

from sgl_npu_mega.integration.env import warmup_enabled
from sgl_npu_mega.integration.tensor_bind import AddressChangedError

from .glm53_flash_bridge import short_host_mirror
from .glm53_flash_cache import _spec as _fast_spec
from .glm53_flash_cache import _spec_matches as _fast_spec_match
from .glm53_flash_cache import tensor_layout_meta, valid_padding, validate_host_kda_slots
from .glm53_flash_ops import MAX_SERVING_BATCH_SIZE, MAX_VERIFY_TOKENS
from .glm53_flash_session import (
    _dist_rank, _vote_or_default, capture_npu_graph, clear_flash_runtime_caches, emit_capture_audit,
    has_verify_vocab_shard, npu_graph_ready, run_static_tuning, vote_local_check,
)

logger = logging.getLogger(__name__)


_DATACLASS_INIT_FIELDS: dict[type, tuple[str, ...]] = {}


def _get_mamba_track_grid():
    """Resolve SGLang's mamba_track_grid safely without caching stale test doubles."""
    mod = sys.modules.get("sglang.srt.runtime_context")
    if mod is None:
        try:
            import sglang.srt.runtime_context as mod
        except Exception:
            return None
    return getattr(mod, "mamba_track_grid", None)


_UNSET = object()


def _cpu_mask_values(value):
    """Safely unpack CPU bool/int masks; reject non-CPU tensors and nested tensor containers to avoid implicit D2H sync."""
    if isinstance(value, torch.Tensor):
        if value.device.type != "cpu":
            return None
        return value.reshape(-1).tolist()
    if isinstance(value, (list, tuple)):
        if all(type(v) in (bool, int) for v in value):
            return value
        return None
    return None


def _decode_may_track_checkpoint(batch, *, seq_values=_UNSET):
    """Detect Decode rounds that need Native KDA checkpoint writes."""
    from sgl_npu_mega.integration.policy import cpu_seq_lens_values

    mask_cpu = getattr(batch, "mamba_track_mask_cpu", None)
    if mask_cpu is not None:
        values = _cpu_mask_values(mask_cpu)
        return True if values is None else any(values)
    if getattr(batch, "mamba_track_mask", None) is None:
        return False

    # ForwardBatch may only carry the device mask. Every scheduler track
    # boundary is on this grid, even when the radix tree uses larger pages.
    # Reuse normalized CPU lengths to avoid repeated .tolist() or device scalar reads.
    values = cpu_seq_lens_values(getattr(batch, "seq_lens_cpu", None)) if seq_values is _UNSET else seq_values
    if not values:
        return True
    grid_fn = _get_mamba_track_grid()
    if grid_fn is None:
        return True
    try:
        grid = int(grid_fn(1))
    except Exception:
        return True
    if grid <= 0:
        return True
    return any(length % grid == 0 for length in values)


def pack_vocab_shards(local, gathered, tp_size):
    rows, partition = local.shape
    return gathered.view(1, -1) if rows == 1 else torch.permute_copy(gathered.view(tp_size, rows, partition), (1, 0, 2)).view(rows, -1)


def vocab_gather(value, *, size, group_name):
    return torch.ops._c10d_functional.wait_tensor(torch.ops._c10d_functional.all_gather_into_tensor(value, size, group_name))


def local_top1_eligible(tp_size, partition, vocab_size, shard_width):
    return tp_size in (2, 4, 8) and partition is not None and partition > 0 and tp_size * partition == vocab_size and (
        shard_width is None or partition == shard_width
    )


def tp_local_top1(local_logits, rank_offset, gather, tp_size, *, p2p_top1=None):
    """TP-sharded local Top1 reduction replacing full-vocab AllGather + ArgMax with bitwise tie-breaking parity."""
    rows = local_logits.shape[0]
    capture = None
    if local_logits.device.type == "npu":
        from bladert.graph.capture import current_capture

        capture = current_capture()
    local_vals, local_idx = local_logits.max(dim=1)
    global_idx = (local_idx.view(rows, 1) + rank_offset[:rows]).view(rows)
    if capture is not None and p2p_top1 is not None and tp_size == 8 and 1 <= rows <= 16:
        return p2p_top1(capture, local_vals, global_idx)
    values = local_vals.view(1, rows)
    # Reinterpret each index as four raw words to preserve all bit patterns.
    indices = global_idx.view(torch.bfloat16).view(1, 4 * rows)
    if capture is None:
        packed = torch.cat((values, indices), dim=1)
        gathered = gather(packed).view(tp_size, 5 * rows)
        vals, ids = (part.contiguous() for part in gathered.split((rows, 4 * rows), dim=1))
    else:
        from .glm53_flash_ops import record_draft_top1_gather

        vals, ids = record_draft_top1_gather(capture, values, indices, gather, tp_size)
    if rows == 1:
        vals_by_rank = vals.view(1, tp_size)
        idx_by_rank = ids.view(torch.int64).view(1, tp_size)
    else:
        vals_by_rank = torch.permute_copy(vals.view(tp_size, rows, 1), (1, 0, 2)).view(rows, tp_size)
        idx_by_rank = torch.permute_copy(ids.view(tp_size, rows, 4), (1, 0, 2)).view(torch.int64).view(rows, tp_size)
    return torch.gather(idx_by_rank, 1, vals_by_rank.argmax(dim=1, keepdim=False).view(rows, 1)).view(rows)


def _validate_bf16_tp_lm_head(model):
    from sglang.srt.layers.logits_processor import should_apply_lm_head_quant_method
    from sglang.srt.runtime_context import get_parallel

    head, processor = model.lm_head, model.logits_processor
    if (
        processor.use_fp32_lm_head or processor.use_fp32_lm_head_output or processor.logit_scale is not None
        or processor.final_logit_softcapping or (head.tp_size > 1 and not processor.do_tensor_parallel_all_gather)
        or processor.do_tensor_parallel_all_gather_dp_attn or processor.use_attn_tp_group
        or getattr(head, "use_attn_tp_group", False) or hasattr(head, "apply_lora")
        or should_apply_lm_head_quant_method(head, head.quant_method)
    ):
        raise ValueError("MK logits require an unmodified Native BF16 TP LM head")
    parallel = get_parallel()
    if parallel.tp_size != head.tp_size:
        raise ValueError("LM head does not match the Native TP group")
    return head, processor, parallel


def validate_target_logits(model, config):
    """Validate full logits independently of the optional Verify shard descriptor."""
    head, processor, parallel = _validate_bf16_tp_lm_head(model)
    partition = head.num_embeddings_per_partition
    start = parallel.tp_rank * partition
    shard = head.shard_indices
    if (
        getattr(head, "bias", None) is not None or processor.vocab_size != config.vocab_size
        or partition * head.tp_size != processor.vocab_size
        or head.weight.shape != (partition, config.hidden_size)
        or (shard.org_vocab_start_index, shard.org_vocab_end_index) != (start, start + partition)
        or shard.added_vocab_start_index != shard.added_vocab_end_index
    ):
        raise ValueError("Target full logits require ordered, unpadded vocabulary partitions")


def _ordered_vocab_shard_ok(head, rank: int, vocab_size: int, tp_sizes) -> tuple[int, int] | None:
    """Validate ordered, unpadded vocabulary shard metadata and BF16 weight layout, returning (start, expected_end)."""
    partition, shard, w = int(head.num_embeddings_per_partition), head.shard_indices, head.weight
    start, expected_end = rank * partition, min((rank + 1) * partition, vocab_size)
    if (
        head.tp_size in tp_sizes and 0 <= rank < head.tp_size and partition > 0 and 0 < vocab_size <= head.tp_size * partition
        and getattr(head, "bias", None) is None
        and (shard.org_vocab_start_index, shard.org_vocab_end_index) == (min(start, vocab_size), expected_end)
        and shard.added_vocab_end_index == shard.added_vocab_start_index
        and w.shape == (partition, head.embedding_dim) and w.dtype == torch.bfloat16 and w.is_contiguous()
    ):
        return start, expected_end
    return None


class DraftLogits:
    """NextN Draft BF16 sharded vocabulary projection and greedy token selector."""

    def __init__(self, head, *, rank: int, vocab_size: int, gather, max_rows: int = MAX_SERVING_BATCH_SIZE,
                 local_top1_shard_width: int | None = None):
        bounds = _ordered_vocab_shard_ok(head, rank, vocab_size, (1, 2, 4, 8))
        if bounds is None:
            raise ValueError("DraftLogits requires ordered Native BF16 vocabulary shards")
        start, _ = bounds
        weight, partition = head.weight.detach(), head.num_embeddings_per_partition
        self.weight, self.vocab_size, self.tp_size = weight, vocab_size, head.tp_size
        self.gather, self.max_rows = gather, max_rows
        self.local_top1_offset = (
            torch.full((max_rows, 1), start, dtype=torch.int64, device=weight.device)
            if gather is not None
            and local_top1_eligible(head.tp_size, partition, vocab_size, local_top1_shard_width) else None
        )

    @property
    def borrowed(self):
        return tuple(t for t in (self.weight, self.local_top1_offset) if t is not None)

    @classmethod
    def from_native(cls, model, *, max_rows: int = MAX_SERVING_BATCH_SIZE, local_top1_shard_width: int | None = None):
        from .glm53_flash_session import flash_tp_device_group

        head, processor, parallel = _validate_bf16_tp_lm_head(model)
        gather = None if head.tp_size == 1 else partial(vocab_gather, size=head.tp_size, group_name=flash_tp_device_group(parallel.tp_group).group_name)
        return cls(head, rank=parallel.tp_rank, vocab_size=processor.vocab_size, gather=gather, max_rows=max_rows,
                   local_top1_shard_width=local_top1_shard_width)

    def __call__(self, hidden):
        if hidden.ndim != 2 or hidden.shape[1] != self.weight.shape[1] or not 1 <= hidden.shape[0] <= self.max_rows or hidden.dtype != self.weight.dtype or hidden.device != self.weight.device:
            raise ValueError("Draft hidden rows do not match the Native LM head")
        local = F.linear(hidden, self.weight)
        return local[:, :self.vocab_size] if self.tp_size == 1 or self.gather is None else pack_vocab_shards(local, self.gather(local), self.tp_size)[:, :self.vocab_size]

    def select(self, hidden, *, p2p_top1=None):
        if self.local_top1_offset is not None and hidden.ndim == 2 and hidden.shape[1] == self.weight.shape[1] and 1 <= hidden.shape[0] <= self.max_rows and hidden.dtype == self.weight.dtype and hidden.device == self.weight.device:
            return tp_local_top1(F.linear(hidden, self.weight), self.local_top1_offset, self.gather, self.tp_size,
                                 p2p_top1=p2p_top1)
        if p2p_top1 is not None:
            raise ValueError("Draft P2P Top1 requires the admitted unpadded vocabulary shard")
        return self(hidden).argmax(dim=1)


def build_verify_vocab_shard(model):
    """Build a SGLang native ``VocabShard`` descriptor for TP-sharded Verify logits, or ``None`` if unsupported."""
    try:
        from sglang.srt.speculative.sharded_verify import VocabShard

        head, processor, parallel = _validate_bf16_tp_lm_head(model)
        rank, vocab_size = int(parallel.tp_rank), int(processor.vocab_size)
        bounds = _ordered_vocab_shard_ok(head, rank, vocab_size, (2, 4, 8))
        shard = head.shard_indices
        if bounds is None or getattr(shard, "num_added_elements_padded", 0) != 0:
            return None
        start, expected_end = bounds
        return VocabShard(
            start=int(shard.org_vocab_start_index),
            valid=int(getattr(shard, "num_org_elements", expected_end - min(start, vocab_size))),
            vocab_size=vocab_size,
        )
    except Exception:
        return None


def _clone_logits_output(output, *, next_token_logits, hidden_states):
    base_cls = type(output)
    init_names = _DATACLASS_INIT_FIELDS.get(base_cls)
    if init_names is not None or is_dataclass(base_cls):
        if init_names is None:
            init_names = tuple(f.name for f in fields(base_cls) if f.init)
            _DATACLASS_INIT_FIELDS[base_cls] = init_names
        kwargs = {name: getattr(output, name) for name in init_names}
        for k, v in (("next_token_logits", next_token_logits), ("hidden_states", hidden_states)):
            if k in kwargs:
                kwargs[k] = v
        return base_cls(**kwargs)
    cloned = copy(output)
    cloned.next_token_logits = next_token_logits
    cloned.hidden_states = hidden_states
    return cloned


def publish_verify_output(output, *, copy_output=None, shape_key=None):
    """Publish Verify/Decode graph outputs, isolating static buffers via double-buffering when provided."""
    hidden, logits = getattr(output, "hidden_states", None), getattr(output, "next_token_logits", None)
    has_shard = has_verify_vocab_shard(output)
    if copy_output is None and not has_shard:
        return output
    if copy_output is not None:
        if isinstance(logits, torch.Tensor):
            logits = copy_output(("glm53_verify", shape_key, "next_token_logits"), logits)
        if isinstance(hidden, torch.Tensor):
            hidden = copy_output(("glm53_verify", shape_key, "hidden_states"), hidden)
    # Host gather fallback may replace logits in place and clear shard/layout descriptors; clone the output shell to isolate the static object.
    return _clone_logits_output(output, next_token_logits=logits, hidden_states=hidden)


_VERIFY_SLOTS = ("input_ids", "positions", "req_pool_indices", "seq_lens", "out_cache_loc", "mrope_positions")
_PLAN_ATTRS = ("req", "write_start", "tail_logical_start", "write_loc", "effective_n_per_batch")
_KPOOL_READ_ATTRS = ("pool_query_ends", "pool_key_lens", "pool_tail_lens", "pool_page_table")


@contextmanager
def stage_target_capture(runner, batch, *, decode_mode, borrow_kv, synchronize, admit=None):
    """Stage temporary DSA pages and KDA state in the existing capture buffers."""
    from bladert.graph.capture import UnsupportedNativeCapture

    from .glm53_flash_session import borrow_capture_rows, capture_phase

    vote = _vote_or_default(admit)

    rows, tokens = batch.batch_size, batch.input_ids.numel()
    width = tokens // rows
    host = runner.attn_backend
    full, linear = getattr(host, "full_attn_backend", None), getattr(host, "linear_attn_backend", None)
    pool = getattr(linear, "req_to_token_pool", None)
    mamba = getattr(pool, "mamba_pool", None)
    states = getattr(pool, "mamba_allocator", None)
    if not vote(
        callable(borrow_kv) and callable(getattr(mamba, "clear_slots", None))
        and callable(getattr(states, "alloc", None)) and callable(getattr(states, "free", None))
        and getattr(full, "forward_metadata", None) is not None and getattr(linear, "forward_metadata", None) is not None
    ):
        yield None
        return

    with borrow_kv(rows, width) as slots, borrow_capture_rows(pool, rows, synchronize, admit=vote) as requests:
        if slots is None or requests is None:
            yield None
            return
        state_slots = None
        saved = []
        try:
            with capture_phase(vote, "Target KDA state allocation"):
                state_slots = states.alloc(rows)
            if not vote(state_slots is not None):
                yield None
                return
            inputs = None
            with capture_phase(vote, "Target capture layout"):
                translate = getattr(states, "translate", None)
                physical_states = translate(state_slots) if callable(translate) else state_slots
                try:
                    inputs = _target_capture_inputs(runner, full, linear, decode_mode, slots, requests, physical_states, width)
                except (UnsupportedNativeCapture, AttributeError, ValueError) as exc:
                    logger.warning("[sgl_npu_mega] GLM-5.3-Flash Target temporary KV layout declined: %s", exc)
            if not vote(inputs is not None):
                yield None
                return
            with capture_phase(vote, "Target capture inputs"):
                for target, value in inputs:
                    saved.append((target, target.clone()))
                    target.copy_(value)
                # Verify's positional intermediate scratch is round-local. Its working state is borrowed here.
                mamba.clear_slots(physical_states)
            yield batch
        finally:
            if state_slots is not None:
                sync_error = None
                if callable(synchronize):
                    try:
                        synchronize()
                    except Exception as exc:  # pylint: disable=broad-exception-caught
                        sync_error = exc
                        logger.exception("[sgl_npu_mega] Target capture synchronize failed before restore")
                restore_error = None
                try:
                    for target, value in reversed(saved):
                        try:
                            target.copy_(value)
                        except Exception as exc:
                            if restore_error is None:
                                restore_error = exc
                    if restore_error is not None:
                        raise restore_error
                finally:
                    if sync_error is None:
                        if callable(synchronize):
                            try:
                                synchronize()
                            except Exception as exc:  # pylint: disable=broad-exception-caught
                                sync_error = exc
                                logger.exception("[sgl_npu_mega] Target capture synchronize failed before freeing state slots")
                        if sync_error is None:
                            states.free(state_slots)
                if sync_error is not None:
                    raise sync_error


def _target_capture_inputs(runner, full, linear, decode_mode, slots, requests, state_slots, width):
    """Use one allocator-owned page per row, including the compressed KPool page."""
    rows = len(requests)
    tokens = rows * width
    registry = runner.buffer_registry
    md = full.forward_metadata
    ratio, page_size = full.dsa_index_kpool, full.page_size
    if ratio != 4 or not 0 < width <= page_size or slots.shape[1] % (ratio * page_size):
        raise ValueError("GLM-5.3-Flash Target capture requires an allocator-owned KPool page per request")
    req = slots.new_tensor(requests)
    positions = torch.arange(width, device=slots.device).repeat(rows)

    def runner_slot(name):
        return registry.get_slot(name).slice_for(rows, tokens)

    def page_table(target, page_ids):
        value = torch.zeros_like(target)
        value[:, 0].copy_(page_ids)
        return target, value

    phys_page = slots[:, 0] // page_size
    ends = torch.arange(width, tokens + 1, width, device=slots.device)
    seq_lens = runner_slot("seq_lens")
    input_ids = runner_slot("input_ids")
    diverse_ids = ((torch.arange(1, tokens + 1, device=slots.device, dtype=torch.int64) * 997 + 17) % 32768).to(input_ids.dtype)
    inputs = [
        (input_ids, diverse_ids),
        (runner_slot("req_pool_indices"), req), (runner_slot("positions"), positions),
        (runner_slot("out_cache_loc"), slots[:, :width].flatten()),
        (seq_lens, torch.full_like(seq_lens, 1 if decode_mode else 0)),
        (md.seq_lens, torch.full_like(md.seq_lens, width)), (md.actual_seq_lengths_q, ends),
        page_table(md.block_tables, phys_page), page_table(md.real_page_table, phys_page),
        (md.cache_lens_int32, torch.full_like(md.cache_lens_int32, width)),
        (md.pool_query_ends, ends), (md.pool_key_lens, torch.full_like(md.pool_key_lens, width // ratio)),
        (md.pool_tail_lens, torch.full_like(md.pool_tail_lens, width % ratio)),
        page_table(md.pool_page_table, phys_page // ratio),
        (linear.forward_metadata.mamba_cache_indices, state_slots),
    ]
    if registry.has_slot("mrope_positions"):
        mrope = runner_slot("mrope_positions")
        inputs.append((mrope, positions.expand_as(mrope)))
    if not decode_mode:
        plan = md.kpool_write_plan
        inputs.extend((
            (plan.req, req), (plan.write_start, torch.zeros_like(plan.write_start)),
            (plan.tail_logical_start, torch.zeros_like(plan.tail_logical_start)),
            (plan.write_loc, slots[:, :width:ratio] // ratio),
        ))
        if plan.effective_n_per_batch is not None:
            inputs.append((plan.effective_n_per_batch, torch.full_like(plan.effective_n_per_batch, width)))
    return inputs


def _match_specs(obj, specs) -> bool:
    return all(_fast_spec_match(getattr(obj, attr, None), exp) for attr, exp in specs)


def _dedup_tensors(*groups) -> tuple[torch.Tensor, ...]:
    return tuple({id(t): t for group in groups for t in group if isinstance(t, torch.Tensor)}.values())


def _kpool_scalars(md, plan):
    return (
        getattr(plan, "num_draft_tokens", None),
        getattr(md, "cp_read_metadata", None) is None,
        getattr(md, "cp_query_num_tokens", None) is None,
    )


def _fp8_verify_tp8(bindings, steps, tp_size):
    return (
        not bindings.decode_mode and 1 <= steps <= 7 and tp_size == 8
        and hasattr(bindings, "fp8_q_rope") and bindings.tokens == (steps + 1) * bindings.batch_size
    )


class VerifyGraphBindings:
    """Bind a linear Verify or non-MTP Decode bucket to the runner and hybrid attention backends."""

    _refresh_graph = None
    _fast_replay_cache = None
    _live_tokens = None

    def __init__(self, runner, batch, *, decode_mode=False, extra_borrowed=()):
        from bladert.graph.capture import UnsupportedNativeCapture

        from .glm53_flash_bridge import ReplicatedEmbedding
        from .glm53_flash_cache import (
            KdaDecodeMetadataPlan,
            KdaVerifyMetadataPlan,
            KPoolDecodeBinding,
            KPoolReadBinding,
            KPoolVerifyBinding,
            TargetCacheGuard,
        )

        self.runner, self.decode_mode = runner, decode_mode
        self.batch_size, self.tokens = batch.batch_size, batch.input_ids.numel()
        host = runner.attn_backend
        self.full, self.linear = getattr(host, "full_attn_backend", None), getattr(host, "linear_attn_backend", None)
        if (
            self.full is None or self.linear is None or getattr(batch, "ragged_verify_layout", None) is not None
            or self.batch_size <= 0 or self.tokens <= 0 or self.tokens % self.batch_size or (decode_mode and self.tokens != self.batch_size)
        ):
            raise UnsupportedNativeCapture("GLM-5.3-Flash needs a linear Verify or Decode bucket with hybrid attention")

        model = runner.model_runner.model
        self.weights = (
            *model.parameters(), *model.buffers(),
            *(w for m in model.modules() for n in ("_conv_weights_t", "w_kc", "w_vc") if isinstance(w := getattr(m, n, None), torch.Tensor)),
        )
        self.extras = tuple(t for n in ("next_token_logits_buffer", "aux_hidden_states_buffer") if isinstance(t := getattr(batch, n, None), torch.Tensor))
        self._has_query_start_loc = not decode_mode or isinstance(getattr(self.linear.forward_metadata, "query_start_loc", None), torch.Tensor)
        inputs = self.inputs()
        borrowed, self.required_writes, slot_counts, kpool_shape = self._cache_contract()
        self.cache_guard = TargetCacheGuard(self.full, self.linear, decode=decode_mode)
        embedding = getattr(getattr(model, "model", None), "embed_tokens", None)
        self.embedding = ReplicatedEmbedding(embedding) if embedding is not None else None
        if self.embedding is not None:
            borrowed = (*borrowed, *self.embedding.borrowed)

        width = self.tokens // self.batch_size
        if not decode_mode and self.batch_size > 1:
            # Keep a stable device address across refresh graph capture and replay.
            self._live_tokens = torch.full((1,), self.tokens, dtype=torch.int64, device=inputs[0].device)
            self._live_bs = self.batch_size
        self.kda_plan = KdaDecodeMetadataPlan(inputs[0], self.batch_size, slot_counts[0]) if decode_mode else KdaVerifyMetadataPlan(inputs[0], self.batch_size, width, *slot_counts)
        working, query, scratch = self._kda_inputs(inputs)
        self.kda = self.kda_plan(working, scratch, query)
        self.kda_zero = torch.zeros(1, device=inputs[0].device, dtype=torch.bfloat16)
        self.kda_fused_params = {}
        for module in model.modules():
            a_log, bias, bound = (getattr(module, n, None) for n in ("A_log", "dt_bias", "lower_bound"))
            heads = getattr(module, "num_v_heads", None)
            if (
                isinstance(a_log, torch.Tensor) and isinstance(bias, torch.Tensor) and heads in (8, 16, 32, 64)
                and a_log.numel() == heads and bias.numel() == heads * 128 and isinstance(bound, (int, float)) and math.isfinite(bound) and bound < 0
            ):
                a_log_1d, bias_1d = a_log.detach().float().reshape(heads).clone(), bias.detach().float().reshape(heads * 128).clone()
                if a_log_1d.device.type == "npu":
                    import torch_npu

                    a_log_1d, bias_1d = torch_npu.npu_format_cast(a_log_1d, 2), torch_npu.npu_format_cast(bias_1d, 2)
                self.kda_fused_params[module.layer_id] = (a_log_1d, bias_1d, float(bound))

        self.kpool = self.kpool_read = self.short_indices = None
        if kpool_shape is not None:
            full_md = self.full.forward_metadata
            if decode_mode:
                pool_size, req_slots, tail_size, cache_pages = kpool_shape
                self.kpool = KPoolDecodeBinding(
                    getattr(full_md, "real_page_table", None), self._runner_slot("req_pool_indices"),
                    self._runner_slot("positions"), getattr(full_md, "cache_lens_int32", None), self._output_slots(),
                    batch=self.batch_size, pool_size=pool_size, request_slots=req_slots, tail_size=tail_size, cache_pages=cache_pages,
                )
            else:
                pool_size, req_slots, cache_slots = kpool_shape
                self.kpool = KPoolVerifyBinding(
                    getattr(full_md, "kpool_write_plan", None), self._output_slots(),
                    batch=self.batch_size, width=width, pool_size=pool_size, request_slots=req_slots, cache_slots=cache_slots,
                )
            self.kpool_read = KPoolReadBinding(full_md, self._runner_slot("positions"), batch=self.batch_size, topk=2048, pool_size=pool_size)
            borrowed = (*borrowed, *self.kpool.roots, *self.kpool_read.roots)

        fused_kda = tuple(t for a, b, _ in self.kda_fused_params.values() for t in (a, b))
        # Physical KV validity is per token. The scatter checks the reserved
        # slot directly, so it does not depend on the request-level KPool mask.
        fp8 = self.kpool is not None and getattr(self.full.token_to_kv_pool, "dsa_kv_cache_store_fp8", False)
        if fp8:
            first = model.model.config.full_attention_layer_ids[0]
            heads = model.model.layers[first].self_attn.num_local_heads
            self.fp8_q_rope = torch.zeros((self.tokens, heads, 64), dtype=torch.bfloat16, device=inputs[0].device)
            borrowed = (*borrowed, self.fp8_q_rope)
        self.dsa_kv_mask = (
            torch.ones(self.tokens, dtype=torch.uint8, device=inputs[0].device)
            if self.kpool is not None else None
        )
        self.borrowed = _dedup_tensors(borrowed, self.kda, (self.kda_zero, self.dsa_kv_mask), fused_kda, extra_borrowed)
        self._index_cast_cache = {}
        self._split_meta_cache = {}
        self._refresh_graph = self._refresh_graph_sig = self._refresh_warmup_sig = self._fast_replay_cache = None
        self._refresh_graph_disabled = False

    def _runner_slot(self, name):
        return self.runner.buffer_registry.get_slot(name).slice_for(self.batch_size, self.tokens)

    def _output_slots(self):
        return self._runner_slot("out_cache_loc")

    def _kda_inputs(self, inputs):
        return inputs[-3:] if not self.decode_mode else ((*inputs[-2:], None) if self._has_query_start_loc else (inputs[-1], None, None))

    def set_live_batch(self, live_bs):
        if self._live_tokens is None:
            return
        rows = self.batch_size if live_bs is None else live_bs
        if type(rows) is not int or not 1 <= rows <= self.batch_size:
            raise ValueError("Invalid Verify live batch size")
        if rows != self._live_bs:
            self._live_tokens.fill_(rows * self.kda_plan.width)
            self._live_bs = rows

    def _guard_verify_inputs(self, inputs, slots):
        # Mask before both Triton and eager planning, without changing the host buffers.
        if self._live_tokens is None:
            return inputs, slots
        live = self.kda_plan.token_order < self._live_tokens
        working, query, scratch = inputs[-3:]
        working = working.masked_fill(~live[::self.kda_plan.width], -1)
        if slots is not None:
            self.dsa_kv_mask.copy_(live)
            slots = slots.masked_fill(~live, 0)
        return (*inputs[:-3], working, query, scratch), slots

    def refresh_kpool(self, slots):
        if self.kpool is None:
            return
        md = self.full.forward_metadata
        if self.decode_mode:
            self.kpool.refresh(getattr(md, "real_page_table", None), self._runner_slot("req_pool_indices"), self._runner_slot("positions"), getattr(md, "cache_lens_int32", None), self._output_slots())
        else:
            # Verify mode binds a 2-arg KPool refresher; decode mode binds a 5-arg refresher above.
            self.kpool.refresh(getattr(md, "kpool_write_plan", None), slots)  # pylint: disable=no-value-for-parameter
        if getattr(self, "short_indices", None) is not None:
            self._refresh_short_indices(md)
        elif self.kpool_read is not None:
            self.kpool_read.refresh(md, self._runner_slot("positions"), live_tokens=self._live_tokens)

    def _refresh_short_indices(self, md):
        positions = self._runner_slot("positions")
        ends, *_ = self.kpool_read._validate_inputs(md, positions, out=self.kpool_read.state)
        if self._live_tokens is not None:
            ends = torch.minimum(ends, self._live_tokens)
        out = self.kpool_read.state.replacement
        columns = self.kpool_read.columns
        valid = (self.kpool_read.row_ids < ends[-1])[:, None] & (columns <= positions[:, None])
        out.copy_(columns)
        out.masked_fill_(~valid, -1)

    def enable_short_index(self):
        width = self.tokens // self.batch_size if self.batch_size > 0 else 0
        if (not self.fp8_verify_tp8 or self.decode_mode
                or not 1 <= self.batch_size <= MAX_SERVING_BATCH_SIZE
                or not 2 <= width <= 8 or self.tokens != self.batch_size * width
                or self.kpool_read is None or self.kpool_read.pool_size != 4 or self.kpool_read.topk != 2048):
            raise ValueError("Short-history indexing requires an FP8 Verify graph with 1..16 requests, 2..8 rows per request, and a 4-token compressed pool")
        # This address is already in borrowed; populate real indices for the temporary request before capture and static tuning.
        self.short_indices = self.kpool_read.state.replacement
        # Pre-build a single 3D view shared across all 11 MLA layers to preserve object identity for Split-KV/MLA reuse.
        self.short_indices_3d = self.short_indices.unsqueeze(1)
        self._refresh_short_indices(self.full.forward_metadata)

    def _kda_out_tensors(self):
        k = self.kda
        return (k.valid, k.invalid, k.conv_slots, k.lengths, k.bounds, k.source, k.dest, k.indices)

    def refresh_kda(self, inputs):
        working, query, scratch = self._kda_inputs(inputs)
        for target, value in zip(self.kda, self.kda_plan(working, scratch, query), strict=True):
            if target is not value:
                target.copy_(value)

    def _refresh_eager(self, inputs):
        slots = self._output_slots() if self.kpool is not None else None
        inputs, slots = self._guard_verify_inputs(inputs, slots)
        if not self.decode_mode and not self.kda_plan.decode_mode and self.kpool is not None and self.kpool_read is not None:
            from sgl_npu_mega.operators.triton.metadata_refresh import try_triton_verify_prepare_fused

            md = self.full.forward_metadata
            plan = getattr(md, "kpool_write_plan", None)
            if plan is not None:
                working, query, scratch = self._kda_inputs(inputs)
                positions = self._runner_slot("positions")
                self.kpool._validate_inputs(plan, slots)
                ends, lengths, tails, pages = self.kpool_read._validate_inputs(md, positions, out=self.kpool_read.state)
                if self._live_tokens is not None:
                    ends = torch.minimum(ends, self._live_tokens)
                is_short = getattr(self, "short_indices", None) is not None
                out = self.kpool_read.state
                if try_triton_verify_prepare_fused(
                    working, scratch, query, self._kda_out_tensors(),
                    plan.req, plan.write_start, plan.tail_logical_start, plan.write_loc,
                    slots, plan.effective_n_per_batch, self.kpool.triton_args(), positions, ends, out.replacement,
                    batch=int(self.kda_plan.rows.numel()), width=int(self.kda_plan.width),
                    pool_size=int(self.kpool.pool_size),
                    working_slots=int(self.kda_plan.working_slots), scratch_slots=int(self.kda_plan.scratch_slots),
                    request_slots=int(self.kpool.request_slots), cache_slots=int(self.kpool.cache_slots),
                    is_short=is_short,
                    read_inputs=None if is_short else (lengths, tails, pages),
                    read_outs=None if is_short else (out.ends, out.lengths, out.tails, out.pages, out.keep_history),
                    topk=0 if is_short else int(self.kpool_read.topk),
                ):
                    return
        self.refresh_kda(inputs)
        self.refresh_kpool(slots)

    def prewarm_triton_refresh(self) -> None:
        """Prewarm the Verify entry refresh kernel during startup capture; if initial Triton compilation fails, disable it underneath and exercise the PyTorch fallback."""
        if self.decode_mode or self.kda.indices.device.type != "npu":
            return
        self._refresh_eager(self.inputs())

    def _refresh_signature(self, inputs):
        working, query, scratch = self._kda_inputs(inputs)
        if not npu_graph_ready(working.device):
            return None
        tensors = [t for t in (working, query, scratch) if t is not None]
        if self.embedding is not None:
            tensors.append(self._runner_slot("input_ids"))
        sig = [torch.npu.current_stream(working.device).npu_stream]
        if self.kpool is not None:
            md = self.full.forward_metadata
            plan = None if self.decode_mode else getattr(md, "kpool_write_plan", None)
            if not self.decode_mode and not isinstance(getattr(plan, "num_draft_tokens", None), int):
                return None
            extra = (
                (getattr(md, "real_page_table", None), self._runner_slot("req_pool_indices"), getattr(md, "cache_lens_int32", None))
                if self.decode_mode else tuple(getattr(plan, a, None) for a in _PLAN_ATTRS)
            )
            tensors.extend((*extra, self._output_slots(), self._runner_slot("positions"), *(getattr(md, a, None) for a in _KPOOL_READ_ATTRS)))
            sig.append(_kpool_scalars(md, plan))
        for t in tensors:
            if t is not None and not isinstance(t, torch.Tensor):
                return None
            sig.append(tensor_layout_meta(t))
        return tuple(sig)

    def _build_fast_replay_cache(self, stream_id):
        """Cache static slot and metadata pointers for O(1)-validated entry NPUGraph fast replay."""
        if (registry := getattr(self.runner, "buffer_registry", None)) is None:
            return None
        slot_pairs, fast_slot_refs = [], []
        for name in _VERIFY_SLOTS:
            if not registry.has_slot(name):
                slot_pairs.append((name, None)); fast_slot_refs.append((name, None, None, None))
                continue
            slot_obj = registry.get_slot(name)
            view = slot_obj.slice_for(self.batch_size, self.tokens)
            if not isinstance(view, torch.Tensor):
                return None
            slot_pairs.append((name, _fast_spec(view)))
            buf = getattr(slot_obj, "buffer", None)
            fast_slot_refs.append((name, slot_obj, buf, _fast_spec(buf)) if isinstance(buf, torch.Tensor) else (name, slot_obj, None, None))
        full_md, lin_md = self.full.forward_metadata, self.linear.forward_metadata
        full_attrs = ("block_tables", "seq_lens", "actual_seq_lengths_q") + (
            (_KPOOL_READ_ATTRS + (("real_page_table", "cache_lens_int32") if self.decode_mode else ())) if self.kpool is not None else ()
        )
        plan = None if (self.decode_mode or self.kpool is None) else getattr(full_md, "kpool_write_plan", None)
        lin_attrs = ("mamba_cache_indices", "query_start_loc") if self._has_query_start_loc else ("mamba_cache_indices",)
        scratch = None if self.decode_mode else getattr(self.linear, "verify_intermediate_state_indices", None)
        ref_specs = lambda obj, attrs: tuple((a, t := getattr(obj, a, None), _fast_spec(t)) for a in attrs)
        full_rs, lin_rs = ref_specs(full_md, full_attrs), ref_specs(lin_md, lin_attrs)
        plan_rs = ref_specs(plan, _PLAN_ATTRS) if plan is not None else None
        return (
            tuple((a, s) for a, _, s in full_rs),
            tuple((a, s) for a, _, s in plan_rs) if plan_rs is not None else None,
            _kpool_scalars(full_md, plan) if self.kpool is not None else None,
            lin_rs, _fast_spec(scratch), stream_id, self.kda.indices.device, tuple(slot_pairs),
            (registry, tuple(fast_slot_refs), full_md, plan, scratch, full_rs, plan_rs),
        )

    def try_fast_refresh(self) -> bool:
        """Validate static inputs and replay the cached entry refresh graph (O(1) zero-temporary-slice fast path for identical objects and layouts)."""
        cache, graph = self._fast_replay_cache, self._refresh_graph
        if cache is None or graph is None:
            return False
        full_specs, plan_specs, kpool_scalars, lin_ptrs, scratch_spec, stream_id, device, slot_pairs, id_fast = cache
        registry = self.runner.buffer_registry
        if registry is None or not npu_graph_ready(device) or torch.npu.current_stream(device).npu_stream != stream_id:
            return False
        cur_full, cur_lin = self.full.forward_metadata, self.linear.forward_metadata
        cur_plan = getattr(cur_full, "kpool_write_plan", None) if plan_specs is not None else None
        cur_scratch = None if self.decode_mode else getattr(self.linear, "verify_intermediate_state_indices", None)
        cached_reg, fast_slot_refs, cached_full, cached_plan, cached_scratch, full_ptrs, plan_ptrs = id_fast
        if any(getattr(cur_lin, a, None) is not ref or not _fast_spec_match(ref, s) for a, ref, s in lin_ptrs):
            return False
        slots_unchanged = True
        for name, slot_obj, buf, buf_spec in fast_slot_refs:
            if registry.has_slot(name) != (slot_obj is not None):
                return False
            if slot_obj is None:
                continue
            if registry.get_slot(name) is not slot_obj:
                return False
            if buf is None or slot_obj.buffer is not buf or not _fast_spec_match(buf, buf_spec):
                slots_unchanged = False
        bad_qsl = self.decode_mode and not self._has_query_start_loc and getattr(cur_lin, "query_start_loc", None) is not None
        scalars_ok = kpool_scalars is None or _kpool_scalars(cur_full, cur_plan) == kpool_scalars
        scratch_ok = self.decode_mode or (cur_scratch is not None and _fast_spec_match(cur_scratch, scratch_spec))
        if (
            slots_unchanged and registry is cached_reg and cur_full is cached_full and cur_plan is cached_plan
            and cur_scratch is cached_scratch and scratch_ok and scalars_ok and not bad_qsl
            and all((t := getattr(cur_full, a, None)) is ref and (ref is None or _fast_spec_match(t, s)) for a, ref, s in full_ptrs)
            and (plan_ptrs is None or all((t := getattr(cur_plan, a, None)) is ref and (ref is None or _fast_spec_match(t, s)) for a, ref, s in plan_ptrs))
        ):
            graph.replay()
            return True
        if (
            any(s is not None and not _fast_spec_match(self._runner_slot(n), s) for n, s in slot_pairs)
            or not _match_specs(cur_full, full_specs)
            or (plan_specs is not None and (cur_plan is None or not _match_specs(cur_plan, plan_specs)))
            or not scalars_ok or bad_qsl or not scratch_ok
        ):
            return False
        graph.replay()
        return True

    def refresh(self, inputs):
        """Refresh persistent entry metadata after runner load_batch with automatic NPUGraph caching."""
        if not self._refresh_graph_disabled:
            sig = self._refresh_signature(inputs)
            if sig is not None:
                if self._refresh_graph is not None and sig == self._refresh_graph_sig:
                    self._refresh_graph.replay()
                    self._fast_replay_cache = self._build_fast_replay_cache(sig[0])
                    return
                if self._refresh_graph is None and sig == self._refresh_warmup_sig:
                    graph = capture_npu_graph(lambda: self._refresh_eager(inputs), tag="Verify refresh")
                    if graph is None:
                        self.close()
                        self._refresh_graph_disabled = True
                    else:
                        self._refresh_graph, self._refresh_graph_sig = graph, sig
                        self._fast_replay_cache = self._build_fast_replay_cache(sig[0])
                        return
                elif self._refresh_graph is not None:
                    # Only entry metadata changed. Re-warm before capturing new addresses.
                    self.close()
                    self._refresh_warmup_sig = sig
                else:
                    self._refresh_eager(inputs)
                    self._refresh_warmup_sig = sig
                    return
        self._refresh_eager(inputs)

    def close(self):
        self._refresh_graph = self._refresh_graph_sig = self._refresh_warmup_sig = self._fast_replay_cache = None

    def inputs(self):
        from bladert.graph.capture import UnsupportedNativeCapture

        registry = self.runner.buffer_registry
        slots = tuple(registry.get_slot(n).slice_for(self.batch_size, self.tokens) for n in _VERIFY_SLOTS if registry.has_slot(n))
        full, linear = self.full.forward_metadata, self.linear.forward_metadata
        base_meta = (getattr(full, "block_tables", None), getattr(full, "seq_lens", None), getattr(full, "actual_seq_lengths_q", None), getattr(linear, "mamba_cache_indices", None))
        query_start = getattr(linear, "query_start_loc", None)
        role = "Decode" if self.decode_mode else "Verify"
        has_q = getattr(self, "_has_query_start_loc", not self.decode_mode or isinstance(query_start, torch.Tensor))
        if self.decode_mode and not has_q and query_start is not None:
            raise UnsupportedNativeCapture("GLM-5.3-Flash Decode query_start_loc unexpectedly became populated")
        metadata = (*base_meta, query_start) if has_q else base_meta
        if not self.decode_mode:
            scratch = getattr(self.linear, "verify_intermediate_state_indices", None)
            metadata = (*metadata, scratch[:self.batch_size] if scratch is not None else None)
        if any(not isinstance(t, torch.Tensor) for t in metadata) or not slots or any(t.device != slots[0].device for t in metadata):
            raise UnsupportedNativeCapture(f"GLM-5.3-Flash {role} metadata buffers are incomplete or not device-resident")
        sizes = (self.batch_size, self.batch_size + 1, self.batch_size)
        if any(t.shape != (sz,) or t.dtype not in (torch.int32, torch.int64) for t, sz in zip(metadata[3:], sizes)):
            raise UnsupportedNativeCapture(f"GLM-5.3-Flash {role} KDA slot metadata has an incompatible shape")
        return (*slots, *metadata)

    def _cache_contract(self):
        from bladert.graph.capture import UnsupportedNativeCapture

        from .glm53_flash_cache import AscendDecodeKDALayer, AscendVerifyKDALayer, validate_target_pool

        pool, req_pool = self.full.token_to_kv_pool, self.linear.req_to_token_pool
        config = self.runner.model_runner.model.model.config
        mamba_map = getattr(req_pool, "mamba_map", None)
        if not mamba_map or set(mamba_map) != set(config.linear_layer_ids):
            raise UnsupportedNativeCapture("GLM-5.3-Flash incomplete KDA layer mapping")
        try:
            buffers = validate_target_pool(pool, config.full_attention_layer_ids)
        except (AttributeError, LookupError, ValueError) as exc:
            raise UnsupportedNativeCapture(str(exc)) from exc
        borrowed = [*self.weights, *self.extras, *getattr(self.full, "_a5_zero_rope_cache", {}).values()]
        writes, slot_counts, kpool_shapes = [], set(), set()
        for kv, index, tk, score, *extras in buffers:
            borrowed.extend((kv, index, tk, score, *extras))
            writes.append(kv)
            if extras:
                writes.append(extras[0])
            if self.decode_mode:
                pool_size, tail_size = getattr(self.full, "dsa_index_kpool", 4), tk.shape[1]
                page_size = getattr(self.full, "page_size", None)
                if (pool_size != 4 or tail_size < pool_size or page_size != 128 or kv.shape[1] != 128
                        or index.shape[1:] != (128, 1, 128) or not index.numel()):
                    raise UnsupportedNativeCapture("GLM-5.3-Flash Decode has an incompatible KPool tail ring")
                kpool_shapes.add((pool_size, tk.shape[0], tail_size, index.numel() // (128 * 128)))
            else:
                if (pool_size := tk.shape[1] - self.tokens // self.batch_size) <= 0:
                    raise UnsupportedNativeCapture("GLM-5.3-Flash Verify has an incompatible KPool tail ring")
                kpool_shapes.add((pool_size, tk.shape[0], index.numel() // 128))
            writes.extend((index, tk, score))
        for layer_id in mamba_map:
            try:
                cache = (AscendDecodeKDALayer if self.decode_mode else AscendVerifyKDALayer).from_native_cache(self.linear.state_layer_cache(layer_id))
            except ValueError as exc:
                raise UnsupportedNativeCapture(str(exc)) from exc
            if self.decode_mode:
                slot_counts.add((cache.conv.shape[0], cache.temporal.shape[0]))
                borrowed.extend((cache.conv, cache.temporal)); writes.extend((cache.conv, cache.temporal))
            else:
                if cache.temporal_scratch.shape[1] != self.tokens // self.batch_size:
                    raise UnsupportedNativeCapture("GLM-5.3-Flash KDA scratch differs from Verify width")
                if cache.temporal_scratch.shape[0] < self.batch_size:
                    raise UnsupportedNativeCapture("GLM-5.3-Flash Verify KDA requires at least one scratch slot per batch row")
                slot_counts.add((cache.conv.shape[0], cache.temporal_scratch.shape[0]))
                scratch = cache.temporal_scratch.flatten(0, 1)
                borrowed.extend((cache.conv, cache.temporal, scratch)); writes.extend((cache.conv, scratch))
        if len(slot_counts) != 1 or len(kpool_shapes) > 1:
            raise UnsupportedNativeCapture("GLM-5.3-Flash Verify requires uniform KDA/KPool cache slot capacities")
        return tuple(borrowed), tuple(writes), slot_counts.pop(), kpool_shapes.pop() if kpool_shapes else None


def _record_target_verify(binding, bindings, input_ids, mode, *, decode_mode: bool):
    # Both slots share host input addresses; cached casts and split-KV metadata may only be reused within a single capture.
    bindings._index_cast_cache.clear()
    bindings._split_meta_cache.clear()
    try:
        from sgl_npu_mega.integration.routing import TargetRoute
        from sgl_npu_mega.operators.native.mhc_post import MHC_POST_SCHEMA, MhcPost

        from .glm53_flash_bridge import use_flash_prepared_collectives
        from .glm53_flash_cache import add_glm53_flash_indexer_capture_ops
        from .glm53_flash_moe import glm53_flash_verify_moe_ops
        from .glm53_flash_ops import (
            Glm53FlashDraftVocabMatMul, Glm53FlashMeanStreams, Glm53FlashRepeatStreams,
            Glm53FlashVerifyAdd, Glm53FlashVerifySplit, glm53_flash_default_native_ops,
        )
        from .glm53_flash_session import capture_bound_verify

        native_ops = glm53_flash_verify_moe_ops(bindings.tokens, device=input_ids.device)
        if bindings.tokens <= MAX_VERIFY_TOKENS:
            for name in ("aten::linear", "aten::matmul", "aten::mm", "aten::mm.dtype"):
                native_ops[name] = [*Glm53FlashDraftVocabMatMul, *native_ops[name]]
        if bindings.kpool is not None or bindings.kpool_read is not None:
            add_glm53_flash_indexer_capture_ops(native_ops)
        if bindings.kpool is not None:
            # Even masked scatter lanes must address the borrowed KPool pages during capture and warmup (Verify and Decode).
            bindings.kpool.bind_capture_cache_rows()
        native_ops.update({
            MHC_POST_SCHEMA: MhcPost, "aten::repeat": Glm53FlashRepeatStreams, "aten::mean.dim": Glm53FlashMeanStreams(),
            "aten::add.Tensor": Glm53FlashVerifyAdd(), "aten::split_with_sizes": Glm53FlashVerifySplit(),
        })
        short = getattr(bindings, "short_indices", None) is not None
        with use_flash_prepared_collectives():
            record = binding.bridge.make_capture_recorder(
                binding.runtime, bindings, mode=mode, variant=TargetRoute.SHORT if short else TargetRoute.GENERIC, steps=binding.steps,
            )
            return capture_bound_verify(
                record, bindings.inputs(), required_writes=bindings.required_writes,
                extra_native_ops=native_ops, default_native_ops=glm53_flash_default_native_ops(),
                profile_label="TARGET_SHORT" if short else "TARGET", refresh=bindings.refresh,
                shape={"input_ids": list(input_ids.shape), "batch_size": bindings.batch_size, "num_tokens": bindings.tokens},
            )
    finally:
        bindings._index_cast_cache.clear()
        bindings._split_meta_cache.clear()


def _extract_comm_nodes(runtime) -> tuple:
    raw_nodes = getattr(runtime, "nodes", None)
    return tuple(
        (op_name, kernel_name, getattr(kb, "native_blocks", None),
         bool(getattr(kb, "native_fixed_vector_lanes", False)), getattr(kb, "native_registration_key", None))
        for n in (raw_nodes if isinstance(raw_nodes, (list, tuple)) else ())
        for op_name, kb in ((getattr(n, "op_name", None), getattr(n, "kernel_bundle", None)),)
        for kernel_name in (getattr(kb, "kernel_name", None),)
        if any(k in str(op_name or "").lower() for k in ("all_reduce", "allreduce", "all_gather", "allgather", "p2p"))
        or "p2p" in str(kernel_name or "").lower()
    )


def _agree_target_capture(shape_key, unit, fatal_error, *, bindings=None, ctrl_group=None):
    from .glm53_flash_session import agree_comm_sequence, ctrl_admit

    vote = ctrl_admit(ctrl_group)
    if not vote(fatal_error is None):
        raise RuntimeError(f"GLM-5.3-Flash Verify capture failed on a TP rank for {shape_key}") from fatal_error
    if not vote(unit is not None):
        return False
    comm_ops = getattr(bindings, "_recorded_comm_ops", None)
    runtime_comm = _extract_comm_nodes(getattr(unit, "runtime", None))
    if not agree_comm_sequence((tuple(comm_ops or ()), runtime_comm), ctrl_group=ctrl_group):
        logger.warning("[sgl_npu_mega] GLM-5.3-Flash Verify recorded TP collective sequence mismatch, declining group shape=%s", shape_key)
        return False
    return True


class _TargetSession(NamedTuple):
    """Target GraphUnit paired with its bindings, exposing ``close()`` to ``MegaGraphBackend``."""

    unit: object
    bindings: object

    def close(self) -> None:
        from sgl_npu_mega.integration.graph_backend import close_session_unit

        primary_error = None
        try:
            if self.unit is not None:
                close_session_unit(self.unit)
        except Exception as exc:
            primary_error = exc
            raise
        finally:
            if hasattr(self.bindings, "close"):
                try:
                    self.bindings.close()
                except Exception:
                    if primary_error is None:
                        raise


def _safe_close_target(unit, bindings, synchronize) -> None:
    if unit is not None and callable(synchronize):
        try:
            synchronize()
        except Exception:  # pylint: disable=broad-exception-caught
            logger.exception("[sgl_npu_mega] Target synchronize failed during rollback")
    try:
        _TargetSession(unit, bindings).close()
    except Exception:  # pylint: disable=broad-exception-caught
        logger.exception("[sgl_npu_mega] Target session close failed during rollback")


def prepare_target_capture(bridge, backend, shape_key, batch, *, mode, route, runner=None) -> bool:
    """Prepare TP collectives and vocab shard policy once per shape_key before generic/short capture."""
    del mode, route
    from sgl_npu_mega.integration.routing import all_admit

    from .glm53_flash_bridge import flash_p2p_policy
    from .glm53_flash_session import (
        prepare_verify_collectives, verified_pre4_ready, verified_row_align_ready, verified_tp_control_group,
    )

    model = runner.model_runner.model
    mega_model = backend.npu_binding.runtime.mega_model
    use_vocab_shard = all_admit(
        not bridge.decode_mode
        and getattr(shape_key, "logits_variant", None) != "full_logits"
        and mega_model.supports_vocab_shard()
    )
    if not prepare_verify_collectives(
        model, batch.input_ids, include_gather=not use_vocab_shard,
        p2p_policy=flash_p2p_policy, decode_mode=bridge.decode_mode,
    ):
        route_label = "target_decode" if bridge.decode_mode else "target_verify"
        emit_capture_audit(backend.npu_binding, route=route_label, shape_key=shape_key, admitted=False)
        return False
    ctx_map = getattr(bridge, "_capture_ctx_by_shape", None)
    if ctx_map is None:
        ctx_map = bridge._capture_ctx_by_shape = {}
    ctx_map[shape_key] = (use_vocab_shard, verified_tp_control_group(), verified_pre4_ready(), verified_row_align_ready())
    return True


def capture_target_session(
    bridge, backend, shape_key, batch, *, mode, variant, post_warmup_hook=None,
    runner=None, generic=None, short_shapes=(), borrow_kv=None, synchronize=None,
):
    """Capture, statically tune, and prewarm one Target Verify/Decode session hosted by ``MegaGraphBackend``."""
    from bladert.graph.capture import UnsupportedNativeCapture
    from sgl_npu_mega.integration.routing import TargetRoute
    from sgl_npu_mega.operators.ascendc.mhc_pre_sinkhorn import mhc_pre_fused_available

    from .glm53_flash_session import capture_phase, ctrl_admit

    short = variant == TargetRoute.SHORT
    binding = backend.npu_binding
    decode_mode = bridge.decode_mode
    ctx_map = getattr(bridge, "_capture_ctx_by_shape", None)
    ctx_entry = ctx_map.get(shape_key, (False, None, False)) if isinstance(ctx_map, dict) else (False, None, False)
    use_vocab_shard, ctrl_group = ctx_entry[0], ctx_entry[1]
    pre4_ready = bool(ctx_entry[2]) if len(ctx_entry) > 2 else False
    row_align = not decode_mode and len(ctx_entry) > 3 and bool(ctx_entry[3])
    vote = ctrl_admit(ctrl_group)
    if short:
        if (decode_mode or not 1 <= binding.steps <= 7 or not 1 <= batch.batch_size <= MAX_SERVING_BATCH_SIZE
                or batch.input_ids.numel() != batch.batch_size * (binding.steps + 1)
                or generic is None):
            return None

        def _short_eligible():
            generic_bindings = generic[1]
            return (
                not any(k != shape_key and getattr(k, "size", k) == batch.batch_size for k in short_shapes)
                and generic_bindings.fp8_verify_tp8
                and generic_bindings.kpool_read is not None and generic_bindings.kpool_read.pool_size == 4
                and getattr(shape_key, "size", shape_key) == batch.batch_size
                and getattr(shape_key, "variant_label", None) is None
                and getattr(shape_key, "attention_variant", None) is None
                and getattr(shape_key, "logits_variant", None) in (None, "vocab_shards", "full_logits")
            )

        if not vote_local_check(vote, _short_eligible, phase="short-history verify eligibility"):
            return None

    unit = bindings = None
    mega_model = binding.runtime.mega_model
    admitted = tuned = False
    borrow = partial(borrow_kv, admit=vote)
    try:
        with capture_phase(vote, "Target capture isolation"), bridge.stage_capture_batch(
            (runner, batch, synchronize, vote), mode=mode, steps=binding.steps, borrow_kv=borrow,
        ) as prepared:
            if prepared is not None:
                tp_size = getattr(mega_model, "tp_size", 1)
                dev = prepared.input_ids.device
                agreed_pre4_rms = vote_local_check(
                    vote, lambda: row_align and pre4_ready and mhc_pre_fused_available(dev, dual_mx=False),
                    phase="Pre4 RMS capability probe",
                )
                agreed_pre4_dual = vote_local_check(
                    vote, lambda: row_align and pre4_ready and mhc_pre_fused_available(dev, dual_mx=True),
                    phase="Pre4 DualMX capability probe",
                )
                fatal_error = None
                try:
                    bindings = VerifyGraphBindings(runner, prepared, decode_mode=decode_mode, extra_borrowed=mega_model.borrowed_tensors)
                    bindings.fp8_tp8 = tp_size == 8 and hasattr(bindings, "fp8_q_rope")
                    bindings.fp8_verify_tp8 = _fp8_verify_tp8(bindings, binding.steps, tp_size)
                    bindings.agreed_row_align = row_align
                    bindings.agreed_pre4_rms, bindings.agreed_pre4_dual = agreed_pre4_rms, agreed_pre4_dual
                    bindings._recorded_comm_ops, bindings.use_vocab_shard = [], use_vocab_shard
                    if short:
                        bindings.enable_short_index()
                    unit = _record_target_verify(binding, bindings, batch.input_ids, mode, decode_mode=decode_mode)
                except (UnsupportedNativeCapture, ValueError, AttributeError) as exc:
                    from sgl_npu_mega.operators._device import is_fatal_device_error

                    if is_fatal_device_error(exc):
                        fatal_error = exc
                    else:
                        logger.warning("[sgl_npu_mega] GLM-5.3-Flash Target GraphUnit declined shape=%s: %s", shape_key, exc, exc_info=True)
                except Exception as exc:
                    fatal_error = exc
                admitted = _agree_target_capture(shape_key, unit, fatal_error, bindings=bindings, ctrl_group=ctrl_group)
                if admitted:
                    tuned = run_static_tuning(
                        shape_key, unit.runtime, enabled=True, tag="Target",
                        admit=vote, ctrl_group=ctrl_group,
                    )
                    with capture_phase(vote, "Target refresh prewarm"):
                        if warmup_enabled("SGLANG_NPU_MK_STAGE_PREWARM"):
                            bindings.prewarm_triton_refresh()
        if admitted and post_warmup_hook is not None:
            with capture_phase(vote, "Target post-warmup hook"):
                post_warmup_hook()
    except Exception:
        _safe_close_target(unit, bindings, synchronize)
        raise
    if tuned:
        logger.info("[sgl_npu_mega] GLM-5.3-Flash Target static tuning completed shape=%s", shape_key)
    if not admitted:
        _safe_close_target(unit, bindings, synchronize)
    logger.info("[sgl_npu_mega] GLM-5.3-Flash Verify GraphUnit shape=%s rank=%d admitted=%s short=%s", shape_key, _dist_rank(), admitted, short)
    route_label = "target_verify_short" if short else ("target_decode" if decode_mode else "target_verify")
    emit_capture_audit(
        binding, route=route_label, shape_key=shape_key, admitted=admitted,
        runtime=getattr(unit, "runtime", None) if admitted and unit is not None else None,
        extra={"tokens": getattr(bindings, "tokens", None)},
    )
    return _TargetSession(unit, bindings) if admitted else None


def prepare_target_replay(bridge, backend, shape_key, static_forward_batch, *, runner=None, generic=None, short=None):
    """Validate batch layout, pick generic/short route, refresh metadata, and run TP admission before replay."""
    from sgl_npu_mega.integration import routing
    from sgl_npu_mega.integration.binding import replicated_target_decline
    from sgl_npu_mega.integration.policy import cpu_seq_lens_values

    TargetRoute = routing.TargetRoute
    binding = backend.npu_binding
    decode_mode = bridge.decode_mode
    vote_mode = getattr(binding, "vote_mode", "replicated")
    stage = "decode" if decode_mode else "verify"
    input_ids = getattr(static_forward_batch, "input_ids", None)
    short_ready = short is not None
    raw_mirror = getattr(static_forward_batch, "seq_lens_cpu", None)
    local_short_ready = short_ready and (raw_mirror is None or short_host_mirror(raw_mirror))
    if vote_mode == "auto":
        if input_ids is None or replicated_target_decline(
            static_forward_batch, input_ids.numel(), capture=False,
            max_window=binding.constraints.max_window,
            supports_host_sampling=True,
            supports_padded_verify=getattr(type(bridge), "supports_padded_verify", False),
        ):
            binding.hit(f"host_{stage}")
            return None
    entry = generic
    rows = getattr(static_forward_batch, "batch_size", None)
    bucket_bs = getattr(shape_key, "size", shape_key if isinstance(shape_key, int) else rows)
    runner_bs = getattr(runner, "bs", bucket_bs)
    num_padding = getattr(static_forward_batch, "num_padding", 0)
    raw_bs = getattr(runner, "raw_bs", rows)
    route = TargetRoute.HOST
    ready, error = False, None
    try:
        if decode_mode:
            exact = rows is None or (rows == bucket_bs == runner_bs and rows == raw_bs and not num_padding)
        else:
            unpadded = (
                type(rows) is int and type(bucket_bs) is int and bucket_bs == runner_bs
                and 1 <= rows <= bucket_bs and (raw_bs is None or raw_bs == rows) and num_padding == 0
            )
            padded = rows == bucket_bs == runner_bs and valid_padding(num_padding, rows, raw_bs)
            exact = rows is None or unpadded or padded
        graph_ready = exact and entry is not None and input_ids is not None
        if graph_ready and decode_mode:
            seq_vals = cpu_seq_lens_values(raw_mirror) if raw_mirror is not None else None
            graph_ready = not _decode_may_track_checkpoint(static_forward_batch, seq_values=seq_vals)
        if input_ids is not None:
            route = binding.target_route(
                static_forward_batch, generic_ready=graph_ready, short_ready=local_short_ready, local_only=True,
            )
    except Exception as exc:
        error = exc
    if short_ready and vote_mode != "replicated":
        route = routing.agree_target_route(route)
    use_short = route == TargetRoute.SHORT
    fatal = True
    try:
        if use_short:
            entry = short
        if route:
            live_bs = (
                raw_bs if isinstance(raw_bs, int) and isinstance(bucket_bs, int) and 1 <= raw_bs < bucket_bs
                else rows if isinstance(rows, int) and isinstance(bucket_bs, int) and 1 <= rows < bucket_bs
                else rows - num_padding if isinstance(rows, int) and isinstance(num_padding, int) and num_padding > 0
                else None
            )
            ready = prepare_target(entry, shape_key, live_batch_size=live_bs)
    except Exception as exc:
        from bladert.graph.capture import UnsupportedNativeCapture

        if vote_mode != "replicated" and isinstance(exc, UnsupportedNativeCapture):
            fatal = False
        error = exc
    admitted = routing.admit_replay(vote_mode, ready, error, fatal=fatal)
    binding.hit(f"{'target' if admitted else 'host'}_{stage}")
    if not admitted:
        return None
    replayed = getattr(bridge, "_replayed_keys", None)
    if replayed is None:
        replayed = bridge._replayed_keys = set()
    if (shape_key, use_short) not in replayed:
        replayed.add((shape_key, use_short))
        logger.info(
            "[sgl_npu_mega] GLM-5.3-Flash Verify GraphUnit shape=%s rank=%d replayed=True vocab_shard=%s short=%s",
            shape_key, _dist_rank(), has_verify_vocab_shard(entry[0].outputs), use_short,
        )
    return entry, (TargetRoute.SHORT if use_short else TargetRoute.GENERIC)


def cleanup_target_caches(bridge) -> None:
    from .glm53_flash_session import clear_verified_tp_control_group

    if (replayed := getattr(bridge, "_replayed_keys", None)) is not None:
        replayed.clear()
    if isinstance(ctx_map := getattr(bridge, "_capture_ctx_by_shape", None), dict):
        ctx_map.clear()
    clear_verified_tp_control_group("Verify")
    clear_flash_runtime_caches()


def prepare_target(entry, shape_key, *, live_batch_size: int | None = None):
    """Refresh local metadata before voting on the collective Session launch."""
    unit, bindings = entry
    if isinstance(bindings, VerifyGraphBindings):
        bindings.cache_guard.verify(bindings.runner.attn_backend)
        if not getattr(bindings, "decode_mode", False) and (kda_plan := getattr(bindings, "kda_plan", None)) is not None:
            linear = getattr(bindings, "linear", None)
            linear_md = getattr(linear, "forward_metadata", None)
            working_cpu = getattr(linear_md, "mamba_cache_indices_cpu", None)
            scratch_cpu = getattr(linear, "verify_intermediate_state_indices_cpu", None)
            if scratch_cpu is None:
                scratch_cpu = getattr(linear_md, "verify_intermediate_state_indices_cpu", None)
            if working_cpu is not None and scratch_cpu is not None:
                validate_host_kda_slots(
                    working_cpu, scratch_cpu,
                    batch_size=int(getattr(bindings, "batch_size", 0)) if live_batch_size is None else int(live_batch_size),
                    working_slots=kda_plan.working_slots, scratch_slots=kda_plan.scratch_slots,
                )
        bindings.set_live_batch(live_batch_size)
        if bindings.try_fast_refresh():
            return True
    if not unit.update(bindings.inputs()):
        raise AddressChangedError(f"GLM-5.3-Flash Verify GraphUnit input storage changed for {shape_key}")
    return True


def replay_target(entry, shape_key, copy_output):
    """Launch only after the strategy has admitted the prepared entry."""
    unit, _ = entry
    unit.replay()
    return publish_verify_output(unit.outputs, copy_output=copy_output, shape_key=shape_key)
