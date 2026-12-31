"""Shared ServerArgs-like config and lightweight module-patching helpers for unit tests."""

import importlib
import importlib.util
import sys
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace as NS
from unittest.mock import patch


def require_modules(*names: str) -> None:
    """Skip the current unit test when optional NPU/SGLang dependencies are absent."""
    missing = []
    for name in names:
        try:
            importlib.import_module(name)
        except Exception as exc:
            missing.append(f"{name} ({type(exc).__name__})")
    if missing:
        raise unittest.SkipTest("requires " + ", ".join(missing))


@contextmanager
def patch_modules(stubs: dict[str, object]):
    """Install fake parent packages alongside dotted module stubs in ``sys.modules``."""
    installed = dict(stubs)
    for name in tuple(stubs):
        parts = name.split(".")
        for i in range(1, len(parts)):
            parent = ".".join(parts[:i])
            if parent not in installed and parent not in sys.modules:
                pkg = ModuleType(parent)
                pkg.__path__ = []
                installed[parent] = pkg
    with patch.dict(sys.modules, installed):
        yield


@contextmanager
def ascendc_module(name: str):
    """Import an AscendC Python wrapper with lightweight bladert stubs when bladert is absent."""
    full = f"sgl_npu_mega.operators.ascendc.{name}"
    if importlib.util.find_spec("bladert") is not None:
        yield importlib.import_module(full)
        return
    ops = NS(
        AscendCOp=object,
        CaptureResult=NS,
        KernelType=NS(AscendC_VEC=1, AscendC_MIX=2, AscendC_CUBE=3),
        OpType=NS(register=str),
        register=lambda *_a, **_kw: (lambda cls: cls),
    )
    repo_root = Path(__file__).resolve().parents[2]
    ascendc_dir = repo_root / "sgl_npu_mega" / "operators" / "ascendc"
    ascendc_pkg = ModuleType("sgl_npu_mega.operators.ascendc")
    ascendc_pkg.__path__ = [str(ascendc_dir)]
    stubs = {
        "bladert.graph.ops": ops,
        "torch_npu": NS(),
        "sgl_npu_mega.operators.ascendc": ascendc_pkg,
        "sgl_npu_mega.operators.ascendc._payload": NS(
            ASCENDC_OPS=None, has_kernels=lambda *_: False, has_kernels_or_warn=lambda *_, **__: False,
        ),
        "sgl_npu_mega.operators.ascendc.pack_scatter_dsa_c8_kv": NS(),
    }
    prev = sys.modules.pop(full, None)
    try:
        with patch_modules(stubs):
            yield importlib.import_module(full)
    finally:
        sys.modules.pop(full, None)
        if prev is not None:
            sys.modules[full] = prev


def make_server_cfg(**overrides):
    base = dict(
        device="npu",
        enable_npu_megakernel=True,
        max_running_requests=1,
        page_size=128,
        kv_cache_dtype="fp8_e4m3",
        disaggregation_mode="null",
        disable_overlap_schedule=False,
        attn_dp_size=1,
        pp_size=1,
        dp_size=1,
        ep_size=1,
        attn_cp_size=1,
        moe_dp_size=1,
        dcp_size=1,
        tp_size=8,
        enable_return_routed_experts=False,
        enable_return_indexer_topk=False,
        enable_hisparse=False,
        enable_hierarchical_cache=False,
        enable_lora=False,
        enable_two_batch_overlap=False,
        speculative_adaptive=False,
        enable_multi_layer_eagle=False,
        speculative_use_rejection_sampling=False,
        return_hidden_states_mode=None,
        speculative_algorithm=None,
        speculative_eagle_topk=None,
        speculative_num_steps=None,
        speculative_num_draft_tokens=None,
        cuda_graph_config=NS(decode=NS(backend="full")),
        _model_config=NS(hf_config=NS(architectures=["GlmMoeDsaForCausalLM"])),
    )
    base.update(overrides)
    return NS(**base)
