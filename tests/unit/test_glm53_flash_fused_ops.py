"""Contract tests for GLM-5.3-Flash fused AscendC, Triton, and device probe operators."""

from __future__ import annotations

import errno
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

try:  # BladeRT-only dependencies: the CPU unit gate must skip, not fail
    import torch
    import bladert  # noqa: F401
except Exception as exc:  # pragma: no cover - depends on the runner
    raise unittest.SkipTest(f"requires torch and bladert: {exc}") from exc

from sgl_npu_mega.models.glm53_flash import glm53_flash_bridge as bridge
from sgl_npu_mega.operators import _device
from tests.unit._fixtures import ascendc_module

BF16 = torch.bfloat16
FP8 = torch.float8_e4m3fn


class AscendCFusedOpsContractTests(unittest.TestCase):
    def test_missing_payload_warning_formats_custom_and_default_messages(self):
        from sgl_npu_mega.operators.ascendc import _payload

        with (patch.object(_payload, "ASCENDC_OPS", None),
              patch.object(_payload, "_WARNED_MISSING", set()),
              self.assertLogs(_payload.logger, level="WARNING") as logs):
            self.assertFalse(_payload.has_kernels_or_warn("custom", message="Fast path unavailable"))
            self.assertFalse(_payload.has_kernels_or_warn("first", "second"))
        self.assertEqual([record.getMessage() for record in logs.records], [
            "Fast path unavailable", "[sgl_npu_mega] first, second payload missing, falling back",
        ])

    def test_mx_quant_and_grouped_projection_contracts(self):
        with ascendc_module("mx_ops") as mod:
            sw = mod.ClippedSwigluMx()
            for rows, blocks in ((8, 8), (192, 64), (768, 64), (1024, 64)):
                x = torch.randn(rows, 512, dtype=BF16)
                res = sw.capture(x, blocks)
                q, s = res.outputs
                self.assertEqual((sw.kernel, res.options), ("clipped_swiglu_mx_quant", {"attrs": {"blocks": blocks}}))
                self.assertEqual((q.shape, q.dtype, s.shape, s.dtype), ((rows, 256), FP8, (rows, 4, 2), torch.float8_e8m0fnu))
            with self.assertRaises(NotImplementedError):
                sw.eager(torch.randn(8, 512, dtype=BF16), 8)
            for r, b in ((0, 1), (1025, 64), (8, 0), (8, 9), (128, 65)):
                with self.assertRaises(ValueError):
                    sw.capture(torch.empty(r, 512, dtype=BF16), b)

            rms = mod.RmsDualMx()
            w = torch.ones(4096, dtype=BF16)
            for rows, blocks in ((1, 4), (6, 24), (48, 64), (128, 64)):
                x = torch.randn(rows, 4096, dtype=BF16)
                res = rms.capture(x, w, 1e-5, blocks)
                norm, q0, s0, q1, s1 = res.outputs
                self.assertEqual((rms.kernel, res.options), ("rms_dual_mx_quant", {"attrs": {"eps": 1e-5, "blocks": blocks}}))
                self.assertEqual((norm.shape, q0.shape, q1.shape, s0.shape, s1.shape), ((rows, 4096), (rows, 4096), (rows, 4096), (rows, 128), (rows, 128)))
            with self.assertRaises(NotImplementedError):
                rms.eager(torch.randn(1, 4096, dtype=BF16), w, 1e-5, 4)
            for r, b in ((0, 1), (129, 64), (1, 9), (6, 65), (24, 0)):
                with self.assertRaises(ValueError):
                    rms.capture(torch.empty(r, 4096, dtype=BF16), w, 1e-5, b)

            proj = mod.MxGroupedProjectionOp()
            x_q = torch.empty(48, 4096, dtype=FP8)
            sc = torch.empty(48, 64, 2, dtype=torch.uint8)
            w_q = torch.empty(288, 512, 4096, dtype=FP8)
            ws = torch.empty(288, 512, 64, 2, dtype=torch.uint8)
            cnt = torch.empty(576, dtype=torch.int64)
            res = proj.capture(x_q, sc, w_q, ws, cnt, 512, 1)
            self.assertEqual((proj.kernel, res.outputs[0].shape, res.outputs[0].dtype), ("mx_grouped_projection", (48, 512), BF16))
            with self.assertRaises(ValueError):
                proj.capture(x_q, sc, w_q, ws, torch.empty(288, 2, dtype=torch.int64), 512, 1)
            with self.assertRaises(ValueError):
                proj.capture(x_q, torch.empty(48, 128, dtype=torch.uint8), w_q, ws, cnt, 512, 1)
            with self.assertRaises(NotImplementedError):
                proj.eager(x_q, sc, w_q, ws, cnt, 512, 1)

    def test_moe_init_routing_sparse_and_model_gates(self):
        with ascendc_module("moe_init_routing") as mod:
            op = mod.MoeInitRoutingSparse()
            for tokens in (1, 6, 8):
                x = torch.randint(0, 120, (tokens, 4096), dtype=torch.uint8).view(FP8)
                sc = torch.randint(1, 200, (tokens, 128), dtype=torch.uint8)
                ids = torch.randint(0, 288, (tokens, 8), dtype=torch.int32)
                res = op.capture(x, sc, ids, 64)
                self.assertEqual(tuple(t.shape for t in res.outputs), ((tokens * 8, 4096), (tokens * 8, 128), (tokens * 8,), (288, 2)))
            with self.assertRaises(NotImplementedError):
                op.eager(x, sc, ids, 64)
            for t, b in ((0, 64), (9, 64), (6, 6), (6, 65)):
                with self.assertRaises(ValueError):
                    op.capture(torch.empty(t, 4096, dtype=FP8), torch.zeros(t, 128, dtype=torch.uint8), torch.zeros(t, 8, dtype=torch.int32), b)

        for decode, bs, tp, rows, expect in (
            (False, 1, 8, 6, 24), (False, 8, 8, 48, 48), (False, 16, 8, 96, 48),
            (False, 16, 8, 128, 48), (False, 16, 8, 129, 0), (True, 1, 8, 6, 0), (False, 8, 4, 48, 0),
        ):
            self.assertEqual(bridge.rms_dual_blocks(decode, bs, tp, torch.empty(rows, 4096, dtype=BF16)), expect)

    def test_mhc_pre_sinkhorn_and_split_kv_contracts(self):
        with ascendc_module("mhc_pre_sinkhorn") as mod:
            proj, rms, dual, post = mod.MhcPreProj(), mod.MhcSinkhornRmsNorm(), mod.MhcSinkhornDualMx(), mod.MhcPostSinkhorn()
            for rows, pblocks in ((1, 16), (6, 32), (48, 64), (128, 16)):
                x = torch.empty(rows, 4, 4096, dtype=BF16)
                phi = torch.empty(24, 16384, dtype=torch.float32)
                alpha, bias, gamma = torch.empty(3), torch.empty(24), torch.empty(4096, dtype=BF16)
                part = proj.capture(x, phi, pblocks).outputs[0]
                self.assertEqual(part.shape, (rows, pblocks, 32))
                b = min(rows, 64)
                self.assertEqual(len(rms.capture(x, part, alpha, bias, gamma, 1e-20, 1e-6, 1e-5, b).outputs), 1)
                self.assertEqual(len(dual.capture(x, part, alpha, bias, gamma, 1e-20, 1e-6, 1e-5, b, 1).outputs), 5)
                self.assertEqual(len(post.capture(part, alpha, bias, 1e-20, 1e-6, b).outputs), 2)
            with self.assertRaises(ValueError):
                proj.capture(torch.empty(0, 4, 4096, dtype=BF16), torch.empty(24, 16384), 16)

        with ascendc_module("split_kv_attention") as mod:
            prep, merge = mod.SplitKvPrepare(), mod.AttentionLseMerge()
            q = torch.empty(6, 16, 512, dtype=BF16)
            idx = torch.empty(6, 1, 2048, dtype=torch.int32)
            pages = torch.empty(1, 32, dtype=torch.int32)
            kv = torch.empty(1, dtype=torch.int32)
            res = prep.capture(q, idx, pages, kv, 4, 512, 16)
            self.assertEqual(tuple(t.shape for t in res.outputs), ((24, 16, 512), (24, 1, 512), (4, 32), (4,)))
            out = merge.capture(torch.empty(24, 16, 512, dtype=BF16), torch.empty(1, 24, 16), torch.empty(1, 24, 16), 6, 4, 24)
            self.assertEqual(out.outputs[0].shape, (6, 16, 512))
            with self.assertRaises(NotImplementedError):
                merge.eager(torch.empty(24, 16, 512, dtype=BF16), torch.empty(1, 24, 16), torch.empty(1, 24, 16), 6, 4, 24)

    def test_fatal_device_error_detection_and_propagation(self):
        self.assertFalse(_device.is_fatal_device_error(RuntimeError("no room left")))
        self.assertFalse(_device.is_fatal_device_error(RuntimeError("boom")))
        chained = RuntimeError("wrapper")
        chained.__cause__ = MemoryError("oom")
        self.assertTrue(_device.is_fatal_device_error(chained))
        self.assertTrue(_device.is_fatal_device_error(OSError("aclrt launch failed")))

        dev = NS(type="npu", index=0)
        with (
            patch("sgl_npu_mega.operators.ascendc._payload.has_kernels", return_value=True),
            patch.object(torch, "npu", NS(get_device_name=lambda _: "Ascend950DT"), create=True),
        ):
            for err in (MemoryError("device oom"), RuntimeError("aclrtSynchronizeStream failed")):
                with patch.object(_device, "_vector_core_count", side_effect=err), self.assertRaises(type(err)):
                    _device.available_vector_cores(dev, "rms_dual_mx_quant")
            with patch.object(_device, "_vector_core_count", side_effect=RuntimeError("probe unavailable")):
                self.assertEqual(_device.available_vector_cores(dev, "rms_dual_mx_quant"), 0)

    def test_toolkit_rejects_invalid_roots(self):
        from sgl_npu_mega.operators.native.toolkit import toolkit_op_supports

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "toolkit"
            self.assertFalse(toolkit_op_supports(str(path), "SwigluMxQuant"))
            path.touch()
            self.assertFalse(toolkit_op_supports(str(path), "RmsNorm"))

    def test_fatal_causes_bypass_operator_fallback(self):
        from sgl_npu_mega.operators.native import swiglu_mx_quant as swiglu
        from sgl_npu_mega.operators.triton import metadata_refresh as refresh

        gate = Mock(spec=torch.Tensor, device=NS(type="npu"), dtype=BF16, ndim=2, shape=(1, 128))
        gate.is_contiguous.return_value = True
        for cause in (MemoryError(), RuntimeError("aclrt launch failed")):
            error = RuntimeError("CANN compile failed")
            error.__cause__ = cause
            with (patch.object(swiglu, "_toolkit_supports_clamped_swiglu_mx_quant", return_value=True),
                  patch.object(swiglu, "swiglu_mx_quant") as op):
                op.return_value.capture_inputs.side_effect = error
                with self.assertRaises(RuntimeError) as raised:
                    swiglu.record_swiglu_mx_quant(None, gate)
                self.assertIs(raised.exception, error)
            with (patch.object(refresh, "_TRITON_READY", None),
                  patch("builtins.__import__", side_effect=error)):
                with self.assertRaises(RuntimeError) as raised:
                    refresh._load_triton_kernels()
                self.assertIs(raised.exception, error)
                self.assertIsNone(refresh._TRITON_READY)

    def test_triton_metadata_refresh_entry_guards_and_cache_dir(self):
        from sgl_npu_mega.operators.triton import metadata_refresh as triton_refresh

        # Non-NPU tensors and out-of-bounds shapes must return False cleanly without invoking Triton.
        i32_1 = torch.zeros(1, dtype=torch.int32)
        i32_2 = torch.zeros(2, dtype=torch.int32)
        i32_6 = torch.zeros(6, dtype=torch.int32)
        i32_8 = torch.zeros(8, dtype=torch.int32)
        b_1 = torch.zeros(1, dtype=torch.bool)
        b_2 = torch.zeros(2, dtype=torch.bool)
        b_6 = torch.zeros(6, dtype=torch.bool)
        kda_outs = (b_1, b_1, i32_1, i32_1, i32_2, i32_1, i32_1, i32_6)
        vec_tensors = (i32_6, i32_8, b_6, i32_2, b_2)
        self.assertFalse(triton_refresh.try_triton_verify_prepare_fused(
            i32_1, i32_1, i32_2, kda_outs, i32_1, i32_1, i32_1, i32_2, i32_6, i32_1,
            vec_tensors, i32_6, i32_1, torch.zeros(6, 32, dtype=torch.int32),
            batch=1, width=6, pool_size=4, working_slots=8, scratch_slots=8,
            request_slots=16, cache_slots=64, is_short=True,
        ))
        self.assertFalse(triton_refresh.try_triton_verify_prepare_fused(
            i32_1, i32_1, None, kda_outs, i32_1, i32_1, i32_1, i32_2, i32_6, None,
            vec_tensors, i32_6, i32_1, torch.zeros(6, 32, dtype=torch.int32),
            batch=17, width=6, pool_size=4, working_slots=8, scratch_slots=8,
            request_slots=16, cache_slots=64, is_short=True,
        ))
        # Triton 3.x runtime OutOfResources must be recognized as a fallback-eligible compile error,
        # and uncompiled kernels must decline launch during active stream capture without JIT compilation.
        from unittest.mock import MagicMock

        OutOfResources = type("OutOfResources", (RuntimeError,), {"__module__": "triton.runtime.errors"})
        self.assertTrue(triton_refresh._is_triton_compile_error(OutOfResources("shared mem exceeded")))
        fake_kernel = MagicMock()
        with (
            patch.object(triton_refresh, "_load_triton_kernels", return_value={"draft_stage": fake_kernel}),
            patch.object(triton_refresh, "_is_stream_capturing", return_value=True),
        ):
            self.assertFalse(triton_refresh._launch_triton("draft_stage", NS(type="npu"), ("cold_key",), (1,)))
        fake_kernel.__getitem__.assert_not_called()

    def test_steps7_windows_and_device_probe_nonfatal(self):
        from sgl_npu_mega.models.glm53_flash.glm53_flash_moe import dense_rms_mx_quant_core_num

        with ascendc_module("mx_ops") as mod:
            op = mod.MxGroupedProjectionOp()
            for rows, sparse in ((64, 1), (96, 0), (256, 0), (512, 0), (1024, 0)):
                res = op.capture(
                    torch.zeros((rows, 4096), dtype=FP8), torch.zeros((rows, 64, 2), dtype=torch.uint8),
                    torch.zeros((288, 512, 4096), dtype=FP8), torch.zeros((288, 512, 64, 2), dtype=torch.uint8),
                    torch.zeros(576 if sparse else 288, dtype=torch.int64), 512, sparse,
                )
                self.assertEqual(tuple(res.outputs[0].shape), (rows, 512))
        self.assertGreater(bridge.rms_dual_blocks(False, 16, 8, torch.zeros((128, 4096), dtype=BF16)), 0)
        self.assertEqual(dense_rms_mx_quant_core_num(65, vector_cores=64), 13)
        self.assertEqual(dense_rms_mx_quant_core_num(91, vector_cores=64), 13)
        with patch.object(_device, "_vector_core_count", side_effect=RuntimeError("Cannot query AIV core count for NPU 0 (rc=207000, count=0)")):
            self.assertEqual(_device.safe_vector_core_count(0, default=48), 48)
        self.assertFalse(_device.is_fatal_device_error(RuntimeError("Cannot query AIV core count for NPU 0 (rc=207000, count=0)")))

    def test_pool_key_indexer_aiv1_flag_drain_overlay(self):
        import json
        from bladert.graph.capture import UnsupportedNativeCapture
        from sgl_npu_mega.operators.native import pool_key_indexer as pki

        entry_set = (
            "    if ASCEND_IS_AIV {\n"
            "        CrossCoreSetFlag<PkiCommon::ConstInfo::PKI_SYNC_MODE4, PIPE_V>(PkiCommon::ConstInfo::CROSS_VC_EVENT + 0);\n"
            "        CrossCoreSetFlag<PkiCommon::ConstInfo::PKI_SYNC_MODE4, PIPE_V>(PkiCommon::ConstInfo::CROSS_VC_EVENT + 1);\n"
            "    }\n"
        )
        leak_920 = (
            "    if ASCEND_IS_AIV {\n"
            "        vectorService.FreeEventID();\n"
            "    } else {\n"
            "        matmulService.FreeEventID();\n"
            "        CrossCoreWaitFlag<PkiCommon::ConstInfo::PKI_SYNC_MODE4, PIPE_FIX>(PkiCommon::ConstInfo::CROSS_VC_EVENT + 0);\n"
            "        CrossCoreWaitFlag<PkiCommon::ConstInfo::PKI_SYNC_MODE4, PIPE_FIX>(PkiCommon::ConstInfo::CROSS_VC_EVENT + 1);\n"
            "    }"
        )
        leak_921 = (
            "    if ASCEND_IS_AIC {\n"
            "        matmulService.FreeEventID();\n"
            "        CrossCoreWaitFlag<PkiCommon::ConstInfo::PKI_SYNC_MODE4, PIPE_FIX>(PkiCommon::ConstInfo::CROSS_VC_EVENT + 0);\n"
            "        CrossCoreWaitFlag<PkiCommon::ConstInfo::PKI_SYNC_MODE4, PIPE_FIX>(PkiCommon::ConstInfo::CROSS_VC_EVENT + 1);\n"
            "    }"
        )
        fixed_epilogue = (
            "    if ASCEND_IS_AIC {\n"
            "        matmulService.FreeEventID();\n"
            "        CrossCoreWaitFlag<PkiCommon::ConstInfo::PKI_SYNC_MODE4, PIPE_FIX>(PkiCommon::ConstInfo::CROSS_VC_EVENT + 0);\n"
            "        CrossCoreWaitFlag<PkiCommon::ConstInfo::PKI_SYNC_MODE4, PIPE_FIX>(PkiCommon::ConstInfo::CROSS_VC_EVENT + 1);\n"
            "        CrossCoreWaitFlag<PkiCommon::ConstInfo::PKI_SYNC_MODE4, PIPE_FIX>(\n"
            "            PkiCommon::ConstInfo::CROSS_VC_EVENT + 0 + PkiCommon::ConstInfo::AIV0_AIV1_OFFSET);\n"
            "        CrossCoreWaitFlag<PkiCommon::ConstInfo::PKI_SYNC_MODE4, PIPE_FIX>(\n"
            "            PkiCommon::ConstInfo::CROSS_VC_EVENT + 1 + PkiCommon::ConstInfo::AIV0_AIV1_OFFSET);\n"
            "    }"
        )

        def _make_fake_cann(root: Path, epilogue: str, *, extra_hdr: str = "// aux v1\n",
                            common_hdr: str = "// common v1\n", op_iface: str = "pool_key_indexer",
                            readonly_header: bool = False):
            hdr = root / pki._PKI_ARCH35_REL
            hdr.parent.mkdir(parents=True, exist_ok=True)
            hdr.write_text(f"void PoolKeyIndexerKernel<LIT>::ProcessMain() {{\n{entry_set}{epilogue}\n}}\n", encoding="utf-8")
            (hdr.parent / "aux.h").write_text(extra_hdr, encoding="utf-8")
            (root / pki._PKI_FRONTEND_REL).parent.mkdir(parents=True, exist_ok=True)
            (root / pki._PKI_FRONTEND_REL).write_text("# frontend\n", encoding="utf-8")
            (root / pki._PKI_COMMON_DIR_REL).mkdir(parents=True, exist_ok=True)
            (root / pki._PKI_COMMON_DIR_REL / "common.h").write_text(common_hdr, encoding="utf-8")
            cfg = root / "opp/built-in/op_impl/ai_core/tbe/config/ascend950/aic-ascend950-ops-info.json"
            cfg.parent.mkdir(parents=True, exist_ok=True)
            cfg.write_text(json.dumps({
                "PoolKeyIndexer": {"opFile": {"value": "pool_key_indexer"}, "opInterface": {"value": op_iface}},
            }), encoding="utf-8")
            if readonly_header:
                os.chmod(hdr, 0o444)

        for tag, leak_block, ro in (("920", leak_920, True), ("921", leak_921, False)):
            with tempfile.TemporaryDirectory() as tmp:
                cann = Path(tmp) / f"cann_{tag}"
                cache_base = Path(tmp) / "cache"
                _make_fake_cann(cann, leak_block, readonly_header=ro)
                pki._builtin_pki_flag_drain_vendor_opp.cache_clear()
                try:
                    st = bridge.standard_cann_status(str(cann))
                    self.assertFalse(st["standard_cann_only"])
                    self.assertTrue(st["pki_flag_drain_required"])
                    self.assertEqual(st["pki_flag_drain_status"], "patch")
                    with (
                        patch.object(pki, "active_toolkit_root", return_value=str(cann)),
                        patch.object(pki, "_overlay_cache_base", return_value=cache_base),
                    ):
                        result = pki._builtin_pki_flag_drain_vendor_opp()
                    target, ns, tracked = result
                    self.assertEqual(ns, pki._PKI_VENDOR_NS)
                    self.assertTrue((target / ".ready").is_file())
                    self.assertTrue(any(p.endswith("pool_key_indexer_kernel_arch35.h") for p in tracked))
                    patched = (target / pki._PKI_STAGED_HEADER_REL).read_text(encoding="utf-8")
                    self.assertIn("CROSS_VC_EVENT + 0 + PkiCommon::ConstInfo::AIV0_AIV1_OFFSET", patched)
                    self.assertIn("CROSS_VC_EVENT + 1 + PkiCommon::ConstInfo::AIV0_AIV1_OFFSET", patched)

                    # Corrupted cached overlay must fail closed with UnsupportedNativeCapture.
                    (target / pki._PKI_STAGED_HEADER_REL).write_text("// corrupted\n", encoding="utf-8")
                    pki._builtin_pki_flag_drain_vendor_opp.cache_clear()
                    with (
                        patch.object(pki, "active_toolkit_root", return_value=str(cann)),
                        patch.object(pki, "_overlay_cache_base", return_value=cache_base),
                        self.assertRaises(UnsupportedNativeCapture),
                    ):
                        pki._builtin_pki_flag_drain_vendor_opp()
                finally:
                    if ro:
                        os.chmod(cann / pki._PKI_ARCH35_REL, 0o644)
                    pki._builtin_pki_flag_drain_vendor_opp.cache_clear()

        # Auxiliary header, common header, and registry changes must rotate the overlay digest.
        with tempfile.TemporaryDirectory() as tmp:
            cann = Path(tmp) / "cann_digest"
            cache_base = Path(tmp) / "cache"
            digests = []
            for kwargs in ({}, {"extra_hdr": "// aux v2\n"}, {"common_hdr": "// common v2\n"}, {"op_iface": "pki_v2"}):
                _make_fake_cann(cann, leak_920, **kwargs)
                pki._builtin_pki_flag_drain_vendor_opp.cache_clear()
                try:
                    with (
                        patch.object(pki, "active_toolkit_root", return_value=str(cann)),
                        patch.object(pki, "_overlay_cache_base", return_value=cache_base),
                    ):
                        digests.append(pki._builtin_pki_flag_drain_vendor_opp()[0].name)
                finally:
                    pki._builtin_pki_flag_drain_vendor_opp.cache_clear()
            self.assertEqual(len(set(digests)), 4)

        # Already-fixed upstream header cleanly falls back to built-in OPP (vendor_opp=None).
        with tempfile.TemporaryDirectory() as tmp:
            cann = Path(tmp) / "cann_fixed"
            _make_fake_cann(cann, fixed_epilogue)
            st = bridge.standard_cann_status(str(cann))
            self.assertTrue(st["standard_cann_only"])
            self.assertFalse(st["pki_flag_drain_required"])
            self.assertEqual(st["pki_flag_drain_status"], "clean")
            pki._builtin_pki_flag_drain_vendor_opp.cache_clear()
            try:
                with patch.object(pki, "active_toolkit_root", return_value=str(cann)):
                    self.assertIsNone(pki._builtin_pki_flag_drain_vendor_opp())
            finally:
                pki._builtin_pki_flag_drain_vendor_opp.cache_clear()

        # Unrecognized leak variants (inline comment or rewritten CROSS_VC_EVENT) must fail closed.
        for tag, custom_entry, custom_epi in (
            ("commented", entry_set, leak_920.replace("FreeEventID();", "FreeEventID(); // note")),
            ("rewritten", entry_set.replace("CROSS_VC_EVENT + 0", "CROSS_VC_EVENT"), leak_920.replace("FreeEventID();", "FreeEventID(); // note")),
        ):
            with tempfile.TemporaryDirectory() as tmp:
                cann = Path(tmp) / f"cann_{tag}"
                _make_fake_cann(cann, custom_epi)
                hdr = cann / pki._PKI_ARCH35_REL
                hdr.write_text(f"void PoolKeyIndexerKernel<LIT>::ProcessMain() {{\n{custom_entry}{custom_epi}\n}}\n", encoding="utf-8")
                st = bridge.standard_cann_status(str(cann))
                self.assertFalse(st["standard_cann_only"])
                self.assertEqual(st["pki_flag_drain_status"], "unsafe")
                pki._builtin_pki_flag_drain_vendor_opp.cache_clear()
                try:
                    with (
                        patch.object(pki, "active_toolkit_root", return_value=str(cann)),
                        self.assertRaises(UnsupportedNativeCapture),
                    ):
                        pki._builtin_pki_flag_drain_vendor_opp()
                finally:
                    pki._builtin_pki_flag_drain_vendor_opp.cache_clear()

        # Cold-start concurrent publish race: target absent at exists() check, published before os.replace -> reuse cleanly.
        with tempfile.TemporaryDirectory() as tmp:
            cann = Path(tmp) / "cann_race"
            cache_dir = Path(tmp) / "cache_race"
            _make_fake_cann(cann, leak_920)
            orig_replace = pki.os.replace

            def _racy_replace(src, dst):
                orig_replace(src, dst)
                raise OSError(errno.EEXIST, "concurrently published")

            pki._builtin_pki_flag_drain_vendor_opp.cache_clear()
            try:
                with (
                    patch.object(pki, "active_toolkit_root", return_value=str(cann)),
                    patch.object(pki, "_overlay_cache_base", return_value=cache_dir),
                    patch.object(pki.os, "replace", side_effect=_racy_replace),
                ):
                    vendor_dir, ns, _ = pki._builtin_pki_flag_drain_vendor_opp()
                self.assertEqual(ns, pki._PKI_VENDOR_NS)
                self.assertTrue((vendor_dir / ".ready").is_file())
            finally:
                pki._builtin_pki_flag_drain_vendor_opp.cache_clear()

        # Fused MX MLP fallback on UnsupportedNativeCapture must preserve swiglu_limit via npu_clipped_swiglu.
        from sgl_npu_mega.models.glm53_flash import glm53_flash_moe as moe_mod
        from sgl_npu_mega.operators.native import swiglu_mx_quant as swiglu_mod

        fake_dev = NS(type="npu", index=0)
        w_gu = Mock(spec=torch.Tensor, device=fake_dev, shape=(64, 128))
        w_dn = Mock(spec=torch.Tensor, device=fake_dev, shape=(64, 64))
        s_gu, s_dn = Mock(spec=torch.Tensor), Mock(spec=torch.Tensor)
        gu_m = NS(weight=w_gu, weight_scale_inv=s_gu)
        dn_m = NS(weight=w_dn, weight_scale_inv=s_dn)
        mlp = NS(swiglu_limit=10.0, act_fn=Mock(side_effect=AssertionError("unclipped act_fn must not be called")))
        hidden = Mock(spec=torch.Tensor, device=fake_dev, dtype=BF16, ndim=2, shape=(4, 64))
        hidden.is_contiguous.return_value = True
        gate_up, clipped, out_t = Mock(name="gate_up"), Mock(name="clipped"), Mock(name="out")
        extracted = (gu_m, dn_m, w_gu, s_gu, w_dn, s_dn, w_gu, s_gu, w_dn, s_dn)
        fake_npu_mod = NS(npu_clipped_swiglu=Mock(return_value=clipped))
        with (
            patch.object(swiglu_mod, "supports_swiglu_mx_quant", return_value=True),
            patch.object(swiglu_mod, "record_swiglu_mx_quant", side_effect=UnsupportedNativeCapture("fallback")),
            patch.object(moe_mod, "mx_linear", side_effect=[gate_up, out_t]) as mx_lin,
            patch.dict("sys.modules", {"torch_npu": fake_npu_mod}),
        ):
            res = moe_mod.forward_glm53_flash_fused_mx_mlp(object(), mlp, hidden, extracted=extracted)
        self.assertIs(res, out_t)
        fake_npu_mod.npu_clipped_swiglu.assert_called_once_with(
            gate_up, dim=-1, alpha=1.0, limit=10.0, bias=0.0, interleaved=False,
        )
        self.assertIs(mx_lin.call_args_list[1].args[0], clipped)

        # Both BF16 (-1) and FP8 (0) contracts must forward vendor_opp and keep sync_all variants.
        fake_vendor = (Path("/tmp/fake_pki_overlay"), pki._PKI_VENDOR_NS, ("op_impl/ai_core/tbe/a.h",))
        for qm in (-1, 0):
            pki.pool_key_indexer.cache_clear()
            try:
                with patch.object(pki, "_builtin_pki_flag_drain_vendor_opp", return_value=fake_vendor):
                    op = pki.pool_key_indexer(6, 1, quant_mode=qm)
                self.assertEqual(op.vendor_opp, fake_vendor)
                self.assertEqual(len(op.variants), 1)
                self.assertEqual(op.variants[0][1].vendor_opp, fake_vendor)
            finally:
                pki.pool_key_indexer.cache_clear()


if __name__ == "__main__":
    unittest.main()
