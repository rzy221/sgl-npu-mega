"""Contract tests for GLM-5.3-Flash Target admission, KV/KPool/KDA bindings, guards, and replay."""

from __future__ import annotations

import os
import subprocess
import unittest
import weakref
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

try:  # BladeRT-only dependencies: the CPU unit gate must skip, not fail
    import torch
    import bladert  # noqa: F401
except Exception as exc:  # pragma: no cover - depends on the runner
    raise unittest.SkipTest(f"requires torch and bladert: {exc}") from exc

from tests.unit._fixtures import require_modules
from sgl_npu_mega.integration.tensor_bind import AddressChangedError
from sgl_npu_mega.models.glm53_flash import glm53_flash_bridge as bridge
from sgl_npu_mega.models.glm53_flash import glm53_flash_cache as cache
from sgl_npu_mega.models.glm53_flash import glm53_flash_session as sess
from sgl_npu_mega.models.glm53_flash import glm53_flash_target_graph as tgt


def _make_pool(*, fp8: bool = True, slots: int = 1024, page_size: int = 512, layers=(3, 7)):
    dtype = cache.FP8 if fp8 else torch.bfloat16
    kv_dim = 528 if fp8 else 576
    k_bufs = {i: torch.zeros(slots, 1, kv_dim, dtype=torch.uint8 if fp8 else dtype) for i in range(max(layers) + 1)}
    idx_k = {i: torch.zeros(slots, 1, 132 if fp8 else 128, dtype=torch.uint8 if fp8 else torch.bfloat16) for i in layers}
    idx_s = {i: torch.zeros(slots, 1, dtype=torch.float32) for i in layers}
    full = NS(
        page_size=page_size,
        kv_cache_dtype="fp8_e4m3" if fp8 else "bfloat16",
        k_buffer=k_bufs,
        get_key_buffer=lambda layer_id: k_bufs[layer_id],
        index_k_with_scale_buffer=idx_k if fp8 else None,
        index_k_buffer=None if fp8 else idx_k,
        index_score_buffer=idx_s,
        layer_id_to_full_idx={lid: idx for idx, lid in enumerate(layers)},
    )
    conv = {0: torch.zeros(16, 4, 3072, dtype=torch.bfloat16)}
    rec = {0: torch.zeros(16, 8, 128, 128, dtype=torch.float32)}
    lin = NS(
        conv_state=conv,
        recurrent_state=rec,
        layer_id_to_lin_idx={0: 0},
    )
    return NS(
        page_size=page_size,
        kv_cache_dtype="fp8_e4m3" if fp8 else "bfloat16",
        full_kv_pool=full,
        mamba_pool=lin,
        get_key_buffer=full.get_key_buffer,
        k_buffer=k_bufs,
    )


class TargetAdmissionAndGuardTests(unittest.TestCase):
    @patch("bladert.graph.compile.scheduling.SCHEDULING_MODE", "dynamic")
    def test_dynamic_scheduling_declines_target(self):
        errors, target = bridge.accept(None, None, draft=False, steps=5)
        self.assertIsNone(target)
        self.assertIn("SCHEDULING_MODE=static", errors[0])

    def test_short_recapture_and_stage_prewarm(self):
        require_modules("sglang.srt.runtime_context")
        from sgl_npu_mega.integration.routing import TargetRoute

        batch = NS(batch_size=2, input_ids=torch.zeros(12))
        br = NS(decode_mode=False, stage_capture_batch=Mock(return_value=nullcontext(batch)))
        generic = NS(fp8_verify_tp8=True, kpool_read=NS(pool_size=4))
        backend = Mock()
        backend.npu_binding = NS(steps=5, runtime=NS(mega_model=NS(tp_size=8, borrowed_tensors=())))
        short_shapes = []
        with (patch.object(sess, "ctrl_admit", return_value=bool),
              patch.object(tgt, "VerifyGraphBindings") as bindings,
              patch.object(tgt, "_record_target_verify"),
              patch.object(tgt, "_agree_target_capture", return_value=True),
              patch.object(tgt, "run_static_tuning")):
            for value in ("0", "1"):
                with patch.dict(os.environ, SGLANG_NPU_MK_STAGE_PREWARM=value):
                    entry = tgt.capture_target_session(
                        br, backend, 2, batch, mode="target_verify", variant=TargetRoute.SHORT,
                        runner=backend._decode_runner, generic=(None, generic),
                        short_shapes=tuple(short_shapes), borrow_kv=backend._borrow_capture_kv,
                        synchronize=backend._device_module.synchronize,
                    )
                self.assertIsNotNone(entry)
                short_shapes.append(2)
                self.assertIs(br.stage_capture_batch.call_args.kwargs["borrow_kv"].keywords["admit"], bool)
                self.assertEqual(bindings.return_value.prewarm_triton_refresh.call_count, int(value))

    def test_hadamard_cache_checks_live_storage_per_pool(self):
        pool = Mock(full_attention_layer_id_mapping=[3])
        kv = torch.empty(1, 128, 1, 528, dtype=torch.float8_e4m3fn)
        index, tail = torch.empty(1, 128, 1, 128, dtype=kv.dtype), torch.empty(1, 1, 128, dtype=torch.bfloat16)
        h = cache._sylvester_hadamard_128().clone()
        with (patch.object(cache, "validate_kv", return_value=kv),
              patch.object(cache, "_kpool_buffers", lambda *_: (0, index, tail, tail, torch.ones(index.shape[:-1]), h)),
              patch.object(torch, "allclose", wraps=torch.allclose) as check):
            cache.validate_target_pool(pool, [3])
            cache.validate_target_pool(pool, [3])
            self.assertEqual(check.call_count, 1)
            cache.validate_target_pool(Mock(full_attention_layer_id_mapping=[3]), [3])
            self.assertEqual(check.call_count, 2)
            h.set_(torch.zeros_like(h))
            with self.assertRaisesRegex(ValueError, "Sylvester"):
                cache.validate_target_pool(pool, [3])
        ref = weakref.ref(h)
        del h
        self.assertIsNone(ref())

    def test_padding_and_kda_slot_validation(self):
        self.assertTrue(cache.valid_padding(0, 1))
        self.assertTrue(cache.valid_padding(2, 8, 6))
        self.assertFalse(cache.valid_padding(8, 8))
        self.assertFalse(cache.valid_padding(-1, 8))
        self.assertFalse(cache.valid_padding(True, 8))

        cache.validate_host_kda_slots([0, 1], [0, 1, 2, 3], batch_size=2, working_slots=4, scratch_slots=8)
        # Out-of-range padding slots are skipped; duplicate active slots or short mirrors must raise ValueError.
        cache.validate_host_kda_slots([0, 4], [0, -1], batch_size=2, working_slots=4, scratch_slots=8)
        with self.assertRaises(ValueError):
            cache.validate_host_kda_slots([1, 1], [0, 1], batch_size=2, working_slots=4, scratch_slots=8)
        with self.assertRaises(ValueError):
            cache.validate_host_kda_slots([0], [0, 1], batch_size=2, working_slots=4, scratch_slots=8)

    def test_target_short_verify_eligibility_and_threshold(self):
        br = bridge.Glm53FlashTargetBridge(model=object(), decode_mode=False, width=6)
        spec = NS(draft_token_num=6, spec_steps=5, topk=1, seq_lens_sum=300)
        batch = NS(
            batch_size=2,
            num_padding=0,
            max_seq_len_override=None,
            max_seq_len_host=200,
            input_ids=torch.zeros(12, dtype=torch.int64),
            out_cache_loc=torch.zeros(12, dtype=torch.int64),
            forward_mode=NS(is_target_verify=lambda: True, is_decode=lambda: False),
            actual_forward_mode=NS(is_target_verify=lambda: True),
            spec_info=spec,
        )
        self.assertTrue(br.supports_batch_layout(batch, "target_verify", steps=5))
        # Padded verify allows live_tokens out_cache_loc during replay, while capture or missing out_cache_loc declines.
        padded_batch = NS(**vars(batch))
        padded_batch.num_padding = 1
        padded_batch.out_cache_loc = torch.zeros(6, dtype=torch.int64)
        self.assertTrue(br.supports_batch_layout(padded_batch, "target_verify", steps=5, capture=False))
        self.assertFalse(br.supports_batch_layout(padded_batch, "target_verify", steps=5, capture=True))
        padded_batch.out_cache_loc = None
        self.assertFalse(br.supports_batch_layout(padded_batch, "target_verify", steps=5, capture=False))
        self.assertTrue(br.can_use_short_context(batch, "target_verify", steps=5, seq_lens=[100, 200]))
        # At or above 2048 visible tokens, short context must decline back to generic.
        self.assertFalse(br.can_use_short_context(batch, "target_verify", steps=5, seq_lens=[100, 2042]))
        batch.max_seq_len_override = 1024
        self.assertFalse(br.can_use_short_context(batch, "target_verify", steps=5, seq_lens=[100, 200]))

    def test_decode_checkpoint_detection_uses_cpu_mask_and_grid(self):
        b_mask = NS(mamba_track_mask_cpu=[False, True], mamba_track_mask=object(), seq_lens_cpu=[10, 20])
        self.assertTrue(tgt._decode_may_track_checkpoint(b_mask))
        b_mask.mamba_track_mask_cpu = [False, False]
        self.assertFalse(tgt._decode_may_track_checkpoint(b_mask))
        b_nomask = NS(mamba_track_mask_cpu=None, mamba_track_mask=None, seq_lens_cpu=[512])
        self.assertFalse(tgt._decode_may_track_checkpoint(b_nomask))
        b_grid = NS(mamba_track_mask_cpu=None, mamba_track_mask=object(), seq_lens_cpu=[512, 100])
        with patch.object(tgt, "_get_mamba_track_grid", return_value=lambda _: 512):
            self.assertTrue(tgt._decode_may_track_checkpoint(b_grid))
            b_grid.seq_lens_cpu = [511, 100]
            self.assertFalse(tgt._decode_may_track_checkpoint(b_grid))

    def test_static_session_and_target_session_close(self):
        closed = []
        runtime = NS(close=lambda: closed.append("runtime"))
        unit = NS(runtime=runtime, outputs=torch.zeros(2, 4))
        bindings = NS(close=lambda: closed.append("bindings"))
        entry = tgt._TargetSession(unit, bindings)
        self.assertIs(entry[0], unit)
        self.assertIs(entry[1], bindings)
        entry.close()
        self.assertEqual(closed, ["runtime", "bindings"])

        # _TargetSession.close still closes bindings if unit.close raises, without masking the primary error.
        b_closed = []
        failing_unit = NS(runtime=NS(close=Mock(side_effect=RuntimeError("unit close boom"))))
        failing_entry = tgt._TargetSession(failing_unit, NS(close=lambda: b_closed.append("bindings")))
        with self.assertRaisesRegex(RuntimeError, "unit close boom"):
            failing_entry.close()
        self.assertEqual(b_closed, ["bindings"])

        # Cleanup isolation: failing session close and on_cleanup hook must not skip remaining closes or parent cleanup.
        require_modules("sglang.srt.hardware_backend.npu.graph_runner.npu_cudagraph_backend")
        from sgl_npu_mega.integration.graph_backend import MegaGraphBackend, NPUCudaGraphBackend

        order = []
        b = object.__new__(MegaGraphBackend)
        b._device_module = NS(synchronize=Mock())
        b._sessions = {
            1: NS(runtime=NS(close=lambda: order.append("s1"))),
            2: NS(runtime=NS(close=Mock(side_effect=RuntimeError("s2 boom")))),
            3: NS(runtime=NS(close=lambda: order.append("s3"))),
        }
        b._short_sessions = {}
        b._step_sessions = {4: NS(runtime=NS(close=lambda: order.append("step4")))}
        b._output_copies = {"k": ([], 0)}
        b._output_copy_shapes = {1: {"k"}}
        b.npu_binding = NS(bridge=type("B", (), {"on_cleanup": staticmethod(lambda _b: (_ for _ in ()).throw(RuntimeError("hook boom")))})())
        with patch.object(NPUCudaGraphBackend, "cleanup", side_effect=lambda: order.append("parent")), \
             self.assertRaisesRegex(RuntimeError, "Graph cleanup failed"):
            b.cleanup()
        self.assertEqual(order, ["s1", "s3", "step4", "parent"])
        self.assertEqual(set(b._sessions), {2})
        self.assertFalse(b._output_copies)

        # _VERIFIED_CTRL_GROUP stays alive until the last registered owner cleans up.
        sess._VERIFIED_CTRL_GROUP = ("gloo", 8)
        sess._VERIFIED_CTRL_OWNERS.clear()
        sess._VERIFIED_CTRL_OWNERS.update({"Verify", "Draft"})
        sess.clear_verified_tp_control_group("Verify")
        self.assertEqual(sess.verified_tp_control_group(), ("gloo", 8))
        sess.clear_verified_tp_control_group("Draft")
        self.assertIsNone(sess.verified_tp_control_group())

        # StaticSession validates shapes/dtypes and bound-input storage addresses.
        t_in = torch.zeros(2, 4)
        s = sess.StaticSession(
            inputs=(t_in,), outputs=(t_in,), runtime=NS(run=Mock(), close=Mock()), bound_inputs=frozenset({0}),
        )
        self.assertTrue(s.accepts(t_in))
        self.assertFalse(s.accepts(torch.zeros(3, 4)))
        with self.assertRaises(AddressChangedError):
            s.accepts(torch.zeros(2, 4))

    def test_masked_write_and_kpool_read_write_plans(self):
        table = torch.zeros(8, 4, dtype=torch.float32)
        rows = torch.tensor([1, 3, 1], dtype=torch.int64)
        valid = torch.tensor([True, False, True])
        vals = torch.tensor([[1.0] * 4, [2.0] * 4, [5.0] * 4])
        out = cache.masked_write(table, rows, valid, vals)
        self.assertTrue(torch.equal(out[1], torch.full((4,), 5.0)))
        self.assertTrue(torch.equal(out[3], torch.zeros(4)))
        # Row 0 is protected when protect_zero=True.
        out0 = cache.masked_write(table.clone(), torch.tensor([0]), torch.tensor([True]), torch.ones(1, 4), protect_zero=True)
        self.assertTrue(torch.equal(out0[0], torch.zeros(4)))

        # KPool read plan clamps lengths >= 1 and marks valid/tail columns cleanly.
        positions = torch.tensor([5, 11], dtype=torch.int64)
        ends = torch.tensor([1, 2], dtype=torch.int64)
        lengths = torch.tensor([0, 3], dtype=torch.int64)
        tails = torch.tensor([0, 1], dtype=torch.int64)
        pages = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32)
        row_ids = torch.arange(2, dtype=torch.int64)
        cols = torch.arange(8, dtype=torch.int64)[None, :]
        state = cache.prepare_glm53_flash_kpool_read(
            positions, ends, lengths, tails, pages, row_ids, cols, topk=4, pool_size=4,
        )
        self.assertEqual(tuple(state.keep_history.shape), (2, 8))
        self.assertGreaterEqual(int(state.lengths[:-1].min().item()), 1)

    def test_target_replay_fatal_error_propagates_or_votes(self):
        from sgl_npu_mega.integration import routing

        with self.assertRaisesRegex(RuntimeError, "bad slot"):
            routing.admit_replay("replicated", False, RuntimeError("bad slot"), fatal=True)

        with patch.object(routing, "_minimum_tp_vote", return_value=int(routing.ReplayStatus.FATAL)):
            with self.assertRaises(AddressChangedError):
                routing.admit_replay("always", True, None, fatal=True)

        with patch.object(routing, "_minimum_tp_vote", return_value=int(routing.ReplayStatus.READY)):
            self.assertTrue(routing.admit_replay("always", True, None))

    def test_publish_verify_output_double_buffers_and_isolates_metadata(self):
        class _FakeLogits:
            def __init__(self, logits, hidden, layout):
                self.next_token_logits = logits
                self.hidden_states = hidden
                self.next_token_logits_layout = layout

        logits = torch.arange(16, dtype=torch.bfloat16).reshape(2, 8)
        hidden = torch.ones(2, 4, dtype=torch.bfloat16)
        layout = NS(kind="vocab", vocab=NS(start=0, valid=8, vocab_size=8))
        raw = _FakeLogits(logits, hidden, layout)
        copied = []

        def copy_fn(key, tensor, dtype=None):
            copied.append(key)
            return tensor.clone()

        published = tgt.publish_verify_output(raw, copy_output=copy_fn, shape_key=NS(size=2))
        self.assertIsNot(published, raw)
        self.assertTrue(sess.has_verify_vocab_shard(published))
        self.assertEqual(len(copied), 2)
        self.assertTrue(torch.equal(published.next_token_logits, logits))
        published.next_token_logits_layout = None
        self.assertTrue(sess.has_verify_vocab_shard(raw))

    def test_cache_guard_rejects_pool_replacement(self):
        pool = _make_pool(fp8=True)
        self.assertEqual(pool.page_size, 512)
        k_buf = pool.full_kv_pool.k_buffer[3]
        spec = cache.tensor_layout_meta(k_buf)
        self.assertEqual(spec[1], tuple(k_buf.shape))
        self.assertEqual(spec[2], tuple(k_buf.stride()))
        self.assertEqual(spec[3], k_buf.dtype)
        # Replacing storage breaks view match.
        view = sess._view(k_buf)
        self.assertTrue(sess._matches_view(k_buf, view))
        self.assertFalse(sess._matches_view(k_buf.clone(), view))

    def test_captured_constants_survive_cache_clear_and_padded_short_context(self):
        captured = []
        tok = sess._CAPTURED_CONSTANTS.set(captured)
        try:
            q_ends, zrope = cache._split_kv_consts(torch.device("cpu"), 6, 8, 5)
        finally:
            sess._CAPTURED_CONSTANTS.reset(tok)
        self.assertEqual(captured, [q_ends, zrope])
        sess.clear_flash_runtime_caches()
        self.assertEqual(q_ends.shape, (5,))
        self.assertEqual(zrope.shape, (30, 8, 64))

        br = bridge.Glm53FlashTargetBridge(model=Mock(), decode_mode=False, width=6, pool=NS(dsa_kv_cache_store_fp8=True))
        mode = NS(is_target_verify=lambda: True, is_decode=lambda: False)
        batch = NS(
            forward_mode=mode, actual_forward_mode=mode, batch_size=4, num_padding=1,
            input_ids=torch.zeros(24, dtype=torch.int64), max_seq_len_override=None, max_seq_len_host=0,
            spec_info=NS(draft_token_num=6, spec_steps=5, topk=1, seq_lens_sum=30),
        )
        self.assertTrue(br.can_use_short_context(batch, "target_verify", steps=5, seq_lens=[10, 10, 10, 9999]))
        self.assertTrue(br.can_use_short_context(batch, "target_verify", steps=5, seq_lens=[10, 10, 10]))
        br_bf16 = bridge.Glm53FlashTargetBridge(model=Mock(), decode_mode=False, width=6, pool=NS(dsa_kv_cache_store_fp8=False))
        self.assertFalse(br_bf16.can_use_short_context(batch, "target_verify", steps=5, capture=True))

    def test_vectorized_kpool_decode_and_verify_bindings(self):
        # Non-MTP Decode binding produces vectorized buffers with safe inactive slots and exact pool rows.
        pages = torch.tensor([[0, 4, 8, 12], [16, 20, 24, 28]], dtype=torch.int32)
        requests = torch.tensor([0, 1], dtype=torch.int64)
        positions = torch.tensor([3, 2], dtype=torch.int64)
        lengths = torch.tensor([4, 4], dtype=torch.int64)
        output_slots = torch.tensor([10, 0], dtype=torch.int64)
        dec = cache.KPoolDecodeBinding(
            pages, requests, positions, lengths, output_slots,
            batch=2, pool_size=4, request_slots=4, tail_size=4, cache_pages=4,
        )
        vb = dec.vectorized_buffers
        self.assertEqual(tuple(vb.tail_rows.shape), (2,))
        self.assertEqual(tuple(vb.pool_rows.shape), (8,))
        self.assertEqual(vb.active.squeeze(-1).tolist(), [True, False])
        self.assertEqual(vb.completed.squeeze(-1).tolist(), [True, False])
        self.assertEqual(int(vb.tail_rows[0].item()), 3)
        self.assertNotEqual(int(vb.tail_rows[1].item()) // 4, 0)

        # Verify binding directly populates vectorized buffers without intermediate address tensors.
        plan = NS(
            num_draft_tokens=6,
            req=torch.tensor([0, 1], dtype=torch.int64),
            write_start=torch.tensor([2, 0], dtype=torch.int64),
            tail_logical_start=torch.tensor([0, 0], dtype=torch.int64),
            write_loc=torch.tensor([[1, 2], [3, 4]], dtype=torch.int64),
            effective_n_per_batch=torch.tensor([6, 6], dtype=torch.int64),
        )
        ver = cache.KPoolVerifyBinding(
            plan, torch.tensor([1] * 6 + [0] * 6, dtype=torch.int64),
            batch=2, width=6, pool_size=4, request_slots=4, cache_slots=16,
        )
        self.assertEqual(len(ver.triton_args()), 5)
        self.assertEqual(tuple(ver.vectorized_buffers.tail_rows.shape), (12,))
        self.assertEqual(tuple(ver.vectorized_buffers.pool_rows.shape), (16,))
        self.assertTrue(bool(ver.vectorized_buffers.active[0].item()))
        self.assertFalse(bool(ver.vectorized_buffers.active[6].item()))
        ver.bind_capture_cache_rows()
        self.assertEqual(ver.vectorized_buffers.cache_rows.tolist(), [1, 2, 3, 4])

    def test_borrow_capture_kv_sync_failure_and_two_phase_vote(self):
        from sgl_npu_mega.integration import graph_backend as gb

        free_mock = Mock()
        alloc = NS(page_size=4, alloc=lambda n: torch.arange(n, dtype=torch.int64), free=free_mock)
        backend = object.__new__(gb.MegaGraphBackend)
        backend._decode_runner = NS(model_runner=NS(token_to_kv_pool_allocator=alloc))
        backend._device_module = NS(synchronize=Mock(side_effect=RuntimeError("sync failed")))

        with patch.object(gb, "all_admit", return_value=True):
            with self.assertRaisesRegex(RuntimeError, "sync failed"):
                with backend._borrow_capture_kv(1, 4):
                    pass
        free_mock.assert_not_called()

        # When admit=None and a peer rank fails allocation, all ranks must raise rather than diverge into yield None.
        votes = iter((False,))
        backend._device_module = NS(synchronize=Mock())
        with patch.object(gb, "all_admit", side_effect=lambda ok: next(votes)):
            with self.assertRaisesRegex(RuntimeError, "MK capture KV allocation failed"):
                with backend._borrow_capture_kv(1, 4):
                    pass
        free_mock.assert_called_once()

    def test_default_target_route_preserves_out_cache_loc_guard_and_comm_agreement(self):
        from sgl_npu_mega.integration import binding as bmod
        from sgl_npu_mega.models.glm53_flash import glm53_flash_target_graph as tgraph

        class _DefaultBridge:
            def supports_batch_layout(self, batch, mode, *, steps, capture=False):
                return True

            def can_use_short_context(self, batch, mode, *, steps, capture=False, seq_lens=None):
                return False

        b = bmod.Binding(
            role="target",
            bridge=_DefaultBridge(),
            steps=5,
            draft_mode=None,
            constraints=bmod.ModelConstraints(page_size=128, kv_cache_dtype="fp8_e4m3", tp_size=8),
        )
        batch = NS(
            forward_mode=NS(is_target_verify=lambda: True, is_decode=lambda: False),
            input_ids=torch.zeros(6, dtype=torch.int64),
            batch_size=1,
            out_cache_loc=None,
            seq_lens_cpu=torch.tensor([16], dtype=torch.int32),
            input_embeds=None,
        )
        with patch.object(bmod, "window_fits", return_value=True):
            self.assertEqual(
                b.target_route(batch, generic_ready=True, short_ready=False, capture=True),
                bmod.TargetRoute.HOST,
            )

        # Empty runtime_comm must still participate in agree_comm_sequence so peer ranks never diverge.
        called = []
        with patch("sgl_npu_mega.models.glm53_flash.glm53_flash_session.ctrl_admit", return_value=lambda ok: bool(ok)), \
             patch("sgl_npu_mega.models.glm53_flash.glm53_flash_session.agree_comm_sequence",
                   side_effect=lambda seq, ctrl_group=None: called.append(seq) or True):
            ok = tgraph._agree_target_capture((1,), NS(runtime=NS(nodes=())), None, bindings=NS(_recorded_comm_ops=None))
        self.assertTrue(ok)
        self.assertEqual(called, [((), ())])

    def test_run_static_tuning_zero_warmup_stages_before_warmup_static(self):
        from contextlib import contextmanager
        from sgl_npu_mega.models.glm53_flash import glm53_flash_session as sess

        events = []

        @contextmanager
        def _stage(result=True):
            events.append("enter_stage")
            try:
                yield result
            finally:
                events.append("exit_stage")

        runtime = NS(_static_scheduling=True, warmup_static=lambda: events.append("warmup_static"))
        with patch.object(sess, "_resolve_tp_ctrl", return_value=(None, 1, True)), \
             patch.object(sess, "session_warmup_count", return_value=0):
            self.assertFalse(
                sess.run_static_tuning(
                    (4,), runtime, enabled=True,
                    post_warmup_hook=lambda: events.append("post_hook"),
                    admit=lambda ok: bool(ok), stage=lambda: _stage(True),
                )
            )
        self.assertEqual(events, ["enter_stage", "warmup_static", "exit_stage", "post_hook"])

        events.clear()
        with patch.object(sess, "_resolve_tp_ctrl", return_value=(None, 1, True)), \
             patch.object(sess, "session_warmup_count", return_value=0):
            self.assertFalse(
                sess.run_static_tuning(
                    (4,), runtime, enabled=True,
                    post_warmup_hook=lambda: events.append("post_hook"),
                    admit=lambda ok: bool(ok), stage=lambda: _stage(False),
                )
            )
        self.assertEqual(events, ["enter_stage", "exit_stage"])

    @contextmanager
    def _verify_collectives(self, cores=64, rows=4):
        import tempfile
        from pathlib import Path
        from sgl_npu_mega.models.glm53_flash import glm53_flash_session as sess

        dev_group, cpu_group = object(), object()
        tp = NS(world_size=8, device_group=dev_group, cpu_group=cpu_group)
        parallel = NS(tp_group=tp, attn_tp_group=tp)
        head = NS(tp_size=8, num_embeddings_per_partition=1024, weight=NS(shape=(1024, 4096), dtype=torch.bfloat16))
        model = NS(lm_head=head, logits_processor=NS(use_fp32_lm_head=False))

        with tempfile.TemporaryDirectory() as tmp:
            art = Path(tmp) / "oneshot.bin"
            art.write_bytes(b"ok")
            kernel = NS(entry="oneshot_mhc", artifact=art, blocks=min(cores, 64), sync_all=False, fixed_vector_lanes=False, outputs=())
            row_align_mock = Mock(return_value=None)
            provider = NS(
                prepare_all_reduce=Mock(return_value=kernel),
                prepare_all_gather=Mock(return_value=kernel),
                p2p_channel=Mock(return_value=("oneshot", kernel.blocks)),
                prepare_mhc_row_align=row_align_mock,
            )
            fake_provider_mod = NS(
                NativeCollectives=NS(
                    supports_group=Mock(return_value=True),
                    p2p_channel=Mock(return_value=("oneshot", 64)),
                    create=Mock(return_value=provider),
                ),
                current_p2p_policy=Mock(return_value=(None, 0, False)),
                bind_control_group=lambda *_a, **_kw: nullcontext(),
            )
            fake_moe_utils = NS(post_experts_sum_is_one_all_reduce=lambda: True, post_experts_reduction_group=lambda: tp)
            fake_rt_ctx = NS(get_parallel=lambda: parallel)
            fake_ids = NS(
                numel=lambda: rows,
                device=NS(type="npu", index=0),
                new_empty=lambda shape, dtype=None: torch.empty(shape, dtype=dtype),
            )

            with patch.dict("sys.modules", {
                "sgl_npu_mega.operators.collectives.provider": fake_provider_mod,
                "sglang.srt.runtime_context": fake_rt_ctx,
                "sglang.srt.layers.moe.utils": fake_moe_utils,
            }), \
                 patch("sgl_npu_mega.operators._device._vector_core_count", return_value=cores), \
                 patch("torch.distributed.is_initialized", return_value=True), \
                 patch("torch.distributed.get_world_size", return_value=8), \
                 patch("torch.distributed.get_backend", return_value="gloo"), \
                 patch("torch.distributed.get_process_group_ranks", return_value=list(range(8))), \
                 patch("sgl_npu_mega.integration.routing.all_admit", side_effect=lambda ok: bool(ok)), \
                 patch.object(sess, "_tp_hashes_match", return_value=True):
                try:
                    yield model, fake_ids, provider, art
                finally:
                    sess.clear_verified_tp_control_group()

    def test_prepare_verify_collectives_decode_mode_skips_row_align(self):
        with self._verify_collectives() as (model, ids, provider, _):
            self.assertTrue(sess.prepare_verify_collectives(model, ids, include_gather=False, decode_mode=True))
            provider.prepare_mhc_row_align.assert_not_called()
            self.assertFalse(sess.prepare_verify_collectives(model, ids, include_gather=False, decode_mode=False))
            provider.prepare_mhc_row_align.assert_called_once()

    def test_collective_build_declines_but_device_failures_are_fatal(self):
        from sgl_npu_mega.operators.collectives import build

        with self._verify_collectives() as (model, ids, provider, art):
            def compile_sdk(*args, **kwargs):
                with (art.with_name("build.log").open("w") as log,
                      patch.object(subprocess, "run", side_effect=subprocess.CalledProcessError(2, ["ccec"]))):
                    log.write("missing header")
                    build._run_sdk_command(["ccec"], log=log, work=art.parent, cache=art.parent, env={})

            provider.prepare_all_reduce.side_effect = compile_sdk
            self.assertFalse(sess.prepare_verify_collectives(model, ids))
            for message in ("OOM", "aclrt launch failed", "device-side assert"):
                provider.prepare_all_reduce.side_effect = RuntimeError(message)
                with self.subTest(message=message), self.assertRaisesRegex(RuntimeError, "failed on a TP rank"):
                    sess.prepare_verify_collectives(model, ids)

    def test_verify_row_align_follows_prewarmed_channel(self):
        from sgl_npu_mega.integration.routing import TargetRoute
        from sgl_npu_mega.models.glm53_flash import glm53_flash_model as model_mod
        from sgl_npu_mega.operators import collectives
        from sgl_npu_mega.operators.ascendc import mhc_pre_sinkhorn

        for cores in (64, 54, 72):
            with self.subTest(cores=cores), self._verify_collectives(cores, 6) as (model, ids, provider, art):
                provider.prepare_mhc_row_align.return_value = (art, "row")
                batch = NS(batch_size=1, input_ids=ids)
                br = NS(decode_mode=False, stage_capture_batch=Mock(return_value=nullcontext(batch)))
                runner = NS(model_runner=NS(model=model))
                mega = Mock(tp_size=8, decode_mode=False, tp_group_name="tp")
                mega.supports_vocab_shard.return_value = False
                backend = NS(npu_binding=NS(steps=5, runtime=NS(mega_model=mega)))
                bindings = Mock(batch_size=1, decode_mode=False)
                with (patch.object(bridge, "flash_p2p_policy", nullcontext),
                      patch.object(sess, "ctrl_admit", return_value=bool),
                      patch.object(tgt, "VerifyGraphBindings", return_value=bindings),
                      patch.object(tgt, "_record_target_verify"),
                      patch.object(tgt, "_agree_target_capture", return_value=True),
                      patch.object(tgt, "run_static_tuning"),
                      patch.object(tgt, "_dist_rank", return_value=0),
                      patch.object(mhc_pre_sinkhorn, "mhc_pre_fused_available", return_value=True)):
                    self.assertTrue(tgt.prepare_target_capture(br, backend, 1, batch, mode="target_verify", route=None, runner=runner))
                    self.assertIs(sess.verified_row_align_ready(), cores == 64)
                    entry = tgt.capture_target_session(
                        br, backend, 1, batch, mode="target_verify", variant=TargetRoute.GENERIC,
                        runner=runner, borrow_kv=Mock(),
                    )
                self.assertIsNotNone(entry)
                self.assertIs(bindings.agreed_row_align, cores == 64)
                self.assertIs(bindings.agreed_pre4_rms, cores == 64)
                self.assertIs(bindings.agreed_pre4_dual, cores == 64)
                hidden = NS(device=ids.device, shape=(6, 4096), dtype=torch.bfloat16)
                mega._embed.return_value = hidden
                layer = Mock(layer_id=0, is_sparse_mlp=False)
                mega.layers = [layer]
                layer.mhc.attn_pre.return_value = (hidden, None, None)
                layer.mhc.attn_post_to_ffn_pre.return_value = (hidden, None, None, None, None)
                layer.attention.forward.return_value = layer.mlp.forward.return_value = hidden
                with (patch("bladert.graph.capture.layer_scope", nullcontext),
                      patch.object(bridge, "rms_dual_blocks", return_value=0),
                      patch.object(model_mod, "Glm53FlashMhc"), patch.object(model_mod, "_rms_norm"),
                      patch.object(collectives, "try_record_all_reduce_mhc_post") as record):
                    model_mod.Glm53FlashMegaModel.forward(mega, bindings, Mock())
                self.assertEqual([c.kwargs["row_align"] for c in record.call_args_list], [cores == 64] * 2)
                expected = "oneshot_row" if cores == 64 else "p2p_mhc_post"
                self.assertEqual([op[0] for op in bindings._recorded_comm_ops[-2:]], [expected] * 2)

    def test_bf16_mla_requires_dsa_kv_mask(self):
        from bladert.graph.capture import UnsupportedNativeCapture
        from sgl_npu_mega.models.glm53_flash import glm53_flash_model as fmod

        attn = object.__new__(fmod.Glm53FlashMLA)
        attn.layer_id = 0
        attn.ape = None
        attn.ape_rows = 0
        attn.mla_projections = NS(
            prepare=lambda hidden, **_kw: (hidden, hidden, torch.zeros(2, 1, 512, dtype=torch.bfloat16)),
        )
        attn._project_key_gate = lambda *_a: (torch.zeros(2, 128), torch.zeros(2, 128))
        attn._normalize_key = lambda k: k

        kv_cache = torch.zeros(8, 1, 512, dtype=torch.bfloat16)
        idx_view = NS(
            get_index_k_buffer=lambda _i: torch.zeros(8, 128, dtype=torch.bfloat16),
            get_compress_tail_buffers=lambda _i: (torch.zeros(1, 128), torch.zeros(1, 128)),
        )
        pool = NS(
            get_kv_buffer=lambda _i: (kv_cache, None),
            layer_router=NS(read=lambda _i: NS(view=idx_view, view_layer_id=0)),
        )
        bindings = NS(
            tokens=2,
            decode_mode=False,
            full=NS(token_to_kv_pool=pool),
            _output_slots=lambda: torch.zeros(2, dtype=torch.int64),
            dsa_kv_mask=None,
            short_indices=torch.zeros(2, 4, dtype=torch.int32),
            kpool=object(),
        )
        with patch.object(fmod, "apply_glm53_flash_kpool_write", return_value=torch.zeros(8, 128)):
            with self.assertRaisesRegex(UnsupportedNativeCapture, "dsa_kv_mask"):
                attn.forward(object(), torch.zeros(2, 16, dtype=torch.bfloat16), bindings, lambda x: x)

    def test_run_static_tuning_fallback_warmup_and_hash_mismatch_raise(self):
        from sgl_npu_mega.models.glm53_flash import glm53_flash_session as sess

        events = []
        runtime = NS(
            _static_scheduling=True,
            warmup_static=lambda: events.append("warmup_static"),
            run=lambda: events.append("run"),
        )
        with patch.object(sess, "_resolve_tp_ctrl", return_value=(None, 1, True)), \
             patch.object(sess, "session_warmup_count", return_value=2):
            self.assertFalse(
                sess.run_static_tuning((4,), runtime, enabled=False, admit=lambda ok: bool(ok))
            )
        self.assertEqual(events, ["warmup_static", "run", "run"])

        runtime_tp = NS(_static_scheduling=True, run_with_static_tuning=Mock(), run=Mock(), nodes=(1, 2))
        with patch.object(sess, "_resolve_tp_ctrl", return_value=(object(), 8, True)), \
             patch.object(sess, "session_warmup_count", return_value=1), \
             patch("torch.distributed.is_initialized", return_value=True), \
             patch("torch.distributed.get_world_size", return_value=8), \
             patch.object(sess, "_tp_hashes_match", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "mismatch across TP ranks"):
                sess.run_static_tuning((4,), runtime_tp, enabled=True, admit=lambda ok: bool(ok))
            # Even on the fallback path (enabled=False), TP rank mismatch must raise before runtime.run().
            with self.assertRaisesRegex(RuntimeError, "mismatch across TP ranks"):
                sess.run_static_tuning((4,), runtime_tp, enabled=False, admit=lambda ok: bool(ok))
        runtime_tp.run.assert_not_called()

    def test_stage_target_capture_re_raises_synchronize_error_without_freeing_states(self):
        from contextlib import contextmanager
        from sgl_npu_mega.models.glm53_flash import glm53_flash_session as sess
        from sgl_npu_mega.models.glm53_flash import glm53_flash_target_graph as tg

        freed = []
        states = NS(alloc=lambda n: torch.arange(n, dtype=torch.int64), free=lambda s: freed.append(s))
        mamba = NS(clear_slots=Mock())
        saved_target = torch.tensor([7, 8], dtype=torch.int32)
        new_value = torch.tensor([1, 2], dtype=torch.int32)

        @contextmanager
        def _fake_borrow_kv(*_a, **_kw):
            yield torch.zeros((1, 8), dtype=torch.int64)

        @contextmanager
        def _fake_borrow_rows(*_a, **_kw):
            yield [0]

        runner = NS(
            attn_backend=NS(
                full_attn_backend=NS(forward_metadata=object()),
                linear_attn_backend=NS(
                    forward_metadata=object(),
                    req_to_token_pool=NS(mamba_pool=mamba, mamba_allocator=states),
                ),
            ),
        )
        batch = NS(batch_size=1, input_ids=torch.zeros(2, dtype=torch.int64))
        with patch.object(sess, "borrow_capture_rows", _fake_borrow_rows), \
             patch.object(tg, "_target_capture_inputs", return_value=[(saved_target, new_value)]):
            with self.assertRaisesRegex(RuntimeError, "sync boom"):
                with tg.stage_target_capture(
                    runner, batch, decode_mode=False, borrow_kv=_fake_borrow_kv,
                    synchronize=Mock(side_effect=RuntimeError("sync boom")),
                    admit=lambda ok: bool(ok),
                ) as prepared:
                    self.assertIs(prepared, batch)
                    self.assertEqual(saved_target.tolist(), [1, 2])
        self.assertEqual(saved_target.tolist(), [7, 8])
        self.assertEqual(freed, [])

    def test_kpool_decode_binding_binds_capture_cache_rows_to_borrowed_pages(self):
        pages = torch.tensor([[8, 0], [12, 0]], dtype=torch.int32)
        reqs = torch.tensor([0, 1], dtype=torch.int32)
        pos = torch.tensor([0, 0], dtype=torch.int32)
        lens = torch.tensor([1, 1], dtype=torch.int32)
        slots = torch.tensor([512, 1024], dtype=torch.int32)
        kb = cache.KPoolDecodeBinding(
            pages, reqs, pos, lens, slots,
            batch=2, pool_size=4, request_slots=4, tail_size=8, cache_pages=8,
        )
        # During capture/warmup pos=0 leaves completed=False; bind_capture_cache_rows must redirect to borrowed pages (2*128=256, 3*128=384).
        kb.bind_capture_cache_rows()
        self.assertEqual(kb.vectorized_buffers.cache_rows.tolist(), [256, 384])

    def test_validate_kda_mla_and_rmsnorm_strict_contracts(self):
        from sgl_npu_mega.models.glm53_flash import glm53_flash_model as fmod

        bad_kda = NS(
            attn=NS(
                num_v_heads=16, head_v_dim=128, head_q_dim=128, head_k_dim=128,
                num_q_heads=16, num_k_heads=16, bias=None, lower_bound=-4.0,
                conv_weights=torch.zeros(3 * 16 * 128, 4),
            ),
            o_norm=NS(weight=torch.zeros(128), bias=None, activation="sigmoid", eps=1e-5),
        )
        with self.assertRaisesRegex(ValueError, "lower_bound"):
            fmod.Glm53FlashKDA.validate_geometry(bad_kda, 0)

        with self.assertRaisesRegex(ValueError, "RMSNorm"):
            bridge._validate_rmsnorm(NS(weight=torch.zeros(4096, dtype=torch.float32), variance_epsilon=1e-5), 4096, "norm")


if __name__ == "__main__":
    unittest.main()
