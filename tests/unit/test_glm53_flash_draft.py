"""Contract tests for GLM-5.3-Flash fused/stepwise NextN draft, metadata deferral, and packed Top1."""

from __future__ import annotations

import unittest
from contextlib import nullcontext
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
from sgl_npu_mega.models.glm53_flash import glm53_flash_mtp_runtime as drt
from sgl_npu_mega.models.glm53_flash import glm53_flash_session as sess
from sgl_npu_mega.models.glm53_flash.glm53_flash_session import StaticSession
from sgl_npu_mega.models.glm53_flash import glm53_flash_target_graph as tgt


class DraftTop1AndPolicyTests(unittest.TestCase):
    def test_packed_top1_matches_full_vocab_and_padded_vocab_declines(self):
        self.assertTrue(tgt.local_top1_eligible(8, 19360, 154880, 19360))
        self.assertFalse(tgt.local_top1_eligible(8, 19360, 154880, 19361))
        self.assertFalse(tgt.local_top1_eligible(1, 154880, 154880, 154880))

        torch.manual_seed(0)
        full = torch.randn(4, 32, dtype=torch.bfloat16)
        full[1, 3] = full[1, 19] = torch.tensor(1.5, dtype=torch.bfloat16)
        shards = full.chunk(2, dim=1)
        captured = []
        for rank in range(2):
            off = torch.full((4, 1), rank * 16, dtype=torch.int64)
            tgt.tp_local_top1(shards[rank], off, lambda x, c=captured: (c.append(x), x.repeat(2, 1))[1], 2)

        off0 = torch.zeros((4, 1), dtype=torch.int64)
        idx = tgt.tp_local_top1(shards[0], off0, lambda _: torch.cat(captured, dim=0), 2)
        expected = full.argmax(dim=1)
        self.assertTrue(torch.equal(idx, expected))

    def test_flash_p2p_policy_thresholds_and_dynamic_fallback(self):
        with patch("bladert.graph.compile.scheduling.SCHEDULING_MODE", "dynamic", create=True):
            self.assertEqual(bridge._flash_p2p_limits(None), (0, 0, False))
        with patch("bladert.graph.compile.scheduling.SCHEDULING_MODE", "static", create=True):
            self.assertEqual(bridge._flash_p2p_limits(None), (192 * 1024, 2 * 1024 * 1024, True))
            with patch("sgl_npu_mega.operators._device._vector_core_count", return_value=64):
                self.assertEqual(bridge._flash_p2p_limits(NS(type="npu", index=0)), (64 * 1024, 2 * 1024 * 1024, True))


class DraftMetadataDeferralTests(unittest.TestCase):
    def _setup(self, *, support=True, in_capture=False, canary=None):
        attn = NS(init_forward_metadata_out_graph=Mock())
        orig = attn.init_forward_metadata_out_graph
        br = NS(
            supports_fused_metadata_deferral=Mock(return_value=support),
            prepare_fused=Mock(return_value=None),
        )
        binding = NS(role="nextn", draft_mode="fused", vote_mode="replicated", bridge=br, steps=5, hit=Mock())
        backend = NS(npu_binding=binding)
        worker = NS(draft_runner=NS(canary_manager=canary))
        runner = NS(backend=backend, draft_attn_backend=attn, eagle_worker=worker)
        backend._decode_runner = runner
        admission = drt.FlashDraftAdmission(worker, binding)
        admission.bind(runner, lambda: in_capture)
        return runner, backend, attn, orig, binding, br, admission

    def _batch(self, backend, shape_key, unit, *, rows=2):
        seed = NS(topk_index=torch.zeros(rows, 1, dtype=torch.int64))
        b = NS(
            batch_size=rows,
            num_padding=0,
            spec_info=seed,
            forward_mode=NS(is_idle=lambda: False),
            positions=torch.zeros(rows, dtype=torch.int64),
            seq_lens=torch.ones(rows, dtype=torch.int32),
            req_pool_indices=torch.arange(rows, dtype=torch.int32),
            out_cache_loc=torch.arange(rows * 5, dtype=torch.int64),
            _npu_mk_draft_graph=(backend, shape_key, unit),
        )
        return b, seed

    def test_defer_discard_on_mk_hit_and_materialize_on_fallback(self):
        runner, backend, attn, orig, binding, br, admission = self._setup()
        key, unit = NS(size=4), Mock()
        batch, seed = self._batch(backend, key, unit, rows=2)
        admission.remember_candidate(runner, batch)
        admission.deliver_candidate(runner, NS(reqs=[1, 2]), seed, True, lambda *_: (key, unit))
        ticket = getattr(batch, "_npu_mk_draft_metadata", None)
        self.assertIsInstance(ticket, drt.DraftMetadataTicket)

        view = NS(**vars(batch))
        view.batch_size, view.num_padding = 4, 2
        attn.init_forward_metadata_out_graph(view)
        orig.assert_not_called()
        self.assertTrue(ticket.deferred)

        # MK hit discards deferred native metadata and returns the 2-tuple (unit, variant).
        br.prepare_fused.return_value = unit
        decision = drt.prepare_draft_replay(br, backend, key, batch, runner=runner)
        self.assertIsNotNone(decision)
        self.assertEqual(len(decision), 2)
        self.assertIs(decision[0], unit)
        orig.assert_not_called()
        self.assertFalse(ticket.deferred)

        # Fallback materializes deferred metadata once.
        batch2, seed2 = self._batch(backend, key, unit, rows=2)
        admission.remember_candidate(runner, batch2)
        admission.deliver_candidate(runner, NS(reqs=[1, 2]), seed2, True, lambda *_: (key, unit))
        view2 = NS(**vars(batch2))
        view2.batch_size, view2.num_padding = 4, 2
        attn.init_forward_metadata_out_graph(view2)
        br.prepare_fused.return_value = None
        self.assertIsNone(drt.prepare_draft_replay(br, backend, key, batch2, runner=runner))
        orig.assert_called_once_with(view2)

        # Release restores original method cleanly.
        drt.release_draft_metadata_adapter(backend)
        self.assertIs(attn.init_forward_metadata_out_graph, orig)

    def test_old_backend_cleanup_preserves_shared_attention_wrapper(self):
        require_modules("sglang.srt.hardware_backend.npu.graph_runner.npu_cudagraph_backend")
        from sgl_npu_mega.integration.graph_backend import MegaGraphBackend, NPUCudaGraphBackend

        original = Mock()
        attn = NS(init_forward_metadata_out_graph=original)
        binding = NS(draft_mode="fused", bridge=bridge.Glm53FlashNextNBridge(model=None, projection=None))
        admission = drt.FlashDraftAdmission(NS(), binding)
        old = object.__new__(MegaGraphBackend)
        old.npu_binding = binding
        old._sessions, old._short_sessions, old._step_sessions, old._output_copies = {}, {}, {}, {}
        old._decode_runner = NS(backend=old, draft_attn_backend=attn)
        admission.bind(old._decode_runner, lambda: False)
        wrapper = attn.init_forward_metadata_out_graph
        new = NS(npu_binding=binding)
        runner = new._decode_runner = NS(backend=new, draft_attn_backend=attn)
        admission.bind(runner, lambda: False)
        self.assertNotIn(id(old), drt._DRAFT_METADATA_ADAPTERS)
        self.assertNotIn("_npu_mk_metadata_backend", vars(old._decode_runner))
        adapter = drt._DRAFT_METADATA_ADAPTERS[id(new)]
        with patch.object(NPUCudaGraphBackend, "cleanup"):
            old.cleanup()
            old._decode_runner = None
            drt._DRAFT_METADATA_ADAPTERS[id(old)] = adapter  # Simulate a stale cleanup reference.
            old.cleanup()
        self.assertTrue(adapter._owns(runner, new))
        admission.bind(runner, lambda: False)
        self.assertIs(attn.init_forward_metadata_out_graph, wrapper)
        drt.release_draft_metadata_adapter(new)
        self.assertIs(attn.init_forward_metadata_out_graph, original)

    def test_capture_and_canary_disable_deferral(self):
        for kwargs in (dict(in_capture=True), dict(canary=object())):
            with self.subTest(**kwargs):
                runner, backend, attn, orig, _b, _br, admission = self._setup(**kwargs)
                key, unit = NS(size=2), Mock()
                batch, seed = self._batch(backend, key, unit, rows=2)
                admission.remember_candidate(runner, batch)
                admission.deliver_candidate(runner, NS(reqs=[1, 2]), seed, True, lambda *_: (key, unit))
                view = NS(**vars(batch))
                attn.init_forward_metadata_out_graph(view)
                orig.assert_called_once_with(view)


class StepwiseAndPaddedDraftTests(unittest.TestCase):
    def test_draft_publication_requires_successful_staging_when_warming(self):
        for case in ("no_kv", "no_rows", "no_plan", "peer_declined", "warmup", "disabled"):
            with self.subTest(case=case):
                batch = self._make_step_batch(1)
                worker = Mock(speculative_num_steps=5)
                pool = Mock(req_to_token=torch.full((1, 6), -1, dtype=torch.int32))
                pool.alloc_rows.return_value = None if case == "no_rows" else [0]
                worker.draft_attn_backend.attn_backends = [NS(req_to_token_pool=pool)]
                runner = Mock(eagle_worker=worker)
                slots = None if case == "no_kv" else torch.arange(6).view(1, 6)
                borrow = Mock(return_value=nullcontext(slots))
                runtime = NS(run=Mock(), warmup_static=None if case == "disabled" else Mock())
                if case == "no_kv":
                    runtime.run_with_static_tuning = Mock()
                unit = Mock(steps=5, session=NS(runtime=runtime))
                unit.fast_stage_plan.return_value = None if case == "no_plan" else object()
                hook = Mock()

                peer_votes = iter([False] if case == "peer_declined" else [])

                def vote(ok):
                    return ok and (not unit._stage_fast_eager.called or next(peer_votes, True))

                with (patch.dict(vars(drt), all_admit=bool),
                      patch.object(drt, "_prepare_glm53_flash_draft_collectives", return_value=True),
                      patch.object(drt, "_record_draft", return_value=unit),
                      patch.object(sess, "verified_tp_control_group", return_value=(None, 1)),
                      patch.object(sess, "ctrl_admit", return_value=vote),
                      patch.object(sess, "session_warmup_count", return_value=int(case != "disabled")),
                      patch.object(cache, "validate_kv", return_value=torch.zeros(6, 1, 1))):
                    result = drt.capture_draft_session(
                        None, NS(npu_binding=NS()), 1, batch, mode="draft_decode", variant=None,
                        runner=runner, borrow_kv=borrow, synchronize=Mock(), post_warmup_hook=hook,
                    )
                if case in ("warmup", "disabled"):
                    self.assertIs(result, unit)
                    unit.close.assert_not_called()
                    hook.assert_called_once_with()
                    if case == "warmup":
                        runtime.warmup_static.assert_called_once_with()
                        runtime.run.assert_called_once_with()
                    else:
                        borrow.assert_not_called()
                        runtime.run.assert_not_called()
                else:
                    self.assertIsNone(result)
                    unit.close.assert_called_once_with()
                    hook.assert_not_called()
                    runtime.warmup_static.assert_not_called()
                    runtime.run.assert_not_called()
                    if case == "no_kv":
                        runtime.run_with_static_tuning.assert_not_called()

    def test_step_kv_failure_votes_before_replay(self):
        binding = NS(pd_decode=False, vote_mode="auto")
        worker = NS(draft_runtime=NS(npu_binding=binding), draft_runner=Mock())
        unit = drt.Glm53FlashDraftStepSession(Mock(inputs=[torch.zeros(1)]), 5, NS(worker=worker))
        error = AddressChangedError("KV address changed")
        unit.cache_guard = Mock()
        unit.cache_guard.verify.side_effect = error
        for pd_decode, mode in ((False, "auto"), (True, "always")):
            binding.pd_decode = pd_decode
            admit = Mock(side_effect=error)
            with patch.dict(vars(drt), admit_replay=admit), self.assertRaises(AddressChangedError):
                unit.replay_step(Mock())
            admit.assert_called_once_with(mode, False, error, fatal=True)
        unit.session.replay_staged.assert_not_called()

    def test_draft_tuning_votes_on_kv_allocation_and_release_errors(self):
        require_modules("sglang.srt.hardware_backend.npu.graph_runner.npu_cudagraph_backend")
        from sgl_npu_mega.integration.graph_backend import MegaGraphBackend

        backend = object.__new__(MegaGraphBackend)
        backend._decode_runner, backend._device_module = Mock(), Mock()
        allocator = backend._decode_runner.model_runner.token_to_kv_pool_allocator
        allocator.page_size, allocator.alloc.side_effect = 512, RuntimeError("allocation failed")
        worker = Mock(speculative_num_steps=5)
        worker.draft_attn_backend.attn_backends = [Mock()]
        vote = Mock(side_effect=bool)
        with (patch.dict(vars(drt), all_admit=vote),
              patch.object(backend, "_borrow_capture_kv", wraps=backend._borrow_capture_kv) as borrow,
              self.assertRaisesRegex(RuntimeError, "allocation failed"),
              drt._stage_draft_tuning(
                  backend._decode_runner, worker, NS(batch_size=2), Mock(),
                  borrow_kv=borrow, synchronize=backend._device_module.synchronize,
              )):
            self.fail("unexpected tuning launch")
        borrow.assert_called_once_with(2, 6, admit=vote)
        vote.assert_called_with(False)

        allocator.alloc.side_effect = None
        allocator.alloc.return_value = torch.arange(1024)
        allocator.free.side_effect = RuntimeError("release failed")
        worker.draft_attn_backend.attn_backends[0].req_to_token_pool.alloc_rows.return_value = None
        with (patch.dict(vars(drt), all_admit=vote),
              self.assertRaisesRegex(RuntimeError, "release failed"),
              drt._stage_draft_tuning(
                  backend._decode_runner, worker, NS(batch_size=2), Mock(),
                  borrow_kv=backend._borrow_capture_kv, synchronize=backend._device_module.synchronize,
              ) as staged):
            self.assertFalse(staged)
            vote.reset_mock()
        vote.assert_called_once_with(False)

    def _make_step_batch(self, bs: int, steps: int = 5, *, padding: int = 0):
        carry_w = bridge.ModelArgsGLM5_3Flash.index_topk + bridge.ModelArgsGLM5_3Flash.index_kpool - 1
        return NS(
            batch_size=bs,
            num_padding=padding,
            attn_cp_metadata=None,
            out_cache_loc_is_physical=True,
            forward_mode=NS(is_decode=lambda: True, is_idle=lambda: False),
            positions=torch.arange(bs, dtype=torch.int64),
            out_cache_loc=torch.arange(bs * steps, dtype=torch.int64),
            req_pool_indices=torch.arange(bs, dtype=torch.int32),
            seq_lens=torch.full((bs,), 16, dtype=torch.int32),
            seq_lens_cpu=[16] * bs,
            spec_info=NS(
                topk_index=torch.zeros(bs, 1, dtype=torch.int64),
                hidden_states=torch.zeros(bs, bridge.ModelArgsGLM5_3Flash.hidden_size, dtype=torch.bfloat16),
                dsa_topk_indices=torch.full((bs, carry_w), -1, dtype=torch.int32),
                accept_length=None,
            ),
        )

    def test_stepwise_layout_admission_and_padding_bucket(self):
        require_modules("sglang.srt.speculative.eagle_megakernel")
        from sgl_npu_mega.integration.draft import _resolve_draft_bucket

        model = NS(model=NS(decoder=NS(self_attn=NS(should_run_indexer=lambda _: False))))
        br = bridge.Glm53FlashNextNBridge(model=model, projection=Mock())
        b = self._make_step_batch(3, steps=5)
        self.assertTrue(br.supports_batch_layout(b, "draft_decode_step", steps=5))
        self.assertFalse(br.supports_batch_layout(b, "draft_decode_step", steps=1))
        b_bad = self._make_step_batch(3, steps=5)
        b_bad.out_cache_loc_is_physical = False
        self.assertFalse(br.supports_batch_layout(b_bad, "draft_decode_step", steps=5))

        runner = NS(capture_bs=(1, 4, 8, 16), disable_padding=False, enable_padding=True)
        self.assertEqual(_resolve_draft_bucket(runner, 3, br), 4)
        self.assertEqual(_resolve_draft_bucket(runner, 7, br), 8)
        self.assertIsNone(_resolve_draft_bucket(runner, 17, br))

    def test_replay_step_clamps_i64_slots_and_slices_live_rows(self):
        batch = self._make_step_batch(3)
        batch.input_ids = torch.tensor([7, 8, 9])
        hidden = batch.spec_info.hidden_states.fill_(2)
        carry = batch.spec_info.dsa_topk_indices.fill_(3)
        table = torch.arange(3 * 1024, dtype=torch.int32).reshape(3, 1024)
        backend = NS(page_size=512, req_to_token_pool=NS(req_to_token=table))
        worker = NS(draft_attn_backend=NS(attn_backends=[backend]))
        attention = drt.Glm53FlashDraftCarriedAttentionInputs(worker, None)
        tokens = batch.input_ids.new_full((4,), 99)
        staged = hidden.new_full((4, hidden.size(1)), 99)
        slots, pages, query, kv, indices = [carry.new_full(shape, 99) for shape in (
            (4,), (4, 2), (4,), (4,), (4, carry.size(1)),
        )]
        output = torch.arange(4, dtype=hidden.dtype)[:, None].expand_as(staged)
        session = StaticSession((tokens, staged, slots, pages, query, kv, indices), (output,), None)
        unit = drt.Glm53FlashDraftStepSession(session, 5, attention)
        batch.out_cache_loc = torch.tensor([-1, 0, 42], dtype=torch.int64)
        unit.stage_step(batch, raw_bs=3, step_offset=2)
        self.assertEqual(slots.tolist(), [0, 0, 42, 0])
        self.assertEqual(kv.tolist(), [18, 18, 18, 1])
        self.assertEqual(tokens.tolist(), [7, 8, 9, 0])
        self.assertEqual(pages.tolist(), [[0, 1], [2, 3], [4, 5], [0, 0]])
        self.assertTrue(torch.equal(staged[:3], hidden) and not staged[3].any())
        self.assertTrue(torch.equal(indices[:3], carry) and (indices[3] == -1).all())

        batch.out_cache_loc = torch.tensor([2**31, 2**31 - 1, 1], dtype=torch.int64)
        with (patch.object(session, "replay_staged", return_value=session.outputs),
              patch.dict(vars(drt), admit_replay=Mock(return_value=True))):
            result = unit.replay_step(batch, shape_key=NS(size=4))
            drt.admit_replay.assert_called_once_with("always", True, None, fatal=True)
        self.assertEqual(slots.tolist(), [0, 2**31 - 1, 1, 0])
        self.assertTrue(torch.equal(result, output[:3]))
        with (patch.dict(vars(drt), admit_replay=Mock(side_effect=lambda _vm, _ok, err, fatal=True: (_ for _ in ()).throw(err))),
              self.assertRaisesRegex(RuntimeError, "bucket mismatch")):
            unit.replay_step(batch, shape_key=NS(size=8))

    def test_replay_draft_validates_linear_chain_shape(self):
        bad = Mock(replay_staged=Mock(return_value=torch.zeros(2, 4, dtype=torch.int64)))
        with self.assertRaisesRegex(RuntimeError, "non-linear"):
            drt.replay_draft(bad, NS(batch_size=2), steps=5)
        good = Mock(replay_staged=Mock(return_value=torch.zeros(2, 5, dtype=torch.int64)))
        self.assertEqual(tuple(drt.replay_draft(good, NS(batch_size=2), steps=5).shape), (2, 5))

    def test_stepwise_dispatch_routes_through_draft_runtime(self):
        try:
            from sgl_npu_mega.integration.draft import NpuEagleDraftRuntime
        except Exception as exc:
            self.skipTest(f"requires sglang: {exc}")

        model = NS(
            model=NS(decoder=NS(self_attn=NS(should_run_indexer=lambda _: False))),
            logits_processor=lambda ids, h, head, fb, _: h,
            lm_head=object(),
        )
        br = bridge.Glm53FlashNextNBridge(model=model, projection=Mock())
        binding = NS(
            role="nextn", draft_mode="stepwise", steps=5, pd_decode=False,
            vote_mode="replicated", bridge=br, constraints=NS(max_window=4096),
        )
        step_unit = object()
        backend = NS(
            npu_binding=binding,
            get_draft_step_graph=Mock(return_value=step_unit),
            execute_draft_step=Mock(return_value=torch.ones(3, 4096, dtype=torch.bfloat16)),
        )
        worker = NS(
            draft_runner=NS(model=model, canary_manager=None, forward=Mock(return_value="native")),
            draft_forward=lambda fb: worker.draft_runner.forward(fb),
        )
        runner = NS(
            backend=backend,
            capture_bs=(1, 4, 8),
            disable_padding=False,
            enable_padding=True,
            draft_attn_backend=NS(init_forward_metadata=Mock()),
            can_run_graph=Mock(return_value=True),
            _make_graph_key=lambda bs, **_: NS(size=bs),
            _sampling_variant=lambda _: None,
            _resolve_attention_variant=lambda _, __: None,
        )
        rt = NpuEagleDraftRuntime(worker, binding)
        rt.bind_draft_graphs(runner)
        fb = self._make_step_batch(3, steps=5)
        fb.input_ids = torch.zeros(3, dtype=torch.int64)
        with patch("sgl_npu_mega.integration.draft._host_capture_active", return_value=False):
            self.assertFalse(runner.can_run_graph(fb))
        out = worker.draft_forward(fb)
        backend.execute_draft_step.assert_called_once_with(step_unit, fb, shape_key=NS(size=4))
        self.assertEqual(tuple(out.logits_output.next_token_logits.shape), (3, 4096))

    def test_step_output_evicted_with_shape(self):
        require_modules("sglang.srt.hardware_backend.npu.graph_runner.npu_cudagraph_backend")
        from sgl_npu_mega.integration.graph_backend import MegaGraphBackend

        backend = object.__new__(MegaGraphBackend)
        backend._sessions, backend._short_sessions, backend._output_copies = {}, {}, {}
        backend._device_module = Mock()
        br = bridge.Glm53FlashNextNBridge(model=Mock(), projection=Mock())
        backend.npu_binding = NS(bridge=br, steps=5, pd_decode=False, vote_mode="replicated", hit=Mock())
        worker = NS(draft_runtime=NS(npu_binding=backend.npu_binding))
        session = Mock(inputs=[torch.zeros(4)])
        session.replay_staged.return_value = (torch.ones(4, 16),)
        unit = drt.Glm53FlashDraftStepSession(session, 5, NS(worker=worker))
        unit.stage_step = Mock()
        key = 4
        backend._step_sessions = {key: unit}
        backend.execute_draft_step(unit, NS(input_ids=torch.zeros(3)), shape_key=key)
        self.assertIn(("draft_step_hidden", key, 4), backend._output_copies)
        backend._output_copies[(key, "logits")] = ([torch.zeros(1)], 0)
        backend._evict_shape(key)
        self.assertFalse(backend._output_copies)

    def test_fast_stage_replay_rejects_padded_live_rows(self):
        session = Mock(inputs=[torch.zeros(4)], outputs=None)
        unit = drt.Glm53FlashDraftSuffixSession(session, 5, NS(worker=Mock()))
        unit._fast_stage_cache = (None, 0, torch.device("cpu"), 4, 512, (1, 2, 3, 4), None, None, None, (), None, (), None, None, None, None, None)
        self.assertFalse(unit.try_fast_stage_replay(Mock(), Mock(), live_rows=3))

    def test_run_draft_suffix_casts_selected_tokens(self):
        from sgl_npu_mega.models.glm53_flash.glm53_flash_mtp import run_draft_suffix

        seed = torch.tensor([7, 9], dtype=torch.int64)
        hidden = torch.ones((2, 4), dtype=torch.bfloat16)
        retained = []
        rows = run_draft_suffix(
            embed=lambda tok: tok.to(torch.bfloat16).unsqueeze(-1).expand(-1, 4),
            projection=lambda emb, h: emb + h,
            decoder_step=lambda x, slots, pages, q_len, kv_len, carry: x + 1,
            select_token=lambda h: torch.tensor([11, 13], dtype=torch.int32),
            tokens=seed,
            hidden=hidden,
            write_slots=(torch.tensor([0, 1]), torch.tensor([2, 3])),
            step_inputs=((None, None, None), (None, None, None)),
            carry=None,
            retain=retained.append,
        )
        self.assertEqual(len(rows), 3)
        self.assertEqual(len(retained), 2)
        self.assertTrue(all(r.dtype == torch.int64 for r in rows))
        self.assertEqual(rows[-1].tolist(), [11, 13])

    def test_prepare_draft_fused_skips_redundant_zero_when_triton_staged(self):
        for triton_zeroed in (True, False):
            s0 = torch.tensor([10, 20, 30, 40], dtype=torch.int32)
            s1 = torch.tensor([11, 21, 31, 41], dtype=torch.int32)
            suffix = NS(
                steps=3,
                session=NS(inputs=[None, None, s0, s1]),
                attention_inputs=NS(native_attention=None),
            )
            worker = NS(
                topk=1,
                speculative_num_steps=3,
                speculative_num_draft_tokens=4,
                hot_token_id=None,
                index_share_for_mtp_iteration=True,
                seed_dsa_topk_from_draft_extend=True,
            )
            runner = NS(raw_bs=2, eagle_worker=worker)
            batch = NS(
                batch_size=4,
                num_padding=2,
                out_cache_loc_is_physical=True,
                attn_cp_metadata=None,
                spec_info=NS(dsa_topk_indices=torch.zeros(4, 1, dtype=torch.int32)),
            )
            binding = NS(vote_mode="replicated", hit=Mock())
            with (
                patch.object(drt, "_prepare_draft_local", return_value=(suffix, None, triton_zeroed)),
                patch.object(drt, "_lazy_integration_symbol", return_value=lambda _vm, ok, err, fatal=True: bool(ok) and err is None),
            ):
                out = drt.prepare_draft_fused(binding, runner, NS(size=4), batch, suffix)
            self.assertIs(out, suffix)
            if triton_zeroed:
                self.assertEqual(s0.tolist(), [10, 20, 30, 40])
                self.assertEqual(s1.tolist(), [11, 21, 31, 41])
            else:
                self.assertEqual(s0.tolist(), [10, 20, 0, 0])
                self.assertEqual(s1.tolist(), [11, 21, 0, 0])

    def test_prepare_draft_capture_single_exception_phase_and_deferred_generic_fallback(self):
        # prepare_draft_capture uses capture_phase once (for exceptions) and returns local eligibility for backend's all_admit.
        votes = []
        br = NS(projection=object())
        runner = NS(eagle_worker=object())
        with (
            patch.object(drt, "_lazy_integration_symbol", return_value=lambda ok: votes.append(bool(ok)) or True),
            patch.object(drt, "can_precapture_draft", return_value=False),
        ):
            self.assertFalse(drt.prepare_draft_capture(br, object(), NS(size=4), object(), mode="draft_decode", route=1, runner=runner))
        self.assertEqual(votes, [True])

        # When deferral is active and fast staging misses, prepare_draft_fused materializes metadata and retries generic MK staging.
        s0 = torch.tensor([10, 20, 30, 40], dtype=torch.int32)
        s1 = torch.tensor([11, 21, 31, 41], dtype=torch.int32)
        suffix = NS(steps=3, session=NS(inputs=[None, None, s0, s1]), attention_inputs=NS(native_attention=None))
        worker = NS(
            topk=1, speculative_num_steps=3, speculative_num_draft_tokens=4, hot_token_id=None,
            index_share_for_mtp_iteration=True, seed_dsa_topk_from_draft_extend=True,
        )
        runner = NS(raw_bs=2, eagle_worker=worker)
        batch = NS(
            batch_size=4, num_padding=2, out_cache_loc_is_physical=True, attn_cp_metadata=None,
            spec_info=NS(dsa_topk_indices=torch.zeros(4, 1, dtype=torch.int32)),
        )
        binding = NS(vote_mode="replicated", hit=Mock())
        events = []

        def _mat():
            events.append("materialize")

        def _gen(_worker, _batch, suf):
            events.append("generic")
            return suf

        with (
            patch.object(drt, "_prepare_draft_local", return_value=(None, batch, False)),
            patch.object(drt, "_prepare_draft_generic", side_effect=_gen),
            patch.object(drt, "_lazy_integration_symbol", return_value=lambda _vm, ok, err, fatal=True: bool(ok) and err is None),
        ):
            out = drt.prepare_draft_fused(binding, runner, NS(size=4), batch, suffix, materialize=_mat)
        self.assertIs(out, suffix)
        self.assertEqual(events, ["materialize", "generic"])
        self.assertEqual(s0.tolist(), [10, 20, 0, 0])
        self.assertEqual(s1.tolist(), [11, 21, 0, 0])

    def test_admission_reused_spec_info_no_unilateral_vote_and_host_buffer_readonly(self):
        # 1) remember_candidate keeps latest batch even when spec_info is reused, and deliver_candidate never
        # enters a unilateral admit_replay when forward_batch is None.
        binding = NS(draft_mode="fused", pd_decode=False, vote_mode="always")
        admission = drt.FlashDraftAdmission(NS(), binding)
        runner = NS(backend=NS(npu_binding=binding))
        shared_seed = NS()
        b1, b2 = NS(spec_info=shared_seed), NS(spec_info=shared_seed)
        admission.remember_candidate(runner, b1)
        admission.remember_candidate(runner, b2)
        self.assertIs(admission._prepared_batch, b2)

        admit_mock = Mock()
        with patch.object(drt, "_lazy_integration_symbol", return_value=admit_mock):
            admission.deliver_candidate(
                runner, NS(), NS(), True, lambda *_a: (_ for _ in ()).throw(RuntimeError("boom")),
            )
        admit_mock.assert_not_called()

        # 2) _host_staged_tensor must not mutate host runner.buffers.out_cache_loc before TP admission.
        host_buf = torch.full((8,), -1, dtype=torch.int32)
        src_i64 = torch.tensor([1, -1, 3, 4, 5, 6, 7, 8], dtype=torch.int64)
        out = drt._host_staged_tensor(src_i64, host_buf, 8, cache_loc=True)
        self.assertIs(out, src_i64)
        self.assertEqual(host_buf.tolist(), [-1] * 8)

        # 3) Dynamic raw_bs (>8 distinct signatures) must not permanently disable _stage_fast graph caching,
        #    and capture count must remain bounded to prevent LRU capture thrashing.
        unit = drt.Glm53FlashDraftSuffixSession(Mock(inputs=[torch.zeros(1)], outputs=None), 3, NS())
        unit._stage_fast_eager = Mock(return_value=False)
        for idx in range(12):
            with patch.object(unit, "_stage_signature", return_value=(1, 16, 16, idx + 1, 512, (1, 2), ())):
                unit._stage_fast(None)
        self.assertFalse(unit._stage_graph_disabled)

        cap_graphs = []
        with patch.object(drt, "capture_npu_graph", side_effect=lambda fn, tag="": (fn(), cap_graphs.append(Mock()) or cap_graphs[-1])[1]):
            for round_idx in range(25):
                sig = (1, 16, 16, 100 + round_idx, 512, (1, 2), ())
                with patch.object(unit, "_stage_signature", return_value=sig):
                    unit._stage_fast(None)
                    unit._stage_fast(None)
            self.assertEqual(len(cap_graphs), 16)
            self.assertEqual(len(unit._stage_graphs), 8)
            # Even after dynamic padded capture budget is exhausted, full-bucket (rows == bucket_rows == check_rows) retains its own capture budget.
            full_sig = (1, 16, 16, 16, 512, (1, 2), ())
            with patch.object(unit, "_stage_signature", return_value=full_sig):
                unit._stage_fast(None)
                unit._stage_fast(None)
        self.assertEqual(len(cap_graphs), 17)
        self.assertIn(full_sig, unit._stage_graphs)

        # close() must clear local staging state even if super().close() raises.
        unit._fast_offset_scalars[(1,)] = (torch.tensor([1]),)
        unit._i64_slot_owner = torch.zeros(4, dtype=torch.int64)
        unit.session.close = Mock(side_effect=RuntimeError("close boom"))
        with self.assertRaisesRegex(RuntimeError, "close boom"):
            unit.close()
        self.assertFalse(unit._stage_graphs)
        self.assertFalse(unit._fast_offset_scalars)
        self.assertIsNone(unit._i64_slot_owner)
        self.assertEqual(unit._stage_capture_count, 0)
        self.assertEqual(unit._full_bucket_capture_count, 0)

    def test_dynamic_i64_out_cache_loc_uses_private_pinned_slot_and_o1_fast_replay(self):
        rows, steps = 2, 3
        tok_buf = torch.tensor([[1], [2]], dtype=torch.int64)
        hid_buf = torch.zeros((rows, 4), dtype=torch.bfloat16)
        carry_buf = torch.zeros((rows, 4), dtype=torch.int32)
        seq_buf = torch.tensor([10, 12], dtype=torch.int32)
        req_buf = torch.tensor([0, 1], dtype=torch.int64)
        pos_buf = torch.tensor([9, 11], dtype=torch.int64)
        host_i32_slots = torch.full((rows * steps,), -1, dtype=torch.int32)
        req_to_token = torch.arange(16, dtype=torch.int32).view(2, 8)
        q_len = torch.ones((rows,), dtype=torch.int32)

        backends = [
            NS(
                req_to_token_pool=NS(req_to_token=req_to_token),
                page_size=1,
                speculative_step_id=s,
                dsa_dcp_target=False,
                dense_mla_dcp_target=False,
                use_quant_flash_attn=False,
                is_hybrid_swa=False,
            )
            for s in range(steps - 1)
        ]
        worker = NS(
            topk=1,
            speculative_num_steps=steps,
            speculative_num_draft_tokens=steps + 1,
            hot_token_id=None,
            index_share_for_mtp_iteration=True,
            seed_dsa_topk_from_draft_extend=True,
            draft_attn_backend=NS(attn_backends=backends),
            draft_runner=NS(token_to_kv_pool=object()),
            _topk1_parents_prealloc=torch.zeros((rows, 1)),
            _topk1_score_indices_prealloc=torch.zeros((rows, 1)),
        )
        attn_in = NS(
            worker=worker,
            native_attention=NS(should_run_indexer=lambda _c: False),
            _static_query_lengths={(rows, torch.device("cpu")): q_len},
            accepts=lambda _b, capture=False: True,
            _fast_linear_decode_context=lambda _b, _bs, _r, _d: (req_to_token, 1, req_buf, seq_buf, (1, 2)),
        )
        session = NS(
            inputs=[
                torch.empty((rows,), dtype=torch.int64),
                torch.empty((rows, 4), dtype=torch.bfloat16),
                torch.empty((rows,), dtype=torch.int32),
                torch.empty((rows,), dtype=torch.int32),
                torch.empty((rows, 8), dtype=torch.int32),
                q_len,
                torch.empty((rows,), dtype=torch.int32),
                torch.empty((rows, 8), dtype=torch.int32),
                q_len,
                torch.empty((rows,), dtype=torch.int32),
                torch.empty((rows, 4), dtype=torch.int32),
            ],
            outputs=None,
            bound_inputs=frozenset(),
            input_aliases=(),
            verify_bound=lambda _i, _t: None,
        )
        unit = drt.Glm53FlashDraftSuffixSession(session, steps, attn_in)
        unit.cache_guard = NS(verify=lambda _p: None)
        unit._stage_fast_eager = Mock(return_value=True)
        buffers = NS(
            topk_index=tok_buf,
            hidden_states=hid_buf,
            dsa_seed_topk=carry_buf,
            seq_lens=seq_buf,
            req_pool_indices=req_buf,
            positions=pos_buf,
            out_cache_loc=host_i32_slots,
        )
        runner = NS(eagle_worker=worker, buffers=buffers, raw_bs=rows)
        binding = NS(steps=steps)
        fake_graph = Mock()
        fake_npu = NS(
            current_stream=lambda _dev: NS(npu_stream=777),
            is_current_stream_capturing=lambda: False,
        )

        def _make_batch(slot_values):
            return NS(
                batch_size=rows,
                num_padding=0,
                out_cache_loc_is_physical=True,
                attn_cp_metadata=None,
                forward_mode=NS(is_decode=lambda: True),
                positions=pos_buf,
                seq_lens=seq_buf,
                req_pool_indices=req_buf,
                req_pool_indices_cpu=[0, 1],
                out_cache_loc=torch.tensor(slot_values, dtype=torch.int64),
                spec_info=NS(topk_index=tok_buf, hidden_states=hid_buf, dsa_topk_indices=carry_buf),
            )

        capture_mock = Mock(side_effect=lambda fn, tag="": (fn(), fake_graph)[1])
        with (
            patch.object(drt, "npu_graph_ready", return_value=True),
            patch.object(drt, "capture_npu_graph", capture_mock),
            patch.object(drt.torch, "npu", fake_npu, create=True),
        ):
            # Step 1: warmup on MK-private static INT64 slot
            b1 = _make_batch([11, 12, 13, 14, 15, 16])
            self.assertEqual(drt._prepare_draft_local(binding, runner, b1, unit, indexer_checked=True)[0], unit)
            self.assertIsNone(unit._fast_stage_cache)
            # Step 2: distinct dynamic INT64 tensor -> same pinned signature -> single NPUGraph capture + O(1) cache built
            b2 = _make_batch([21, 22, 23, 24, 25, 26])
            self.assertEqual(drt._prepare_draft_local(binding, runner, b2, unit, indexer_checked=True)[0], unit)
            self.assertEqual(capture_mock.call_count, 1)
            self.assertIsNotNone(unit._fast_stage_cache)
            self.assertIs(unit._fast_stage_cache[-1], unit._i64_slot_owner)
            # Steps 3-5: brand-new dynamic INT64 tensors every step -> O(1) fast replay, zero recapture, host buffer untouched
            for vals in ([31, 32, 33, 34, 35, 36], [41, 42, 43, 44, 45, 46], [51, 52, 53, 54, 55, 56]):
                b_next = _make_batch(vals)
                self.assertEqual(drt._prepare_draft_local(binding, runner, b_next, unit, indexer_checked=True)[0], unit)
                self.assertEqual(unit._i64_slot_owner.tolist(), vals)
            # Switching stream must rebuild _fast_stage_cache on the new stream instead of permanently missing.
            fake_npu.current_stream = lambda _dev: NS(npu_stream=888)
            self.assertEqual(drt._prepare_draft_local(binding, runner, _make_batch([61, 62, 63, 64, 65, 66]), unit, indexer_checked=True)[0], unit)
            self.assertEqual(drt._prepare_draft_local(binding, runner, _make_batch([71, 72, 73, 74, 75, 76]), unit, indexer_checked=True)[0], unit)
            self.assertEqual(unit._fast_stage_cache[1], 888)
            self.assertEqual(drt._prepare_draft_local(binding, runner, _make_batch([81, 82, 83, 84, 85, 86]), unit, indexer_checked=True)[0], unit)
            self.assertEqual(unit._i64_slot_owner.tolist(), [81, 82, 83, 84, 85, 86])
        self.assertEqual(capture_mock.call_count, 2)
        self.assertEqual(fake_graph.replay.call_count, 4)
        self.assertEqual(host_i32_slots.tolist(), [-1] * (rows * steps))


if __name__ == "__main__":
    unittest.main()
