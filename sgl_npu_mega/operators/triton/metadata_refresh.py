"""Generic NPU Triton pure-tensor metadata refresh and draft staging operators (100% BIT_EXACT).

All public entry points take only tensors and scalars with no model-layer dependencies,
falling back to PyTorch automatically when the device is unsupported or initial compilation fails.
"""

import errno
import logging
import subprocess

import torch

from .._device import is_fatal_device_error

tl = None
logger = logging.getLogger(__name__)
_TRITON_READY: bool | None = None
_TRITON_KERNELS: dict[str, object] = {}
_COMPILED_KEYS: set[tuple[str, str, tuple]] = set()
_DISABLED_KEYS: set[tuple[str, str, tuple]] = set()
_INT_DTYPES = (torch.int32, torch.int64)
_TRITON_COMPILE_ERROR_NAMES = frozenset({
    "CompilationError",
    "CompileTimeAssertionFailure",
    "UnsupportedLanguageConstruct",
    "MLIRCompilationError",
    "PTXASError",
    "OutOfResources",
})


def _is_stream_capturing() -> bool:
    probe = getattr(getattr(torch, "npu", None), "is_current_stream_capturing", None)
    return bool(probe is not None and probe())


def _is_triton_compile_error(exc: BaseException) -> bool:
    """Identify deterministic Triton frontend/NPU backend compilation failures; propagate OOM, fatal device errors, and generic RuntimeErrors."""
    oom_type = getattr(torch, "OutOfMemoryError", None)
    if isinstance(exc, MemoryError) or (oom_type is not None and isinstance(exc, oom_type)) or is_fatal_device_error(exc):
        return False
    if isinstance(exc, (subprocess.CalledProcessError, FileNotFoundError, PermissionError)):
        return True
    if isinstance(exc, OSError) and exc.errno in (errno.EACCES, errno.EROFS, errno.ENOENT, errno.EEXIST):
        return True
    exc_type = type(exc)
    exc_mod = getattr(exc_type, "__module__", "") or ""
    if exc_mod.startswith("triton.backends."):
        return True
    return exc_type.__name__ in _TRITON_COMPILE_ERROR_NAMES and (
        exc_mod in ("triton.compiler.errors", "triton.runtime.errors", "triton.errors", "triton")
        or exc_mod.startswith(("triton.compiler.", "triton.runtime."))
    )


def _load_triton_kernels():
    global _TRITON_READY, tl
    if _TRITON_READY is not None:
        return _TRITON_KERNELS if _TRITON_READY else None
    try:
        import triton
        import triton.language as _tl
    except Exception as exc:  # pylint: disable=broad-exception-caught
        if is_fatal_device_error(exc):
            raise
        logger.debug("[sgl_npu_mega] Triton unavailable for metadata refresh: %s", exc)
        _TRITON_READY = False
        return None
    tl = _tl

    @triton.jit
    def _kda_refresh_body(
        working_ptr, scratch_ptr, query_ptr,
        out_valid_ptr, out_invalid_ptr, out_conv_ptr, out_lengths_ptr,
        out_bounds_ptr, out_source_ptr, out_dest_ptr, out_indices_ptr,
        batch_size: tl.constexpr, width: tl.constexpr, working_slots, scratch_slots, has_query: tl.constexpr,
    ):
        q0_ok = tl.where(tl.load(query_ptr).to(tl.int64) == 0, 1, 0) if has_query else tl.full([], 1, tl.int32)
        active_end = tl.full([], 0, tl.int32)
        used_mask = tl.full([], 0, tl.int32)
        valid_mask = tl.full([], 0, tl.int32)
        cand_lim = tl.minimum(batch_size, scratch_slots)

        for r in tl.static_range(batch_size):
            w, s = tl.load(working_ptr + r).to(tl.int64), tl.load(scratch_ptr + r).to(tl.int64)
            ok = (w >= 0) & (w < working_slots) & (s >= 0) & (s < scratch_slots)
            if has_query:
                qa, qb = tl.load(query_ptr + r).to(tl.int64), tl.load(query_ptr + r + 1).to(tl.int64)
                ok = ok & (q0_ok != 0) & ((qb - qa) == width)
            dup = tl.full([], 0, tl.int32)
            if r > 0:
                for p in tl.static_range(r):
                    p_ok = ((valid_mask >> p) & 1) != 0
                    pw, ps = tl.load(working_ptr + p).to(tl.int64), tl.load(scratch_ptr + p).to(tl.int64)
                    dup = dup | tl.where(p_ok & ok & ((pw == w) | (ps == s)), 1, 0)
            ok = ok & (dup == 0)
            valid_mask = valid_mask | tl.where(ok, 1 << r, 0)
            tl.store(out_valid_ptr + r, ok)
            tl.store(out_invalid_ptr + r, ~ok)
            tl.store(out_conv_ptr + r, tl.where(ok, w, -1).to(tl.int64))
            tl.store(out_source_ptr + r, tl.where(ok, tl.minimum(tl.maximum(w, 0), working_slots - 1), 0).to(tl.int64))
            active_end = tl.where(ok, r + 1, active_end)
            s_ok = ok & (s >= 0) & (s < cand_lim)
            used_mask = used_mask | tl.where(s_ok, 1 << tl.where(s_ok, s.to(tl.int32), 0), 0)

        safe_slot, found = (scratch_slots - 1).to(tl.int64), tl.full([], 0, tl.int32)
        for c in tl.static_range(batch_size):
            is_free = (c < cand_lim) & (((used_mask >> c) & 1) == 0) & (found == 0)
            safe_slot = tl.where(is_free, c, safe_slot).to(tl.int64)
            found = tl.where(is_free, 1, found)

        tl.store(out_bounds_ptr, tl.full([], 0, tl.int32))
        for r in tl.static_range(batch_size):
            tl.store(out_lengths_ptr + r, tl.where(r < active_end, width, 0).to(tl.int32))
            tl.store(out_bounds_ptr + r + 1, (tl.minimum(r + 1, active_end) * width).to(tl.int32))
            ok = ((valid_mask >> r) & 1) != 0
            s_c = tl.minimum(tl.maximum(tl.load(scratch_ptr + r).to(tl.int64), 0), scratch_slots - 1)
            d_start = tl.where(ok, s_c, safe_slot) * width
            tl.store(out_dest_ptr + r, d_start.to(tl.int64))
            d_i32 = d_start.to(tl.int32)
            for k in tl.static_range(width):
                tl.store(out_indices_ptr + r * width + k, d_i32 + k)

    @triton.jit
    def _kpool_write_body(
        req_ptr, start_ptr, tail_start_ptr, write_loc_ptr, output_slots_ptr, effective_n_ptr,
        vec_tail_ptr, vec_pool_ptr, vec_active_ptr, vec_cache_ptr, vec_comp_ptr,
        batch_size: tl.constexpr, width: tl.constexpr, pool_size: tl.constexpr, cand_pools: tl.constexpr,
        request_slots, cache_slots, has_effective_n: tl.constexpr,
    ):
        tail_size: tl.constexpr = width + pool_size
        req_mask = tl.full([], 0, tl.int32)
        cmask_lo, cmask_hi = tl.full([], 0, tl.int32), tl.full([], 0, tl.int32)

        for b in tl.static_range(batch_size):
            slot0 = tl.load(output_slots_ptr + b * width).to(tl.int64)
            req_raw = tl.load(req_ptr + b).to(tl.int64)
            act = (slot0 > 0) & (req_raw >= 0) & (req_raw < request_slots)
            req_c = tl.minimum(tl.maximum(req_raw, 0), request_slots - 1)
            st = tl.load(start_ptr + b).to(tl.int64)
            eff = tl.minimum(tl.maximum(tl.load(effective_n_ptr + b).to(tl.int64), 0), width) if has_effective_n else tl.full([], width, tl.int64)
            closed = tl.minimum(tl.maximum((st + eff) // pool_size - st // pool_size, 0), cand_pools)

            for w in tl.static_range(width):
                tl.store(vec_active_ptr + b * width + w, act)

            req_ok = act & (req_c >= 0) & (req_c <= batch_size)
            req_mask = req_mask | tl.where(req_ok, 1 << tl.where(req_ok, req_c.to(tl.int32), 0), 0)
            for p in tl.static_range(cand_pools):
                wl = tl.load(write_loc_ptr + b * cand_pools + p).to(tl.int64)
                done = act & (p < closed) & (wl >= 0) & (wl < cache_slots)
                wl_c = tl.minimum(tl.maximum(wl, 0), cache_slots - 1)
                tl.store(vec_comp_ptr + b * cand_pools + p, done)
                lo_ok = done & (wl_c >= 0) & (wl_c < 31)
                hi_ok = done & (wl_c >= 31) & (wl_c <= batch_size * cand_pools)
                cmask_lo = cmask_lo | tl.where(lo_ok, 1 << tl.where(lo_ok, wl_c.to(tl.int32), 0), 0)
                cmask_hi = cmask_hi | tl.where(hi_ok, 1 << tl.where(hi_ok, (wl_c - 31).to(tl.int32), 0), 0)

        safe_req, req_found = tl.full([], 0, tl.int64), tl.full([], 0, tl.int32)
        for c in tl.static_range(batch_size + 1):
            is_free = (((req_mask >> c) & 1) == 0) & (req_found == 0)
            safe_req = tl.where(is_free, c, safe_req).to(tl.int64)
            req_found = tl.where(is_free, 1, req_found)

        safe_cache, cache_found = tl.full([], 0, tl.int64), tl.full([], 0, tl.int32)
        for c in tl.static_range(batch_size * cand_pools + 1):
            used_c = ((cmask_lo >> c) & 1) if c < 31 else ((cmask_hi >> (c - 31)) & 1)
            is_free = (used_c == 0) & (cache_found == 0)
            safe_cache = tl.where(is_free, c, safe_cache).to(tl.int64)
            cache_found = tl.where(is_free, 1, cache_found)

        for b in tl.static_range(batch_size):
            slot0 = tl.load(output_slots_ptr + b * width).to(tl.int64)
            req_raw = tl.load(req_ptr + b).to(tl.int64)
            act = (slot0 > 0) & (req_raw >= 0) & (req_raw < request_slots)
            req_c = tl.minimum(tl.maximum(req_raw, 0), request_slots - 1)
            st, ts = tl.load(start_ptr + b).to(tl.int64), tl.load(tail_start_ptr + b).to(tl.int64)
            eff = tl.minimum(tl.maximum(tl.load(effective_n_ptr + b).to(tl.int64), 0), width) if has_effective_n else tl.full([], width, tl.int64)
            closed = tl.minimum(tl.maximum((st + eff) // pool_size - st // pool_size, 0), cand_pools)
            sbase = tl.where(act, req_c, safe_req) * tail_size
            for w in tl.static_range(width):
                tidx = (st + w) % tail_size
                tidx = tl.where(tidx < 0, tidx + tail_size, tidx)
                tl.store(vec_tail_ptr + b * width + w, sbase + tidx)
            for r in tl.static_range(pool_size):
                for p in tl.static_range(cand_pools):
                    pidx = (ts + p * pool_size + r) % tail_size
                    pidx = tl.where(pidx < 0, pidx + tail_size, pidx)
                    tl.store(vec_pool_ptr + (r * batch_size + b) * cand_pools + p, sbase + pidx)
            for p in tl.static_range(cand_pools):
                wl = tl.load(write_loc_ptr + b * cand_pools + p).to(tl.int64)
                done = act & (p < closed) & (wl >= 0) & (wl < cache_slots)
                wl_c = tl.minimum(tl.maximum(wl, 0), cache_slots - 1)
                tl.store(vec_cache_ptr + b * cand_pools + p, tl.where(done, wl_c, safe_cache))

    @triton.jit
    def _short_index_body(pos_ptr, ends_ptr, out_ptr, row, batch_size: tl.constexpr, cols: tl.constexpr, BLOCK: tl.constexpr):
        pos = tl.load(pos_ptr + row).to(tl.int64)
        valid = (row < tl.load(ends_ptr + batch_size - 1).to(tl.int64)) & (pos >= 0)
        for base in tl.static_range(0, cols, BLOCK):
            col = base + tl.arange(0, BLOCK)
            tl.store(out_ptr + row * cols + col, tl.where(valid & (col <= pos), col, -1), mask=col < cols)

    @triton.jit
    def _kpool_read_body(
        pos_ptr, ends_ptr, lens_ptr, tails_ptr, pages_ptr,
        out_ends_ptr, out_lens_ptr, out_tails_ptr, out_pages_ptr, out_keep_ptr, out_repl_ptr,
        idx, rows: tl.constexpr, batch_size: tl.constexpr, cols: tl.constexpr,
        page_cols, page_in_s0, page_out_s0, topk: tl.constexpr, pool_size: tl.constexpr, BLOCK_C: tl.constexpr,
    ):
        if idx < rows:
            valid = idx < tl.load(ends_ptr + batch_size - 1).to(tl.int64)
            visible = tl.where(valid, tl.load(pos_ptr + idx).to(tl.int64), 0) + 1
            tail_start = (visible // pool_size) * pool_size
            history = tl.minimum(tail_start, topk)
            diff_i32, tail_len, row_off = (tail_start - history).to(tl.int32), visible - tail_start, idx * cols
            for base in tl.static_range(0, cols, BLOCK_C):
                c = base + tl.arange(0, BLOCK_C)
                m = c < cols
                tl.store(out_keep_ptr + row_off + c, valid & (c < history), mask=m)
                tail_c = c.to(tl.int64) - history
                tl.store(out_repl_ptr + row_off + c, tl.where(valid & (tail_c >= 0) & (tail_c < tail_len), diff_i32 + c.to(tl.int32), -1), mask=m)
        else:
            b = idx - rows
            if b < batch_size:
                tl.store(out_ends_ptr + b, tl.load(ends_ptr + b))
                tl.store(out_lens_ptr + b, tl.maximum(tl.load(lens_ptr + b), 1))
                tl.store(out_tails_ptr + b, tl.load(tails_ptr + b))
                in_base, out_base, col = b * page_in_s0, b * page_out_s0, 0
                while col < page_cols:
                    offs = col + tl.arange(0, BLOCK_C)
                    m = offs < page_cols
                    tl.store(out_pages_ptr + out_base + offs, tl.load(pages_ptr + in_base + offs, mask=m, other=0), mask=m)
                    col += BLOCK_C

    @triton.jit
    def _stage_step(slot_ptr, kv_ptr, out_cache_loc_ptr, r, base_kv, row_ok, steps: tl.constexpr, step_idx: tl.constexpr, slot_is_i32: tl.constexpr):
        v64 = tl.load(out_cache_loc_ptr + r * steps + step_idx).to(tl.int64)
        if slot_is_i32:
            slot_ok = row_ok & (v64 > 0) & (v64 <= 2147483647)
            tl.store(slot_ptr + r, tl.where(slot_ok, v64, 0).to(tl.int32))
        else:
            slot_ok = row_ok & (v64 > 0)
            tl.store(slot_ptr + r, tl.where(slot_ok, v64, 0))
        tl.store(kv_ptr + r, tl.where(row_ok, base_kv + (step_idx + 1), 1).to(tl.int32))

    @triton.jit
    def _draft_fast_stage_kernel(
        token_pages_ptr, req_idx_ptr, seq_lens_ptr, out_cache_loc_ptr, dst_pages_ptr,
        s0_ptr, s1_ptr, s2_ptr, s3_ptr, s4_ptr, s5_ptr,
        kv0_ptr, kv1_ptr, kv2_ptr, kv3_ptr, kv4_ptr, kv5_ptr,
        rows: tl.constexpr, steps: tl.constexpr, inner_steps: tl.constexpr,
        live_rows, num_req_rows, page_size, page_cols, tp_s0, tp_s1, dst_s0, slot_is_i32: tl.constexpr, BLOCK_P: tl.constexpr,
    ):
        r, tile = tl.program_id(0), tl.program_id(1)
        if r >= rows:
            return
        req_row = tl.load(req_idx_ptr + r).to(tl.int64)
        row_ok = (r < live_rows) & (req_row >= 0) & (req_row < num_req_rows)

        if tile == 0:
            base_kv = tl.load(seq_lens_ptr + r).to(tl.int32)
            if inner_steps >= 1:
                _stage_step(s0_ptr, kv0_ptr, out_cache_loc_ptr, r, base_kv, row_ok, steps, 0, slot_is_i32)
            if inner_steps >= 2:
                _stage_step(s1_ptr, kv1_ptr, out_cache_loc_ptr, r, base_kv, row_ok, steps, 1, slot_is_i32)
            if inner_steps >= 3:
                _stage_step(s2_ptr, kv2_ptr, out_cache_loc_ptr, r, base_kv, row_ok, steps, 2, slot_is_i32)
            if inner_steps >= 4:
                _stage_step(s3_ptr, kv3_ptr, out_cache_loc_ptr, r, base_kv, row_ok, steps, 3, slot_is_i32)
            if inner_steps >= 5:
                _stage_step(s4_ptr, kv4_ptr, out_cache_loc_ptr, r, base_kv, row_ok, steps, 4, slot_is_i32)
            if inner_steps >= 6:
                _stage_step(s5_ptr, kv5_ptr, out_cache_loc_ptr, r, base_kv, row_ok, steps, 5, slot_is_i32)

        safe_row = tl.where(row_ok, req_row, 0)
        offs = tile * BLOCK_P + tl.arange(0, BLOCK_P)
        col_m = offs < page_cols
        pv = tl.load(token_pages_ptr + safe_row * tp_s0 + offs * tp_s1, mask=row_ok & col_m, other=0).to(tl.int64)
        # Match Python/PyTorch floor division for negative sentinels (e.g. -1 // page_size == -1, not 0) with one division.
        page_idx = tl.where(pv >= 0, pv, pv - page_size + 1) // page_size
        tl.store(dst_pages_ptr + r * dst_s0 + offs, tl.where(row_ok, page_idx.to(tl.int32), 0), mask=col_m)

    @triton.jit
    def _verify_prepare_fused_kernel(
        working_ptr, scratch_ptr, query_ptr,
        out_valid_ptr, out_invalid_ptr, out_conv_ptr, out_lengths_ptr,
        out_bounds_ptr, out_source_ptr, out_dest_ptr, out_indices_ptr,
        working_slots, scratch_slots, has_query: tl.constexpr,
        req_ptr, start_ptr, tail_start_ptr, write_loc_ptr, output_slots_ptr, effective_n_ptr,
        vec_tail_ptr, vec_pool_ptr, vec_active_ptr, vec_cache_ptr, vec_comp_ptr,
        request_slots, cache_slots, has_effective_n: tl.constexpr,
        pos_ptr, ends_ptr, lens_ptr, tails_ptr, pages_ptr,
        out_ends_ptr, out_lens_ptr, out_tails_ptr, out_pages_ptr, out_keep_ptr, out_repl_ptr,
        page_cols, page_in_s0, page_out_s0,
        batch_size: tl.constexpr, width: tl.constexpr, pool_size: tl.constexpr, cand_pools: tl.constexpr,
        rows: tl.constexpr, cols: tl.constexpr, topk: tl.constexpr, is_short: tl.constexpr, BLOCK_C: tl.constexpr,
    ):
        pid = tl.program_id(0)
        if pid == 0:
            _kda_refresh_body(
                working_ptr, scratch_ptr, query_ptr,
                out_valid_ptr, out_invalid_ptr, out_conv_ptr, out_lengths_ptr,
                out_bounds_ptr, out_source_ptr, out_dest_ptr, out_indices_ptr,
                batch_size, width, working_slots, scratch_slots, has_query,
            )
        elif pid == 1:
            _kpool_write_body(
                req_ptr, start_ptr, tail_start_ptr, write_loc_ptr, output_slots_ptr, effective_n_ptr,
                vec_tail_ptr, vec_pool_ptr, vec_active_ptr, vec_cache_ptr, vec_comp_ptr,
                batch_size, width, pool_size, cand_pools, request_slots, cache_slots, has_effective_n,
            )
        elif is_short:
            _short_index_body(pos_ptr, ends_ptr, out_repl_ptr, pid - 2, batch_size, cols, BLOCK_C)
        else:
            _kpool_read_body(
                pos_ptr, ends_ptr, lens_ptr, tails_ptr, pages_ptr,
                out_ends_ptr, out_lens_ptr, out_tails_ptr, out_pages_ptr, out_keep_ptr, out_repl_ptr,
                pid - 2, rows, batch_size, cols, page_cols, page_in_s0, page_out_s0, topk, pool_size, BLOCK_C,
            )

    globals().update({
        "_kda_refresh_body": _kda_refresh_body,
        "_kpool_write_body": _kpool_write_body,
        "_short_index_body": _short_index_body,
        "_kpool_read_body": _kpool_read_body,
        "_stage_step": _stage_step,
    })
    _TRITON_KERNELS.update({
        "draft_stage": _draft_fast_stage_kernel,
        "verify_prepare_fused": _verify_prepare_fused_kernel,
    })
    _TRITON_READY = True
    return _TRITON_KERNELS


def _launch_triton(name: str, device, compile_key: tuple, grid: tuple[int, ...], *args, **kwargs) -> bool:
    """Launch a Triton kernel keyed by (name, device, compile_key); cache deterministic first-compile failures and fall back to PyTorch."""
    key = (name, str(device), compile_key)
    if key in _DISABLED_KEYS or device.type != "npu" or (kernels := _load_triton_kernels()) is None:
        return False
    kernel = kernels[name]
    if key in _COMPILED_KEYS:
        kernel[grid](*args, **kwargs)
        return True
    if _is_stream_capturing():
        return False
    try:
        kernel[grid](*args, **kwargs)
    except Exception as exc:  # pylint: disable=broad-exception-caught
        if _is_stream_capturing() or not _is_triton_compile_error(exc):
            raise
        logger.warning(
            "[sgl_npu_mega] Triton kernel %s compile failed (%s); disabling for key=%s and falling back to PyTorch",
            name, exc, compile_key,
        )
        _DISABLED_KEYS.add(key)
        return False
    _COMPILED_KEYS.add(key)
    return True


def _dtypes(*tensors) -> tuple:
    return tuple(None if t is None else t.dtype for t in tensors)


def _all_contig(*tensors) -> bool:
    return all(t is None or t.is_contiguous() for t in tensors)


def try_triton_stage_draft_fast(
    token_pages: torch.Tensor,
    req_pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    out_cache_loc: torch.Tensor,
    dst_pages: torch.Tensor,
    slot_targets: tuple[torch.Tensor, ...],
    kv_targets: tuple[torch.Tensor, ...],
    *,
    rows: int,
    steps: int,
    page_size: int,
    live_rows: int | None = None,
) -> bool:
    """Pure-tensor entry point: refresh draft write slots, lengths, and page tables in one parallel Triton kernel."""
    inner_steps = len(slot_targets)
    eff_live = rows if live_rows is None else int(live_rows)
    if (
        token_pages.ndim != 2 or dst_pages.ndim != 2
        or int(token_pages.shape[0]) <= 0 or int(token_pages.shape[1]) <= 0 or int(page_size) <= 0
        or not (1 <= rows <= 16 and 0 <= eff_live <= rows and 1 <= inner_steps <= 6)
        or len(kv_targets) != inner_steps or steps < inner_steps + 1
        or int(dst_pages.shape[0]) < rows or int(dst_pages.shape[1]) < int(token_pages.shape[1])
        or not _all_contig(req_pool_indices, seq_lens, out_cache_loc, *slot_targets, *kv_targets)
        or dst_pages.stride(1) != 1
        or req_pool_indices.numel() < rows or seq_lens.numel() < rows or out_cache_loc.numel() < rows * steps
        or req_pool_indices.dtype not in _INT_DTYPES or seq_lens.dtype not in _INT_DTYPES
        or out_cache_loc.dtype not in _INT_DTYPES or token_pages.dtype not in _INT_DTYPES or dst_pages.dtype != torch.int32
        or slot_targets[0].dtype not in _INT_DTYPES
        or any(t.dtype != slot_targets[0].dtype or t.numel() < rows or t.device != dst_pages.device for t in slot_targets)
        or any(t.dtype != torch.int32 or t.numel() < rows or t.device != dst_pages.device for t in kv_targets)
        or any(t.device != dst_pages.device for t in (token_pages, req_pool_indices, seq_lens, out_cache_loc))
    ):
        return False
    num_req_rows = int(token_pages.shape[0])
    slot_ptrs = list(slot_targets) + [slot_targets[0]] * (6 - inner_steps)
    kv_ptrs = list(kv_targets) + [kv_targets[0]] * (6 - inner_steps)
    ckey = (rows, steps, inner_steps, *_dtypes(
        slot_targets[0], req_pool_indices, seq_lens, out_cache_loc, token_pages, dst_pages, *kv_targets,
    ))
    page_cols = int(token_pages.shape[1])
    return _launch_triton(
        "draft_stage", dst_pages.device, ckey, (rows, max(1, (page_cols + 255) // 256)),
        token_pages, req_pool_indices, seq_lens, out_cache_loc, dst_pages, *slot_ptrs, *kv_ptrs,
        rows=rows, steps=steps, inner_steps=inner_steps, live_rows=eff_live, num_req_rows=num_req_rows,
        page_size=int(page_size), page_cols=page_cols, tp_s0=int(token_pages.stride(0)),
        tp_s1=int(token_pages.stride(1)), dst_s0=int(dst_pages.stride(0)),
        slot_is_i32=(slot_targets[0].dtype == torch.int32), BLOCK_P=256,
    )


def try_triton_verify_prepare_fused(
    working: torch.Tensor | None,
    scratch: torch.Tensor | None,
    query: torch.Tensor | None,
    kda_outs: tuple[torch.Tensor | None, ...],
    req: torch.Tensor,
    write_start: torch.Tensor,
    tail_logical_start: torch.Tensor,
    write_loc: torch.Tensor,
    output_slots: torch.Tensor,
    effective_n: torch.Tensor | None,
    vec_tensors: tuple[torch.Tensor, ...],
    positions: torch.Tensor,
    ends: torch.Tensor,
    out_repl: torch.Tensor,
    *,
    batch: int,
    width: int,
    pool_size: int,
    working_slots: int,
    scratch_slots: int,
    request_slots: int,
    cache_slots: int,
    is_short: bool = True,
    read_inputs: tuple[torch.Tensor, ...] | None = None,
    read_outs: tuple[torch.Tensor, ...] | None = None,
    topk: int = 0,
) -> bool:
    """Pure-tensor entry point: fuse the three verify preparation stages (KDA + KPoolWrite + ShortIndex/KPoolRead) in one Triton kernel."""
    if (
        working is None or scratch is None
        or not (1 <= batch <= 16 and 1 <= width <= 8 and pool_size > 0)
        or min(working_slots, scratch_slots, request_slots, cache_slots) <= 0
    ):
        return False
    rows, cand_pools = batch * width, (width + pool_size - 1) // pool_size
    dev = working.device
    if (
        cand_pools <= 0 or batch * cand_pools > 61
        or scratch_slots < batch or request_slots <= batch or cache_slots <= batch * cand_pools
        or len(kda_outs) != 8 or len(vec_tensors) != 5
        or out_repl is None or out_repl.ndim != 2 or int(out_repl.shape[0]) != rows or int(out_repl.shape[1]) <= 0
    ):
        return False
    out_valid, out_invalid, out_conv, out_lengths, out_bounds, out_source, out_dest, out_indices = kda_outs
    v_tail, v_pool, v_active, v_cache, v_comp = vec_tensors
    pool_elems, cand_elems = batch * pool_size * cand_pools, batch * cand_pools
    checks = (
        (working, batch), (scratch, batch), (req, batch), (write_start, batch), (tail_logical_start, batch),
        (write_loc, cand_elems), (output_slots, rows), (positions, rows), (ends, batch), (out_repl, rows),
        *(([(query, batch + 1)] if query is not None else []) + ([(effective_n, batch)] if effective_n is not None else [])),
        (out_conv, batch), (out_lengths, batch), (out_bounds, batch + 1), (out_source, batch), (out_dest, batch),
        (out_indices, rows), (v_tail, rows), (v_pool, pool_elems), (v_cache, cand_elems),
    )
    bchecks = ((out_valid, batch), (out_invalid, batch), (v_active, rows), (v_comp, cand_elems))
    if (
        any(t is None or t.device != dev or not t.is_contiguous() or t.dtype not in _INT_DTYPES or t.numel() < n for t, n in checks)
        or any(t is None or t.device != dev or not t.is_contiguous() or t.dtype != torch.bool or t.numel() < n for t, n in bchecks)
        or any(t.dtype != torch.int64 for t in (out_conv, out_source, out_dest, v_tail, v_pool, v_cache))
        or any(t.dtype != torch.int32 for t in (out_lengths, out_bounds, out_indices, out_repl))
    ):
        return False
    cols = int(out_repl.shape[1])
    if is_short:
        lens = tails = pages = out_ends = out_lens = out_tails = out_pages = out_keep = ends
        page_cols, page_in_s0, page_out_s0, grid = 0, 0, 0, (2 + rows,)
        extra_dtypes = ()
    else:
        if read_inputs is None or read_outs is None or len(read_inputs) != 3 or len(read_outs) != 5 or topk <= 0 or cols != topk + pool_size - 1:
            return False
        lens, tails, pages = read_inputs
        out_ends, out_lens, out_tails, out_pages, out_keep = read_outs
        if (
            not _all_contig(lens, tails, out_ends, out_lens, out_tails, out_keep)
            or pages.ndim != 2 or out_pages.ndim != 2 or int(pages.shape[1]) <= 0
            or int(pages.shape[0]) < batch or int(out_pages.shape[0]) < batch
            or int(out_pages.shape[1]) < int(pages.shape[1])
            or pages.stride(1) != 1 or out_pages.stride(1) != 1
            or any(t.device != dev for t in (lens, tails, pages, out_ends, out_lens, out_tails, out_pages, out_keep))
            or any(t.dtype not in _INT_DTYPES or t.numel() < batch for t in (lens, tails, out_ends, out_lens, out_tails))
            or pages.dtype not in _INT_DTYPES or out_pages.dtype not in _INT_DTYPES
            or out_ends.dtype != ends.dtype or out_lens.dtype != lens.dtype
            or out_tails.dtype != tails.dtype or out_pages.dtype != pages.dtype
            or out_keep.dtype != torch.bool or out_keep.numel() < rows * cols
        ):
            return False
        page_cols, page_in_s0, page_out_s0 = int(pages.shape[1]), int(pages.stride(0)), int(out_pages.stride(0))
        grid = (2 + rows + batch,)
        extra_dtypes = _dtypes(lens, tails, pages, out_ends, out_lens, out_tails, out_pages)
    ckey = (
        is_short, batch, width, pool_size, cand_pools, cols, topk if not is_short else 0,
        query is not None, effective_n is not None,
        *_dtypes(
            working, scratch, query, out_valid, out_conv, out_lengths, out_bounds, out_source, out_dest, out_indices,
            req, write_start, tail_logical_start, write_loc, output_slots, effective_n,
            *vec_tensors, positions, ends, out_repl,
        ),
        *extra_dtypes,
    )
    return _launch_triton(
        "verify_prepare_fused", dev, ckey, grid,
        working, scratch, query if query is not None else working,
        out_valid, out_invalid, out_conv, out_lengths, out_bounds, out_source, out_dest, out_indices,
        working_slots, scratch_slots, query is not None,
        req, write_start, tail_logical_start, write_loc, output_slots, effective_n if effective_n is not None else req,
        *vec_tensors, request_slots, cache_slots, effective_n is not None,
        positions, ends, lens, tails, pages,
        out_ends, out_lens, out_tails, out_pages, out_keep, out_repl,
        page_cols, page_in_s0, page_out_s0,
        batch_size=batch, width=width, pool_size=pool_size, cand_pools=cand_pools,
        rows=rows, cols=cols, topk=topk, is_short=is_short, BLOCK_C=256,
    )
