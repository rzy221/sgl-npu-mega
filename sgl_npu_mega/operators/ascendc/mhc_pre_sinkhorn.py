"""SyncAll-free mHC pre-processing across batch sizes (decoupled Pre4 hot path and Post20+Sinkhorn side branch, 1..128 rows)."""

import torch
from bladert.graph.ops import AscendCOp, CaptureResult, KernelType, OpType, register

from sgl_npu_mega.operators._device import (
    available_vector_cores,
    is_contig_tensor as _is_contig,
    is_valid_fp32_eps as _valid_eps,
)


@register("mk_ascendc", op_type=OpType.register("MHC_PRE_PROJ"), kernel_type=KernelType.AscendC_VEC)
class MhcPreProj(AscendCOp):
    """K-dimension parallel projection and sum-of-squares reduction kernel supporting full 24-row, compact Pre4 (256 KiB), and side-branch Post20 slices."""

    kernel = "mhc_pre_proj"
    schema = kernel + "(Tensor x, Tensor phi, int blocks, int phi_start=0, int phi_rows=24, int out_width=32) -> Tensor"

    def capture(self, x, phi, blocks, phi_start=0, phi_rows=24, out_width=32):
        compact_pre = (phi_start == 0 and phi_rows == 4 and out_width == 8)
        post20_folded = (phi_start == 4 and phi_rows == 20 and out_width == 32 and blocks == 32)
        valid_slice = (
            compact_pre
            or (phi_start == 4 and phi_rows == 20 and out_width == 32)
            or (phi_start == 0 and phi_rows == 24 and out_width == 32)
        )
        if not (_is_contig(x, torch.bfloat16) and x.ndim == 3 and 1 <= x.size(0) <= 128
                and tuple(x.shape[1:]) == (4, 4096) and _is_contig(phi, torch.float32, shape=(24, 16384))
                and phi.device == x.device and type(blocks) is int and blocks in (16, 32, 64)
                and all(type(v) is int for v in (phi_start, phi_rows, out_width)) and valid_slice):
            raise ValueError("mhc_pre_proj invalid input shapes, block count, or projection slice")
        logic_blocks = 64 if post20_folded else blocks
        out = torch.empty((x.size(0), logic_blocks, out_width), dtype=torch.float32, device=x.device)
        return CaptureResult(
            inputs=[x, phi], outputs=[out],
            options={"attrs": {"blocks": blocks, "logic_blocks": logic_blocks,
                               "phi_start": phi_start, "phi_rows": phi_rows, "out_width": out_width}},
        )

    def eager(self, *args, **kwargs):
        raise NotImplementedError("mhc_pre_proj is capture-only")


def _valid_mhc_common(x, alpha, bias, gamma, norm_eps, hc_eps, rms_eps, *, allow_zero_rms, max_rows=128):
    return (
        _is_contig(x, torch.bfloat16) and x.ndim == 3 and 1 <= x.size(0) <= max_rows
        and tuple(x.shape[1:]) == (4, 4096) and _is_contig(alpha, torch.float32, shape=(3,))
        and _is_contig(bias, torch.float32, shape=(24,)) and _is_contig(gamma, torch.bfloat16, shape=(4096,))
        and all(t.device == x.device for t in (alpha, bias, gamma))
        and _valid_eps(norm_eps) and _valid_eps(hc_eps) and _valid_eps(rms_eps, allow_zero=allow_zero_rms)
    )


def _check_pre_inputs(x, partials, alpha, bias, gamma, norm_eps, hc_eps, rms_eps, blocks, *, allow_zero_rms):
    if not (_valid_mhc_common(x, alpha, bias, gamma, norm_eps, hc_eps, rms_eps, allow_zero_rms=allow_zero_rms)
            and _is_contig(partials, torch.float32) and partials.ndim == 3 and partials.device == x.device
            and partials.size(0) == x.size(0) and partials.size(1) in (16, 32, 64) and partials.size(2) in (8, 32)
            and type(blocks) is int and 1 <= blocks <= 64 and blocks <= x.size(0)):
        raise ValueError("mhc_sinkhorn hot-path invalid input shapes, dtypes, or hyperparameters")


@register("mk_ascendc", op_type=OpType.register("MHC_SINKHORN_RMS_NORM"), kernel_type=KernelType.AscendC_VEC)
class MhcSinkhornRmsNorm(AscendCOp):
    """Critical-path hot kernel: h_pre reduction + stream mixing + optional on-chip RMSNorm(4096) without blocking on 20-step Sinkhorn."""

    kernel = "mhc_sinkhorn_rms_norm"
    schema = (kernel + "(Tensor x, Tensor partials, Tensor alpha, Tensor bias, Tensor gamma, "
              "float norm_eps, float hc_eps, float rms_eps, int blocks) -> Tensor")

    def capture(self, x, partials, alpha, bias, gamma, norm_eps, hc_eps, rms_eps, blocks):
        _check_pre_inputs(x, partials, alpha, bias, gamma, norm_eps, hc_eps, rms_eps, blocks, allow_zero_rms=True)
        out = torch.empty((x.size(0), 4096), dtype=torch.bfloat16, device=x.device)
        return CaptureResult(
            inputs=[x, partials, alpha, bias, gamma], outputs=[out],
            options={"attrs": {"norm_eps": norm_eps, "hc_eps": hc_eps, "rms_eps": rms_eps, "blocks": blocks}},
        )

    def eager(self, *args, **kwargs):
        raise NotImplementedError("mhc_sinkhorn_rms_norm is capture-only")


@register("mk_ascendc", op_type=OpType.register("MHC_SINKHORN_DUAL_MX"), kernel_type=KernelType.AscendC_VEC)
class MhcSinkhornDualMx(AscendCOp):
    """Critical-path hot kernel: h_pre reduction + stream mixing + on-chip RMSNorm with single/dual MXFP8 quantization without blocking on 20-step Sinkhorn."""

    kernel = "mhc_sinkhorn_dual_mx"
    schema = (kernel + "(Tensor x, Tensor partials, Tensor alpha, Tensor bias, Tensor gamma, "
              "float norm_eps, float hc_eps, float rms_eps, int blocks, int dual_mx) "
              "-> (Tensor, Tensor, Tensor, Tensor, Tensor)")

    def capture(self, x, partials, alpha, bias, gamma, norm_eps, hc_eps, rms_eps, blocks, dual_mx):
        _check_pre_inputs(x, partials, alpha, bias, gamma, norm_eps, hc_eps, rms_eps, blocks, allow_zero_rms=False)
        if type(dual_mx) is not int or dual_mx not in (0, 1):
            raise ValueError("mhc_sinkhorn_dual_mx dual_mx must be 0 or 1")
        rows = x.size(0)
        outputs = [
            torch.empty((rows, 4096), dtype=torch.bfloat16, device=x.device),
            torch.empty((rows, 4096), dtype=torch.float8_e4m3fn, device=x.device),
            torch.empty((rows, 128), dtype=torch.float8_e8m0fnu, device=x.device),
            torch.empty((rows, 4096), dtype=torch.float8_e4m3fn, device=x.device),
            torch.empty((rows, 128), dtype=torch.float8_e8m0fnu, device=x.device),
        ]
        return CaptureResult(
            inputs=[x, partials, alpha, bias, gamma], outputs=outputs,
            options={"attrs": {"norm_eps": norm_eps, "hc_eps": hc_eps, "rms_eps": rms_eps,
                               "blocks": blocks, "dual_mx": dual_mx}},
        )

    def eager(self, *args, **kwargs):
        raise NotImplementedError("mhc_sinkhorn_dual_mx is capture-only")


@register("mk_ascendc", op_type=OpType.register("MHC_POST_SINKHORN"), kernel_type=KernelType.AscendC_VEC)
class MhcPostSinkhorn(AscendCOp):
    """Independent side-branch kernel consuming partials to produce h_post and 20-step Sinkhorn h_res in parallel with Attention/MoE."""

    kernel = "mhc_post_sinkhorn"
    schema = (kernel + "(Tensor partials, Tensor alpha, Tensor bias, float norm_eps, float hc_eps, int blocks) "
              "-> (Tensor, Tensor)")

    def capture(self, partials, alpha, bias, norm_eps, hc_eps, blocks):
        if not (_is_contig(partials, torch.float32) and partials.ndim == 3
                and 1 <= partials.size(0) <= 128 and partials.size(1) in (16, 32, 64) and partials.size(2) == 32
                and _is_contig(alpha, torch.float32, shape=(3,)) and _is_contig(bias, torch.float32, shape=(24,))
                and alpha.device == partials.device and bias.device == partials.device
                and _valid_eps(norm_eps) and _valid_eps(hc_eps)
                and type(blocks) is int and 1 <= blocks <= 64 and blocks <= partials.size(0)):
            raise ValueError("mhc_post_sinkhorn invalid input shapes, dtypes, or hyperparameters")
        rows = partials.size(0)
        outputs = [
            torch.empty((rows, 4), dtype=torch.float32, device=partials.device),
            torch.empty((rows, 4, 4), dtype=torch.float32, device=partials.device),
        ]
        return CaptureResult(
            inputs=[partials, alpha, bias], outputs=outputs,
            options={"attrs": {"norm_eps": norm_eps, "hc_eps": hc_eps, "blocks": blocks}},
        )

    def eager(self, *args, **kwargs):
        raise NotImplementedError("mhc_post_sinkhorn is capture-only")


def _proj_blocks(cores: int, cap: int = 64) -> int:
    for limit in (64, 32, 16):
        if limit <= cap and cores >= limit:
            return limit
    return 0


_MHC_HW_MAX_ROWS = 128


def mhc_pre_fused_available(device, *, dual_mx: bool = False) -> bool:
    """Check whether the device has the mHC hot-path and side-branch kernels for cross-layer fusion."""
    kernels = (
        (MhcPreProj.kernel, MhcSinkhornDualMx.kernel, MhcPostSinkhorn.kernel)
        if dual_mx else (MhcPreProj.kernel, MhcSinkhornRmsNorm.kernel, MhcPostSinkhorn.kernel)
    )
    cores = available_vector_cores(device, *kernels)
    return _proj_blocks(cores, 64) > 0 and _proj_blocks(cores, 32) > 0


def _prepare_mhc_launch(
    x, phi, alpha, bias, gamma, *, norm_eps, hc_eps, rms_eps, allow_zero_rms, kernels, pre_partials, max_rows,
):
    if not (_valid_mhc_common(x, alpha, bias, gamma, norm_eps, hc_eps, rms_eps,
                              allow_zero_rms=allow_zero_rms, max_rows=min(_MHC_HW_MAX_ROWS, int(max_rows)))
            and _is_contig(phi, torch.float32, shape=(24, 16384)) and phi.device == x.device):
        return None
    cores = available_vector_cores(x.device, *kernels)
    proj_blocks, post_blocks = _proj_blocks(cores, 64), _proj_blocks(cores, 32)
    if proj_blocks == 0 or post_blocks == 0:
        return None
    if not (pre_partials is not None and _is_contig(pre_partials, torch.float32) and pre_partials.ndim == 3
            and pre_partials.device == x.device and pre_partials.size(0) == x.size(0)
            and pre_partials.size(1) in (16, 32, 64) and pre_partials.size(2) == 8):
        pre_partials = torch.ops.mk_ascendc.mhc_pre_proj(x, phi, proj_blocks, 0, 4, 8)
    return pre_partials, post_blocks, min(cores, 64, x.size(0))


def _launch_post_sinkhorn(x, phi, alpha, bias, post_blocks, apply_blocks, norm_eps, hc_eps):
    post_partials = torch.ops.mk_ascendc.mhc_pre_proj(x, phi, post_blocks, 4, 20, 32)
    return torch.ops.mk_ascendc.mhc_post_sinkhorn(
        post_partials, alpha, bias, float(norm_eps), float(hc_eps), apply_blocks,
    )


def try_mhc_pre_rms_norm(
    x, phi, alpha, bias, gamma, *, norm_eps, hc_eps, rms_eps, pre_partials=None, max_rows: int = _MHC_HW_MAX_ROWS,
    capture=None,
):
    """SyncAll-free mHC + optional RMSNorm (256 KiB Pre4 hot path overlapped with Post20 side branch; caller sets row policy)."""
    from sgl_npu_mega.operators._device import in_native_capture

    if not in_native_capture(capture):
        return None
    plan = _prepare_mhc_launch(
        x, phi, alpha, bias, gamma, norm_eps=norm_eps, hc_eps=hc_eps, rms_eps=rms_eps,
        allow_zero_rms=True, kernels=(MhcPreProj.kernel, MhcSinkhornRmsNorm.kernel, MhcPostSinkhorn.kernel),
        pre_partials=pre_partials, max_rows=max_rows,
    )
    if plan is None:
        return None
    pre_partials, post_blocks, apply_blocks = plan
    norm = torch.ops.mk_ascendc.mhc_sinkhorn_rms_norm(
        x, pre_partials, alpha, bias, gamma, float(norm_eps), float(hc_eps), float(rms_eps), apply_blocks,
    )
    h_post, h_res = _launch_post_sinkhorn(x, phi, alpha, bias, post_blocks, apply_blocks, norm_eps, hc_eps)
    return norm, h_post, h_res


def try_mhc_pre_dual_mx(
    x, phi, alpha, bias, gamma, *, norm_eps, hc_eps, rms_eps, single_mx=False,
    pre_partials=None, max_rows: int = _MHC_HW_MAX_ROWS, capture=None,
):
    """SyncAll-free mHC + RMSNorm + single/dual MXFP8 quantization (Pre4 hot path overlapped with Post20 side branch; caller sets row policy)."""
    from sgl_npu_mega.operators._device import in_native_capture

    if not in_native_capture(capture):
        return None
    plan = _prepare_mhc_launch(
        x, phi, alpha, bias, gamma, norm_eps=norm_eps, hc_eps=hc_eps, rms_eps=rms_eps, allow_zero_rms=False,
        kernels=(MhcPreProj.kernel, MhcSinkhornDualMx.kernel, MhcPostSinkhorn.kernel),
        pre_partials=pre_partials, max_rows=max_rows,
    )
    if plan is None:
        return None
    pre_partials, post_blocks, apply_blocks = plan
    norm, q0, s0, q1, s1 = torch.ops.mk_ascendc.mhc_sinkhorn_dual_mx(
        x, pre_partials, alpha, bias, gamma, float(norm_eps), float(hc_eps), float(rms_eps),
        apply_blocks, 0 if single_mx else 1,
    )
    h_post, h_res = _launch_post_sinkhorn(x, phi, alpha, bias, post_blocks, apply_blocks, norm_eps, hc_eps)
    if single_mx:
        return norm, q0, s0, None, None, h_post, h_res
    return norm, q0, s0, q1, s1, h_post, h_res
