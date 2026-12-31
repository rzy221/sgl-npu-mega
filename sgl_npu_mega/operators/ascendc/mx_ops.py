"""AscendC MXFP8 quantization and static grouped projection operators (ClippedSwiGLU+MX, RMS+DualMX, CUBE grouped projection)."""

import torch
from bladert.graph.ops import AscendCOp, CaptureResult, KernelType, OpType, register

from sgl_npu_mega.operators._device import available_vector_cores, is_contig_tensor, is_valid_fp32_eps

from ._payload import has_kernels

_SUPPORTED_PROJ_DIMS = {4096: 512, 256: 4096}
_SCALE_DTYPES = (torch.uint8, torch.float8_e8m0fnu)


def _valid_bf16(x, *, width=None, min_rows=1, max_rows=None):
    if not is_contig_tensor(x, torch.bfloat16):
        return False
    if max_rows is None:
        return x.ndim == 1 and (width is None or x.shape[0] == width)
    return x.ndim == 2 and min_rows <= x.shape[0] <= max_rows and (width is None or x.shape[1] == width)


def _swiglu_valid(x, blocks):
    return (_valid_bf16(x, width=512, min_rows=1, max_rows=1024)
            and type(blocks) is int and 1 <= blocks <= 64 and blocks <= x.size(0))


@register("mk_ascendc", op_type=OpType.register("CLIPPED_SWIGLU_MX_QUANT"), kernel_type=KernelType.AscendC_VEC)
class ClippedSwigluMx(AscendCOp):
    """Fused clipped SwiGLU and OCP MXFP8 quantization kernel across 1..1024 rows."""

    kernel = "clipped_swiglu_mx_quant"
    schema = kernel + "(Tensor x, int blocks) -> (Tensor, Tensor)"

    def capture(self, x, blocks):
        if not _swiglu_valid(x, blocks):
            raise ValueError("clipped_swiglu_mx_quant requires contiguous [1..1024, 512] BF16 input and valid block count")
        outputs = [
            torch.empty((x.size(0), 256), dtype=torch.float8_e4m3fn, device=x.device),
            torch.empty((x.size(0), 4, 2), dtype=torch.float8_e8m0fnu, device=x.device),
        ]
        return CaptureResult(inputs=[x], outputs=outputs, options={"attrs": {"blocks": blocks}})

    def eager(self, *args, **kwargs):
        raise NotImplementedError("clipped_swiglu_mx_quant is capture-only")


def try_clipped_swiglu_mx(x, *, capture=None):
    from sgl_npu_mega.operators._device import in_native_capture

    if not in_native_capture(capture) or not _valid_bf16(x, width=512, min_rows=1, max_rows=1024):
        return None
    cores = available_vector_cores(x.device, ClippedSwigluMx.kernel)
    if cores <= 0:
        return None
    return torch.ops.mk_ascendc.clipped_swiglu_mx_quant(x, min(cores, 64, x.size(0)))


def _rms_valid(x, weight, eps, blocks):
    if not (_valid_bf16(x, width=4096, min_rows=1, max_rows=128)
            and _valid_bf16(weight, width=4096) and weight.device == x.device
            and is_valid_fp32_eps(eps) and type(blocks) is int):
        return False
    rows = x.size(0)
    tiles_per_row = 8 if (blocks > rows * 4 and blocks <= rows * 8 and blocks <= 64) else 4
    return 1 <= blocks <= 64 and blocks <= rows * tiles_per_row


@register("mk_ascendc", op_type=OpType.register("RMS_DUAL_MX_QUANT"), kernel_type=KernelType.AscendC_VEC)
class RmsDualMx(AscendCOp):
    """Share one rounded RMSNorm result across gate and dual expert paths for 1..128 rows."""

    kernel = "rms_dual_mx_quant"
    schema = kernel + "(Tensor x, Tensor weight, float eps, int blocks) -> (Tensor, Tensor, Tensor, Tensor, Tensor)"

    def capture(self, x, weight, eps, blocks):
        if not _rms_valid(x, weight, eps, blocks):
            raise ValueError("rms_dual_mx_quant requires contiguous [1..128, 4096] BF16 input, 4096-element weight, valid eps, and valid block count")
        rows = x.size(0)
        outputs = [torch.empty_like(x)]
        for _ in range(2):
            outputs.extend((torch.empty_like(x, dtype=torch.float8_e4m3fn),
                            torch.empty((rows, 128), dtype=torch.float8_e8m0fnu, device=x.device)))
        return CaptureResult(inputs=[x, weight], outputs=outputs, options={"attrs": {"eps": eps, "blocks": blocks}})

    def eager(self, *args, **kwargs):
        raise NotImplementedError("rms_dual_mx_quant is capture-only")


def try_rms_dual(x, weight, eps, blocks=None, *, capture=None):
    from sgl_npu_mega.operators._device import in_native_capture

    if not in_native_capture(capture):
        return None
    if blocks is None:
        if not _valid_bf16(x, width=4096, min_rows=1, max_rows=128):
            return None
        cores = available_vector_cores(x.device, RmsDualMx.kernel)
        if cores <= 0:
            return None
        rows = x.size(0)
        blocks = min(cores, 64, rows if rows >= 16 else rows * 4)
    if not _rms_valid(x, weight, eps, blocks) or available_vector_cores(x.device, RmsDualMx.kernel) < blocks:
        return None
    return torch.ops.mk_ascendc.rms_dual_mx_quant(x, weight, eps, blocks)


@register("mk_ascendc", op_type=OpType.register("MX_GROUPED_PROJECTION"), kernel_type=KernelType.AscendC_CUBE)
class MxGroupedProjectionOp(AscendCOp):
    """Capture-only CUBE static grouped projection kernel for NZ weights and MXFP8 activations."""

    kernel = "mx_grouped_projection"
    schema = (
        "mx_grouped_projection(Tensor x, Tensor sc, Tensor w, Tensor ws, "
        "Tensor cnt, int n, int sparse) -> Tensor"
    )

    def capture(self, x, sc, w, ws, cnt, n, sparse):
        if (not is_contig_tensor(x, torch.float8_e4m3fn, ndim=2) or _SUPPORTED_PROJ_DIMS.get(x.shape[1]) != n
                or type(sparse) is not int or sparse not in (0, 1)
                or not (8 <= x.shape[0] <= (64 if sparse else 1024) and x.shape[0] % 8 == 0)
                or not is_contig_tensor(cnt, torch.int64, ndim=1, device=x.device)):
            raise ValueError("mx_grouped_projection capture arguments do not match contract")
        rows, k = int(x.shape[0]), int(x.shape[1])
        experts = int(w.shape[0]) if isinstance(w, torch.Tensor) and w.ndim == 3 else 0
        expected_cnt = experts * 2 if sparse else experts
        if (
            experts <= 0
            or cnt.shape != (expected_cnt,)
            or not is_contig_tensor(sc, _SCALE_DTYPES, shape=(rows, k // 64, 2), device=x.device)
            or not isinstance(w, torch.Tensor) or w.dtype != torch.float8_e4m3fn or w.device != x.device
            or tuple(w.shape) != (experts, int(n), k)
            or not isinstance(ws, torch.Tensor) or ws.dtype not in _SCALE_DTYPES or ws.device != x.device
            or tuple(ws.shape) != (experts, int(n), k // 64, 2)
        ):
            raise ValueError("mx_grouped_projection capture arguments do not match contract")
        y = torch.empty((rows, int(n)), dtype=torch.bfloat16, device=x.device)
        return CaptureResult(
            inputs=[x, sc, w, ws, cnt],
            outputs=[y],
            options={"attrs": {"n": int(n), "sparse": int(sparse)}},
        )

    def eager(self, *args, **kwargs):
        raise NotImplementedError("mx_grouped_projection is capture-only")


def try_project(capture, x, scale, weight, weight_scale, groups):
    """Capture the static CUBE grouped projection when shape and payload contracts match; return None to fall back."""
    if capture is None or x.device.type != "npu" or not is_contig_tensor(x, torch.float8_e4m3fn, ndim=2):
        return None
    rows, k = x.shape
    n = _SUPPORTED_PROJ_DIMS.get(k)
    if n is None or groups is None or not is_contig_tensor(groups, torch.int64, device=x.device):
        return None
    if groups.ndim == 2 and groups.shape[1] == 2:
        sparse = True
    elif groups.ndim == 1:
        sparse = False
    else:
        return None
    if rows % 8 != 0 or not (8 <= rows <= (64 if sparse else 1024)):
        return None
    experts = groups.shape[0]
    if experts <= 0:
        return None
    if (
        not is_contig_tensor(scale, _SCALE_DTYPES, shape=(rows, k // 64, 2), device=x.device)
        or weight is None or weight.shape != (experts, k, n) or weight.dtype != x.dtype
        or weight.storage_offset() != 0 or weight.stride() != (k * n, 1, k)
        or weight_scale is None or weight_scale.shape != (experts, k // 64, n, 2)
        or weight_scale.storage_offset() != 0 or weight_scale.stride() != (n * k // 32, 2, k // 32, 1)
        or weight_scale.dtype not in _SCALE_DTYPES
        or weight.device != x.device or weight_scale.device != x.device
    ):
        return None
    if not has_kernels(MxGroupedProjectionOp.kernel):
        return None

    import torch_npu

    if torch_npu.get_npu_format(weight) != 29:
        return None
    with torch._C._DisableTorchDispatch():
        w_view = weight.transpose(1, 2)
        ws_view = weight_scale.transpose(1, 2)
        cnt_view = groups.view(-1)
    return torch.ops.mk_ascendc.mx_grouped_projection(
        x, scale, w_view, ws_view, cnt_view, n, int(sparse),
    )
