"""Capture-only Target Verify convolution, recurrence and gated O-Norm."""

import torch
from bladert.graph.ops import AscendCOp, CaptureResult, KernelType, OpType, register

from ._payload import has_kernels_or_warn


@register("mk_ascendc", op_type=OpType.register("KDA_CONV_RECURRENT_ONORM_DIRECT"), kernel_type=KernelType.AscendC_VEC)
class KdaConvRecurrentOnormDirectOp(AscendCOp):
    """Read committed state while keeping the original two aliased writes."""

    kernel = "kda_conv_recurrent_onorm_direct"
    schema = (
        "kda_conv_recurrent_onorm_direct(Tensor qkv, Tensor beta, Tensor gate, Tensor g, Tensor weight, "
        "Tensor norm, Tensor a_log, Tensor bias, Tensor slots, Tensor accepted, Tensor bounds, Tensor indices, "
        "Tensor invalid, Tensor(a) conv, Tensor(b) state, Tensor temporal, Tensor source_slots, int phase=0) "
        "-> (Tensor, Tensor(a), Tensor(b))"
    )

    def capture(self, qkv, beta, gate, g, weight, norm, a_log, bias, slots, accepted, bounds,
                indices, invalid, conv, state, temporal, source_slots, phase=0) -> CaptureResult:
        inputs = (qkv, beta, gate, g, weight, norm, a_log, bias, slots, accepted, bounds,
                  indices, invalid, conv, state, temporal, source_slots)
        if type(phase) is not int or phase not in (0, 1, 2) or not _supported(inputs):
            raise ValueError("kda_conv_recurrent_onorm_direct capture arguments do not match contract")
        # BladeRT excludes output IDs when creating graph roots. As in its
        # native tiled ops, detach gives each write a new graph ID while
        # preserving the input's storage, layer offset and external address.
        return CaptureResult(
            inputs=list(inputs),
            outputs=[torch.empty(gate.shape, dtype=gate.dtype, device=gate.device), conv.detach(), state.detach()],
            options={"attrs": {"beta_fp32": int(beta.dtype == torch.float32), "phase": phase}},
        )

    def eager(self, *args):
        raise NotImplementedError("kda_conv_recurrent_onorm_direct is capture-only")


def kda_direct_payload_available():
    return has_kernels_or_warn(
        KdaConvRecurrentOnormDirectOp.kernel,
        message="[sgl_npu_mega] kda_conv_recurrent_onorm_direct payload missing, declining Verify capture",
    )


def _supported(inputs):
    qkv, beta, gate, g, weight, norm, a_log, bias, slots, accepted, bounds, indices, invalid, conv, state, temporal, source_slots = inputs
    tokens, batch = qkv.shape[0], slots.numel()
    if batch < 1 or tokens % batch or not 2 <= (width := tokens // batch) <= 8:
        return False
    bf, fp, i32 = torch.bfloat16, torch.float32, torch.int32
    fused = qkv.shape == (tokens, 3336) and beta is qkv
    qkv_shape = (tokens, 3336) if fused else (tokens, 3072)
    beta_shape = (tokens, 3336) if fused else (tokens, 8)
    specs = (
        (qkv, bf, qkv_shape), (beta, bf if fused else beta.dtype, beta_shape),
        (gate, bf, (tokens, 8, 128)), (g, bf, (tokens, 8, 128)),
        (weight, bf, (4, 3072)), (norm, bf, (128,)), (a_log, fp, (8,)), (bias, fp, (1024,)),
        (slots, torch.int64, (batch,)), (accepted, i32, (batch,)), (bounds, i32, (batch + 1,)),
        (indices, i32, (tokens,)), (invalid, torch.bool, (batch,)),
        (conv, bf, (conv.shape[0], width + 2, 3072)), (state, fp, (state.shape[0], 8, 128, 128)),
        (temporal, fp, (conv.shape[0], 8, 128, 128)), (source_slots, torch.int64, (batch,)),
    )
    return beta.dtype in (bf, fp) and state.shape[0] >= tokens and conv.shape[0] > 0 and all(
        isinstance(x, torch.Tensor) and x.device == qkv.device and x.dtype == dtype and x.shape == shape and x.is_contiguous()
        for x, dtype, shape in specs
    )


def prepare_kda_inputs(capture, qkv, beta, gate, g, *params, source):
    if capture is None or qkv.device.type != "npu":
        return None
    tokens = qkv.shape[0]
    fused = qkv.ndim == 2 and qkv.shape == (tokens, 3336) and beta is qkv
    beta_ok = fused or (beta.is_contiguous() and beta.numel() == tokens * 8)
    if not beta_ok or not all(x.is_contiguous() and x.numel() == tokens * 1024 for x in (gate, g)):
        return None
    if not isinstance(source, tuple) or len(source) != 2:
        return None
    beta_arg = qkv if fused else beta.view(tokens, 8)
    inputs = (qkv, beta_arg, gate.view(tokens, 8, 128), g.view(tokens, 8, 128), *params, *source)
    if not _supported(inputs):
        return None
    return inputs
