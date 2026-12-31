#include "pk_kernel.h"
#include "../../../common/mx_quant.h"

using namespace MxQuant;

namespace {
struct RmsDualMxArgs {
    float eps;
    uint32_t rows;
    uint32_t tilesPerRow;
};
}

extern "C" __attribute__((noinline)) __aicore__ void rms_dual_mx_quant_impl_v2(
    __gm__ const uint64_t *ios, __gm__ const uint8_t *args, uint16_t lane, uint16_t lanes)
{
    if (!args || lanes == 0 || lane >= lanes) {
        return;
    }
    const auto *tiling = reinterpret_cast<__gm__ const RmsDualMxArgs *>(args);
    const float eps = tiling->eps;
    const uint32_t rows = tiling->rows;
    const uint32_t tilesPerRow = tiling->tilesPerRow;
    if (rows == 0 || (tilesPerRow != 1 && tilesPerRow != 2 && tilesPerRow != 4 && tilesPerRow != 8)) {
        return;
    }
    const uint32_t totalTiles = rows * tilesPerRow;
    const uint32_t begin = totalTiles * lane / lanes;
    const uint32_t end = totalTiles * (lane + 1) / lanes;
    if (begin >= end) {
        return;
    }
    const uint16_t width = static_cast<uint16_t>(4096 / tilesPerRow);
    const uint16_t chunks = width / 256;
    GlobalTensor<BF> input, gamma, output;
    GlobalTensor<uint8_t> shared, sharedScale, routed, routedScale;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ BF *>(ios[0]));
    gamma.SetGlobalBuffer(reinterpret_cast<__gm__ BF *>(ios[1]));
    output.SetGlobalBuffer(reinterpret_cast<__gm__ BF *>(ios[2]));
    shared.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(ios[3]));
    sharedScale.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(ios[4]));
    routed.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(ios[5]));
    routedScale.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(ios[6]));
    // Supports tilesPerRow in {1, 2, 4, 8} (full-row single-core mode for large batches eliminates 4x redundant reductions/reads); total UB 34048 bytes (~33.3 KiB).
    LocalTensor<BF> x(TPosition::VECCALC, 0, 4096);
    LocalTensor<BF> weight(TPosition::VECCALC, 8192, 4096);
    LocalTensor<BF> norm(TPosition::VECCALC, 16384, 4096);
    LocalTensor<float> partial(TPosition::VECCALC, 24576, 64);
    LocalTensor<uint8_t> q0(TPosition::VECCALC, 24832, 4096);
    LocalTensor<uint8_t> q1(TPosition::VECCALC, 28928, 4096);
    LocalTensor<uint8_t> s0(TPosition::VECCALC, 33024, 512);
    LocalTensor<uint8_t> s1(TPosition::VECCALC, 33536, 512);
    const int64_t previous = EnableMxSaturation();
    const DataCopyExtParams records{chunks, 8, 0, 0, 0};
    uint32_t prevRow = 0xffffffffu;
    uint32_t prevCol = 0xffffffffu;
    for (uint32_t tile = begin; tile < end; ++tile) {
        if (tile != begin) {
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
        const uint32_t row = tile / tilesPerRow;
        const uint32_t col = (tile % tilesPerRow) * width;
        const uint32_t offset = row * 4096 + col;
        if (row != prevRow) {
            DataCopy(x, input[row * 4096], 4096);
            prevRow = row;
        }
        if (col != prevCol) {
            DataCopy(weight, gamma[col], width);
            prevCol = col;
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Normalize<4096>(reinterpret_cast<__ubuf__ BF *>(x.GetPhyAddr()),
                        reinterpret_cast<__ubuf__ BF *>(weight.GetPhyAddr()),
                        reinterpret_cast<__ubuf__ float *>(partial.GetPhyAddr()),
                        reinterpret_cast<__ubuf__ BF *>(norm.GetPhyAddr()),
                        col, width / 64, eps);
        // Both quantization paths and gating must share the same rounded BF16 values.
        PipeBarrier<PIPE_V>();
        Dual(reinterpret_cast<__ubuf__ BF *>(norm.GetPhyAddr()),
             reinterpret_cast<__ubuf__ uint8_t *>(q0.GetPhyAddr()),
             reinterpret_cast<__ubuf__ uint8_t *>(s0.GetPhyAddr()),
             reinterpret_cast<__ubuf__ uint8_t *>(q1.GetPhyAddr()),
             reinterpret_cast<__ubuf__ uint8_t *>(s1.GetPhyAddr()), chunks);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(output[offset], norm, width);
        DataCopy(shared[offset], q0, width);
        DataCopyPad(sharedScale[offset / 32], s0, records);
        DataCopy(routed[offset], q1, width);
        DataCopyPad(routedScale[offset / 32], s1, records);
    }
    PipeBarrier<PIPE_ALL>();
    RestoreMxOverflow(previous);
}

extern "C" __global__ __aicore__ void rms_dual_mx_quant()
{
    rms_dual_mx_quant_impl_v2(nullptr, nullptr, 0, 0);
}
