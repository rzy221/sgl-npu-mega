#include "pk_kernel.h"
#include "kernel_operator.h"
#include <type_traits>
#include "../op_host/kda_conv_recurrent_onorm_tiling.h"
// dav-c310 has 64 FP32 lanes. Even/odd pairs keep the CANN V-first reduction
// order (even product, odd FMA, then one reduction over 64 lanes).
namespace mk::operators::kda {
using namespace AscendC;
using namespace AscendC::MicroAPI;
using BF = bfloat16_t;
using F = RegTensor<float>;
constexpr uint32_t D = 128;
constexpr uint32_t W = 8;
constexpr CastTrait EVEN = {RegLayout::ZERO, SatMode::SAT, MaskMergeMode::ZEROING, RoundMode::CAST_NONE};
constexpr CastTrait ODD = {RegLayout::ONE, SatMode::SAT, MaskMergeMode::ZEROING, RoundMode::CAST_NONE};
constexpr CastTrait PACK_ODD = {RegLayout::ONE, SatMode::NO_SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr CastTrait PACK_EVEN = {RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::MERGING, RoundMode::CAST_RINT};

__simd_callee__ inline void LoadBF(F &a, F &b, __ubuf__ BF *src, MaskReg &full)
{
    RegTensor<BF> data;
    LoadAlign(data, src);
    Cast<float, BF, EVEN>(a, data, full);
    Cast<float, BF, ODD>(b, data, full);
}

__simd_callee__ inline void SaveBF(__ubuf__ BF *dst, F &a, F &b, MaskReg &mask, MaskReg &full)
{
    RegTensor<BF> data;
    Cast<BF, float, PACK_ODD>(data, b, mask);
    Cast<BF, float, PACK_EVEN>(data, a, mask);
    StoreAlign(dst, data, full);
}

__simd_callee__ inline void Logistic(F &y, F &x, MaskReg &mask)
{
    F one;
    Muls(y, x, -1.0f, mask);
    Exp(y, y, mask);
    Adds(y, y, 1.0f, mask);
    Duplicate(one, 1.0f, mask);
    Div(y, one, y, mask);
}

__simd_vf__ inline void Convolve(__ubuf__ BF *raw, __ubuf__ BF *weights, __ubuf__ BF *out, uint16_t width)
{
    MaskReg mask = CreateMask<float, MaskPattern::ALL>();
    MaskReg full = CreateMask<half, MaskPattern::ALL>();
    for (uint16_t plane = 0; plane < 3; ++plane) {
        for (uint16_t t = 0; t < width; ++t) {
            F a, b, x, y, u, v;
            Duplicate(a, 0.0f, mask);
            Duplicate(b, 0.0f, mask);
#pragma unroll 4
            for (uint16_t tap = 0; tap < 4; ++tap) {
                LoadBF(x, y, raw + (plane * (W + 3) + t + tap) * D, full);
                LoadBF(u, v, weights + (plane * 4 + tap) * D, full);
                MulAddDst(a, x, u, mask);
                MulAddDst(b, y, v, mask);
            }
            Logistic(x, a, mask);
            Logistic(y, b, mask);
            Mul(a, a, x, mask);
            Mul(b, b, y, mask);
            SaveBF(out + (plane * W + t) * D, a, b, mask, full);
        }
    }
}

__simd_callee__ inline void Dot(F &out, F &a, F &b, F &x, F &y, MaskReg &mask)
{
    F sum;
    Mul(sum, a, x, mask);
    MulAddDst(sum, b, y, mask);
    ReduceSum(out, sum, mask);
}

template <bool RMS>
__simd_callee__ inline void Normalize(F &a, F &b, MaskReg &mask)
{
    F norm, one;
    MaskReg first = CreateMask<float, MaskPattern::VL1>();
    Dot(norm, a, b, a, b, mask);
    if constexpr (RMS) {
        Muls(norm, norm, 1.0f / D, first);
    }
    // Native KDA Verify uses rsqrt(sum(x*x) + 1e-12) for 128-wide Q/K.
    // The output gate uses the checkpoint RMS epsilon on the mean square.
    Adds(norm, norm, RMS ? 1.0e-5f : 1.0e-12f, first);
    Sqrt(norm, norm, first);
    Duplicate(one, 1.0f, mask);
    Div(norm, one, norm, first);
    Duplicate(norm, norm, mask);
    Mul(a, a, norm, mask);
    Mul(b, b, norm, mask);
}

__simd_callee__ inline void Decay(F &gate, F &bias, F &expA, MaskReg &mask)
{
    Add(gate, gate, bias, mask);
    Mul(gate, gate, expA, mask);
    Logistic(gate, gate, mask);
    Muls(gate, gate, -5.0f, mask);
    Exp(gate, gate, mask);
}

template <typename Beta>
__simd_callee__ inline void PrepareStepInputs(
    __ubuf__ BF *qkv, __ubuf__ BF *gate, __ubuf__ Beta *betaIn, __ubuf__ float *bias, float aLog,
    F &q0, F &q1, F &k0, F &k1, F &d0, F &d1, F &beta, MaskReg &mask, MaskReg &full)
{
    F b0, b1, expA;
    LoadBF(q0, q1, qkv, full);
    LoadBF(k0, k1, qkv + W * D, full);
    Normalize<false>(q0, q1, mask);
    Normalize<false>(k0, k1, mask);
    Muls(q0, q0, 0.08838834764831845f, mask);
    Muls(q1, q1, 0.08838834764831845f, mask);
    LoadBF(d0, d1, gate, full);
    LoadAlign<float, LoadDist::DIST_DINTLV_B32>(b0, b1, bias);
    Duplicate(expA, aLog, mask);
    Exp(expA, expA, mask);
    Decay(d0, b0, expA, mask);
    Decay(d1, b1, expA, mask);
    if constexpr (std::is_same<Beta, float>::value) {
        LoadAlign<float, LoadDist::DIST_BRC_B32>(beta, betaIn);
    } else {
        RegTensor<BF> packed;
        // Outer caller has selected the current row/head address; scalar and batched transfers share the same broadcast, cast, and op order.
        LoadAlign<BF, LoadDist::DIST_BRC_B16>(packed, betaIn);
        Cast<float, BF, EVEN>(beta, packed, full);
    }
    Logistic(beta, beta, mask);
}

template <typename Beta, uint16_t VRows = D>
__simd_vf__ inline void Step(__ubuf__ float *dst, __ubuf__ float *src, __ubuf__ BF *qkv,
                             __ubuf__ BF *gate, __ubuf__ Beta *betaIn, __ubuf__ float *bias,
                             float aLog, __ubuf__ BF *out, uint16_t vStart = 0)
{
    MaskReg mask = CreateMask<float, MaskPattern::ALL>();
    MaskReg full = CreateMask<half, MaskPattern::ALL>();
    MaskReg first = CreateMask<float, MaskPattern::VL1>();
    F q0, q1, k0, k1, d0, d1, beta;
    PrepareStepInputs<Beta>(qkv, gate, betaIn, bias, aLog, q0, q1, k0, k1, d0, d1, beta, mask, full);

    // Each V row is independent. Keep it live across prediction and update
    // instead of rereading the source bank or materializing residuals in UB.
    // Match native kda_target_verify FP32 multiplication associativity:
    // state *= decay, pred = dot(state, k), delta = (v - pred) * beta, state += delta * k.
    UnalignRegForStore store;
    __ubuf__ BF *cursor = out;
#pragma unroll 1
    for (uint16_t r = 0; r < VRows; ++r) {
        F s0, s1, prediction, value, result;
        RegTensor<BF> packed;
        LoadAlign<float, LoadDist::DIST_DINTLV_B32>(s0, s1, src + r * D);
        Mul(s0, s0, d0, mask);
        Mul(s1, s1, d1, mask);
        Dot(prediction, s0, s1, k0, k1, mask);
        LoadAlign<BF, LoadDist::DIST_BRC_B16>(packed, qkv + 2 * W * D + vStart + r);
        Cast<float, BF, EVEN>(value, packed, full);
        Duplicate(prediction, prediction, mask);
        Sub(value, value, prediction, mask);
        Mul(value, value, beta, mask);
        MulAddDst(s0, value, k0, mask);
        MulAddDst(s1, value, k1, mask);
        StoreAlign<float, StoreDist::DIST_INTLV_B32>(dst + r * D, s0, s1, mask);
        Dot(result, s0, s1, q0, q1, mask);
        Cast<BF, float, PACK_EVEN>(packed, result, first);
        StoreUnAlign(cursor, packed, store, 1);
    }
    StoreUnAlignPost(cursor, store, 0);
}

__simd_vf__ inline void GatedNorm(__ubuf__ BF *out, __ubuf__ BF *g, __ubuf__ BF *norm, uint16_t width)
{
    MaskReg mask = CreateMask<float, MaskPattern::ALL>();
    MaskReg full = CreateMask<half, MaskPattern::ALL>();
    F w0, w1;
    LoadBF(w0, w1, norm, full);
    for (uint16_t t = 0; t < width; ++t) {
        F a, b, x, y;
        LoadBF(a, b, out + t * D, full);
        LoadBF(x, y, g + t * D, full);
        Normalize<true>(a, b, mask);
        Logistic(x, x, mask);
        Logistic(y, y, mask);
        Mul(a, a, w0, mask);
        Mul(b, b, w1, mask);
        Mul(a, a, x, mask);
        Mul(b, b, y, mask);
        SaveBF(out + t * D, a, b, mask, full);
    }
}
}  // namespace mk::operators::kda

namespace mk::operators::kda {
constexpr uint32_t HEADS = 8;
constexpr uint32_t PLANE = HEADS * D;
constexpr uint32_t CHANNELS = 3 * PLANE;
constexpr uint32_t MATRIX = D * D;
constexpr uint32_t ROW = D * sizeof(BF);

// Explicit UB byte offsets, all 256-byte aligned. No TPipe allocations.
constexpr uint32_t RAW = 2 * MATRIX * sizeof(float);      // 131072: two FP32 state banks
constexpr uint32_t WEIGHTS = RAW + 3 * (W + 3) * ROW;     // 139520: raw history + input
constexpr uint32_t QKV = WEIGHTS + 3 * 4 * ROW;           // 142592: four taps
constexpr uint32_t GATE = QKV + 3 * W * ROW;              // 148736: BF16 convolution
constexpr uint32_t G = GATE + W * ROW;                    // 150784: decay input
constexpr uint32_t OUT = G + W * ROW;                     // 152832: output gate
constexpr uint32_t NORM = OUT + W * ROW;                  // 154880: recurrence / norm output
constexpr uint32_t BIAS = NORM + ROW;                     // 155136: RMS weight
constexpr uint32_t BETA = BIAS + D * sizeof(float);       // 155648: dt_bias
constexpr uint32_t UB_BYTES = BETA + W * HEADS * sizeof(float);
constexpr uint32_t NEXT_BANK = (UB_BYTES + 255u) & ~255u;  // 155904: 256B-aligned 3rd 64 KiB prefetch bank
constexpr uint32_t UB_TOTAL_BYTES = NEXT_BANK + MATRIX * sizeof(float);
static_assert(UB_BYTES == 155904 && UB_TOTAL_BYTES == 221440 && UB_TOTAL_BYTES <= 224 * 1024, "KDA UB budget");

template <typename T>
__aicore__ inline GlobalTensor<T> Global(__gm__ const uint64_t *args, uint32_t index)
{
    GlobalTensor<T> tensor;
    tensor.SetGlobalBuffer((__gm__ T *)args[index]);
    return tensor;
}

template <typename T>
__aicore__ inline LocalTensor<T> Local(uint32_t offset, uint32_t count)
{
    return LocalTensor<T>(TPosition::VECCALC, offset, count);
}

template <typename T>
__aicore__ inline __ubuf__ T *Ptr(LocalTensor<T> x)
{
    return (__ubuf__ T *)x.GetPhyAddr();
}

__aicore__ inline DataCopyParams Rows(uint16_t count, uint32_t stride, bool store)
{
    const uint16_t gap = (stride - D) * sizeof(BF) / 32;
    return DataCopyParams{count, ROW / 32, uint16_t(store ? 0 : gap), uint16_t(store ? gap : 0)};
}

__aicore__ inline bool DecodeTaskInitial(
    uint32_t t, uint32_t width, const __gm__ KdaChainTiling *tiling, uint32_t temporalSlots,
    const GlobalTensor<int64_t> &slots, const GlobalTensor<uint8_t> &invalid,
    const GlobalTensor<int32_t> &bounds, const GlobalTensor<int32_t> &indices,
    const GlobalTensor<int64_t> &sourceSlots,
    uint64_t &initOff, uint32_t &outB, uint32_t &outH,
    uint32_t &outToken, int64_t &outSlot, uint64_t *outOffsets)
{
    outB = t / HEADS;
    outH = t % HEADS;
    outToken = outB * width;
    outSlot = slots.GetValue(outB);
    bool ok = !invalid.GetValue(outB) && outSlot >= 0 && outSlot < tiling->convSlots &&
              bounds.GetValue(outB) == int32_t(outToken) && bounds.GetValue(outB + 1) == int32_t(outToken + width);
    for (uint32_t s = 0; ok && s < width; ++s) {
        const uint32_t index = indices.GetValue(outToken + s);
        ok = index < tiling->stateSlots;
        if (outOffsets != nullptr) {
            outOffsets[s] = (uint64_t(index) * HEADS + outH) * MATRIX;
        }
    }
    initOff = 0;
    if (ok) {
        const int64_t source = sourceSlots.GetValue(outB);
        ok = source >= 0 && source < temporalSlots;
        if (ok) {
            initOff = (uint64_t(source) * HEADS + outH) * MATRIX;
        }
    }
    return ok;
}

// Phase one reads the original convolution history from four lanes per head.
// Only phase two may commit it, after the graph dependency on all partials.
__aicore__ inline void Split(__gm__ const uint64_t *args, const __gm__ KdaChainDirectTiling *tiling, uint16_t lane)
{
    constexpr uint32_t V = D / 4, S = 3336;
    const uint32_t N = tiling->chain.width;
    const uint16_t n16 = static_cast<uint16_t>(N);
    const bool finish = tiling->phase == 2;
    const uint32_t head = finish ? lane : lane / 4;
    const uint32_t v = finish ? 0 : lane % 4 * V;
    const uint32_t base = head * D;
    auto out = Local<BF>(OUT, W * D);
    auto normed = Global<BF>(args, 17);
    auto x = Global<BF>(args, 0);
    auto raw = Local<BF>(RAW, 3 * (W + 3) * D);
    auto weights = Local<BF>(WEIGHTS, 12 * D);
    uint32_t b, h, token;
    int64_t slot;
    uint64_t initialOffset, offsets[W];
    const bool valid = DecodeTaskInitial(head, N, &tiling->chain, tiling->temporalSlots, Global<int64_t>(args, 8),
        Global<uint8_t>(args, 12), Global<int32_t>(args, 10), Global<int32_t>(args, 11), Global<int64_t>(args, 16),
        initialOffset, b, h, token, slot, offsets);
    if (!valid) {
        Duplicate(out.ReinterpretCast<uint16_t>(), uint16_t(0), N * D);
    } else {
        auto conv = Global<BF>(args, 13);
        auto gateIn = Global<BF>(args, 2);
        auto banks = Local<float>(0, 2 * V * D);
        const int32_t count = Global<int32_t>(args, 9).GetValue(0);
        const uint32_t start = count <= 1 ? 0 : (count > N ? N - 1 : count - 1);
        const uint64_t history = uint64_t(slot) * (N + 2) * CHANNELS + base;
        if (!finish) {
            DataCopy(banks, Global<float>(args, 15)[initialOffset + v * D], V * D);
        }
        for (uint32_t p = 0; p < 3; ++p) {
            const uint32_t ch = p * PLANE + base, pos = p * (W + 3) * D;
            DataCopy(raw[pos], conv[history + start * CHANNELS + p * PLANE], Rows(3, CHANNELS, false));
            DataCopyPad(raw[pos + 3 * D], x[ch], DataCopyExtParams{n16, ROW, (S - D) * 2, 0, 0},
                        DataCopyPadExtParams<BF>{false, 0, 0, 0});
            if (!finish) {
                DataCopy(weights[p * 4 * D], Global<BF>(args, 4)[ch], Rows(4, CHANNELS, false));
            }
        }
        if (finish) {
            auto g = Local<BF>(G, W * D);
            auto norm = Local<BF>(NORM, D);
            SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            DataCopy(out, gateIn[base], Rows(N, PLANE, false));
            DataCopy(g, Global<BF>(args, 3)[base], Rows(N, PLANE, false));
            DataCopy(norm, Global<BF>(args, 5), D);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            for (uint32_t p = 0; p < 3; ++p) {
                DataCopy(Global<BF>(args, 18)[history + p * PLANE], raw[(p * (W + 3) + 1) * D], Rows(N + 2, CHANNELS, true));
            }
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            GatedNorm(Ptr(out), Ptr(g), Ptr(norm), N);
        } else {
            auto qkv = Local<BF>(QKV, 3 * W * D);
            auto gate = Local<BF>(GATE, W * D);
            auto bias = Local<float>(BIAS, D);
            auto beta = Local<BF>(BETA, N * 16);
            auto stateRef = Global<float>(args, 19);
            DataCopy(gate, gateIn[base], Rows(N, PLANE, false));
            DataCopy(bias, Global<float>(args, 7)[base], D);
            DataCopyPad(beta, x[CHANNELS], DataCopyExtParams{n16, 32, (S - 16) * 2, 0, 0},
                        DataCopyPadExtParams<BF>{false, 0, 0, 0});
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            const float logA = Global<float>(args, 6).GetValue(head);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Convolve(Ptr(raw), Ptr(weights), Ptr(qkv), N);
            for (uint32_t t = 0; t < N; ++t) {
                const uint32_t src = (t & 1u) * V * D, dst = V * D - src;
                const auto flag = dst ? EVENT_ID1 : EVENT_ID0;
                if (t >= 2) {
                    WaitFlag<HardEvent::MTE3_V>(flag);
                }
                PipeBarrier<PIPE_V>();
                Step<BF, V>(Ptr(banks[dst]), Ptr(banks[src]), Ptr(qkv[t * D]), Ptr(gate[t * D]),
                            Ptr(beta[t * 16 + head]), Ptr(bias), logA, Ptr(out[t * V]), v);
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                DataCopy(stateRef[offsets[t] + v * D], banks[dst], V * D);
                SetFlag<HardEvent::MTE3_V>(flag);
            }
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
        }
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    if (finish) {
        DataCopy(normed[base], out, Rows(N, PLANE, true));
    } else {
        DataCopy(normed[base + v], out, DataCopyParams{n16, V / 16, 0, (PLANE - V) / 16});
    }
    PipeBarrier<PIPE_ALL>();
}

template <typename Beta>
__aicore__ inline void Run(__gm__ const uint64_t *args, const __gm__ KdaChainTiling *tiling,
                           uint16_t lane, uint16_t lanes, uint32_t temporalSlots)
{
    const uint32_t width = tiling->width;
    const uint32_t qkvStride = tiling->qkvStride ? tiling->qkvStride : CHANNELS;
    const DataCopyExtParams fusedQkvCopy{
        static_cast<uint16_t>(width), ROW,
        static_cast<uint32_t>((qkvStride - D) * sizeof(BF)), 0, 0};
    const DataCopyPadExtParams<BF> fusedQkvPad{false, 0, 0, 0};
    auto x = Global<BF>(args, 0);
    auto betaIn = Global<Beta>(args, 1);
    auto gateIn = Global<BF>(args, 2);
    auto gIn = Global<BF>(args, 3);
    auto taps = Global<BF>(args, 4);
    auto normIn = Global<BF>(args, 5);
    auto aLog = Global<float>(args, 6);
    auto dtBias = Global<float>(args, 7);
    auto slots = Global<int64_t>(args, 8);
    auto accepted = Global<int32_t>(args, 9);
    auto bounds = Global<int32_t>(args, 10);
    auto indices = Global<int32_t>(args, 11);
    auto invalid = Global<uint8_t>(args, 12);
    auto conv = Global<BF>(args, 13);
    auto initial = Global<float>(args, 15);
    auto sourceSlots = Global<int64_t>(args, 16);
    constexpr uint32_t output = 17;
    auto normed = Global<BF>(args, output);
    auto convRef = Global<BF>(args, output + 1);
    auto stateRef = Global<float>(args, output + 2);

    auto banks = Local<float>(0, 2 * MATRIX);
    auto raw = Local<BF>(RAW, 3 * (W + 3) * D);
    auto weights = Local<BF>(WEIGHTS, 12 * D);
    auto qkv = Local<BF>(QKV, 3 * W * D);
    auto gate = Local<BF>(GATE, W * D);
    auto g = Local<BF>(G, W * D);
    auto out = Local<BF>(OUT, W * D);
    auto norm = Local<BF>(NORM, D);
    auto bias = Local<float>(BIAS, D);
    auto beta = Local<Beta>(BETA, W * HEADS);
    auto nextBank = Local<float>(NEXT_BANK, MATRIX);

    const uint32_t totalTasks = tiling->batch * HEADS;
    bool bankPending[2] = {false, false};
    bool outPending = false;
    bool workPending = false;
    bool hasPrefetched = false;

    for (uint32_t task = lane; task < totalTasks; task += lanes) {
        uint32_t b = 0, h = 0, token = 0;
        int64_t slot = -1;
        uint64_t initialOffset = 0;
        uint64_t offsets[W];
        const bool valid = DecodeTaskInitial(
            task, width, tiling, temporalSlots, slots, invalid, bounds, indices, sourceSlots,
            initialOffset, b, h, token, slot, offsets);
        const uint64_t base = uint64_t(token) * PLANE + h * D;
        const bool usePrefetched = hasPrefetched;
        hasPrefetched = false;

        if (valid) {
            // Wait for previous wave's raw/gate/g/norm/bias/beta loads and convRef stores (no need to wait for stateRef/normed).
            if (workPending) {
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
                WaitFlag<HardEvent::V_S>(EVENT_ID3);
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
                workPending = false;
            }
            const int32_t count = accepted.GetValue(b);
            const uint32_t start = count <= 1 ? 0 : (uint32_t(count) > width ? width - 1 : count - 1);
            const uint64_t history = uint64_t(slot) * (width + 2) * CHANNELS + h * D;
            // First wave loads initial state from GM into bank0; subsequent waves use async-prefetched nextBank directly.
            if (!usePrefetched) {
                if (bankPending[0]) {
                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                    bankPending[0] = false;
                    PipeBarrier<PIPE_ALL>();
                }
                DataCopy(banks, initial[initialOffset], MATRIX);
            }
            for (uint32_t p = 0; p < 3; ++p) {
                const uint32_t ch = p * PLANE + h * D, pos = p * (W + 3) * D;
                DataCopy(raw[pos], conv[history + start * CHANNELS + p * PLANE], Rows(3, CHANNELS, false));
                if (qkvStride == CHANNELS) {
                    DataCopy(raw[pos + 3 * D], x[token * CHANNELS + ch], Rows(width, CHANNELS, false));
                } else {
                    DataCopyPad(raw[pos + 3 * D], x[token * qkvStride + ch], fusedQkvCopy, fusedQkvPad);
                }
                DataCopy(weights[p * 4 * D], taps[ch], Rows(4, CHANNELS, false));
            }
            DataCopy(gate, gateIn[base], Rows(width, PLANE, false));
            DataCopy(g, gIn[base], Rows(width, PLANE, false));
            DataCopy(norm, normIn, D);
            DataCopy(bias, dtBias[h * D], D);
            // Load only this head's width beta scalars so odd widths with BF16 beta avoid 32B DMA alignment limits.
            if (qkvStride > CHANNELS) {
                for (uint32_t t = 0; t < width; ++t) {
                    if constexpr (std::is_same_v<Beta, BF>) {
                        beta.SetValue(t * HEADS + h, x.GetValue((token + t) * qkvStride + CHANNELS + h));
                    } else {
                        beta.SetValue(t * HEADS + h, betaIn.GetValue((token + t) * HEADS + h));
                    }
                }
            } else {
                for (uint32_t t = 0; t < width; ++t) {
                    beta.SetValue(t * HEADS + h, betaIn.GetValue((token + t) * HEADS + h));
                }
            }
            SetFlag<HardEvent::S_V>(EVENT_ID0);
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            for (uint32_t p = 0; p < 3; ++p) {
                // Discard row zero, keep two old rows and append raw BF16 projections.
                DataCopy(convRef[history + p * PLANE], raw[(p * (W + 3) + 1) * D], Rows(width + 2, CHANNELS, true));
            }
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Convolve(Ptr(raw), Ptr(weights), Ptr(qkv), width);
            const float logA = aLog.GetValue(h);
            if (outPending) {
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
                outPending = false;
            }
            for (uint32_t t = 0; t < width; ++t) {
                const uint32_t srcIdx = t & 1u;
                const uint32_t dstIdx = 1u - srcIdx;
                if (t == 0 && usePrefetched) {
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
                }
                if (bankPending[dstIdx]) {
                    WaitFlag<HardEvent::MTE3_V>(dstIdx ? EVENT_ID1 : EVENT_ID0);
                    bankPending[dstIdx] = false;
                }
                PipeBarrier<PIPE_V>();
                __ubuf__ float *srcPtr = (t == 0 && usePrefetched) ? Ptr(nextBank) : Ptr(banks[srcIdx * MATRIX]);
                Step<Beta>(Ptr(banks[dstIdx * MATRIX]), srcPtr, Ptr(qkv[t * D]), Ptr(gate[t * D]),
                           Ptr(beta[t * HEADS + h]), Ptr(bias), logA, Ptr(out[t * D]));
                if (t == 0 && task + lanes < totalTasks) {
                    // Once t=0 consumes nextBank (if used), start async prefetch of the next wave's 64 KiB initial state;
                    // t=1..width-1 and GatedNorm compute fully hide HBM latency for any wave count.
                    uint32_t nb = 0, nh = 0, ntok = 0;
                    int64_t nslot = -1;
                    uint64_t nInitOff = 0;
                    if (DecodeTaskInitial(
                            task + lanes, width, tiling, temporalSlots, slots, invalid, bounds, indices, sourceSlots,
                            nInitOff, nb, nh, ntok, nslot, nullptr)) {
                        if (usePrefetched) {
                            SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
                            WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
                        }
                        DataCopy(nextBank, initial[nInitOff], MATRIX);
                        SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
                        hasPrefetched = true;
                    }
                }
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                DataCopy(stateRef[offsets[t]], banks[dstIdx * MATRIX], MATRIX);
                SetFlag<HardEvent::MTE3_V>(dstIdx ? EVENT_ID1 : EVENT_ID0);
                bankPending[dstIdx] = true;
            }
            PipeBarrier<PIPE_V>();
            GatedNorm(Ptr(out), Ptr(g), Ptr(norm), width);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID3);
            SetFlag<HardEvent::V_S>(EVENT_ID3);
            workPending = true;
        } else {
            if (usePrefetched) {
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
            }
            if (outPending) {
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
                outPending = false;
            }
            Duplicate(out.ReinterpretCast<uint16_t>(), uint16_t(0), width * D);
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(normed[base], out, Rows(width, PLANE, true));
        SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
        outPending = true;
    }

    // Drain all pending events and final MTE3 writebacks before kernel exit.
    if (hasPrefetched) {
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
    }
    if (workPending) {
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
        WaitFlag<HardEvent::V_S>(EVENT_ID3);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
    }
    if (bankPending[0]) {
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }
    if (bankPending[1]) {
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
    }
    if (outPending) {
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
    }
    PipeBarrier<PIPE_ALL>();
}

}  // namespace mk::operators::kda

extern "C" __attribute__((noinline)) __aicore__ void kda_conv_recurrent_onorm_direct_impl_v2(
    __gm__ const uint64_t *ios, __gm__ const uint8_t *args, uint16_t tId, uint16_t tCnt)
{
    if (args == nullptr || tId >= tCnt) {
        return;
    }
    const auto *tiling = (const __gm__ mk::operators::KdaChainDirectTiling *)args;
    if (tiling->phase != 0) {
        mk::operators::kda::Split(ios, tiling, tId);
    } else if (tiling->chain.betaFp32) {
        mk::operators::kda::Run<float>(ios, &tiling->chain, tId, tCnt, tiling->temporalSlots);
    } else {
        mk::operators::kda::Run<bfloat16_t>(ios, &tiling->chain, tId, tCnt, tiling->temporalSlots);
    }
}

extern "C" __global__ __aicore__ void kda_conv_recurrent_onorm_direct()
{
    kda_conv_recurrent_onorm_direct_impl_v2(nullptr, nullptr, 0, 0);
}
