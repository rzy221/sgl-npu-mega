/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * MoeInitRouting Kernel - stable small-batch expert routing for static A5 capture.
 *
 * Given MX-quantized activations and their E8M0 scales, each route (token,
 * top-k slot) is written to the expert-sorted position determined by
 * ``expert_ids``. The kernel also emits the token-major inverse map consumed by
 * MoeFinalizeRouting and the per-expert token counts consumed by GroupedMatmul.
 */
#ifndef MOE_INIT_ROUTING_H
#define MOE_INIT_ROUTING_H

#include "kernel_operator.h"
#include "../op_host/moe_init_routing_tiling.h"

using namespace AscendC;
using namespace mk::operators;

class KernelMoeInitRoutingBase {
protected:
    __aicore__ inline static uint32_t AlignUp(uint32_t value)
    {
        return (value + kMoeInitRoutingDmaAlign - 1u) & ~(kMoeInitRoutingDmaAlign - 1u);
    }

    __aicore__ inline static uint32_t Align256(uint32_t value) { return (value + 255u) & ~255u; }

    __aicore__ inline static void AwaitKeys()
    {
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    }

    __aicore__ inline static void AwaitScalarStores()
    {
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    }

    __aicore__ inline static void ZeroUb(LocalTensor<uint8_t> act, LocalTensor<uint8_t> scl,
                                         uint32_t w, uint32_t sb)
    {
        PipeBarrier<PIPE_ALL>();
        auto* actPtr = reinterpret_cast<__ubuf__ uint8_t*>(act.GetPhyAddr());
        auto* sclPtr = reinterpret_cast<__ubuf__ uint8_t*>(scl.GetPhyAddr());
        for (uint32_t b = 0; b < w; ++b) actPtr[b] = 0;
        for (uint32_t b = 0; b < sb; ++b) sclPtr[b] = 0;
        AwaitScalarStores();
    }

    __aicore__ inline void InitCommon(
        GM_ADDR x, GM_ADDR scale, GM_ADDR expertIds,
        GM_ADDR expandedX, GM_ADDR expandedScale, GM_ADDR inverse, GM_ADDR counts,
        const __gm__ MoeInitRoutingTilingData* tiling, uint16_t tId, uint16_t tCnt)
    {
        rows = tiling->rows;
        width = tiling->width;
        topk = tiling->topk;
        experts = tiling->experts;
        routes = tiling->routes;
        scaleBytes = tiling->scaleBytes;
        groupTile = tiling->groupTile == 0 ? kMoeInitRoutingGroupTile : tiling->groupTile;
        blockIdx = tId;
        blockDim = tCnt == 0 ? 1 : tCnt;

        xGm.SetGlobalBuffer((__gm__ uint8_t*)x, rows * width);
        scaleGm.SetGlobalBuffer((__gm__ uint8_t*)scale, rows * scaleBytes);
        expertIdsGm.SetGlobalBuffer((__gm__ int32_t*)expertIds, routes);
        expandedXGm.SetGlobalBuffer((__gm__ uint8_t*)expandedX, routes * width);
        expandedScaleGm.SetGlobalBuffer((__gm__ uint8_t*)expandedScale, routes * scaleBytes);
        inverseGm.SetGlobalBuffer((__gm__ int32_t*)inverse, routes);
        countsGm.SetGlobalBuffer((__gm__ int64_t*)counts, experts);
    }

    TPipe pipe;
    TBuf<TPosition::VECCALC> keysBuf, activationBuf, scaleBuf, countBuf;
    GlobalTensor<uint8_t> xGm, scaleGm, expandedXGm, expandedScaleGm;
    GlobalTensor<int32_t> expertIdsGm, inverseGm;
    GlobalTensor<int64_t> countsGm;
    uint32_t rows, width, topk, experts, routes, scaleBytes, groupTile, blockIdx, blockDim;
};

class KernelMoeInitRouting : public KernelMoeInitRoutingBase {
public:
    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR scale, GM_ADDR expertIds,
        GM_ADDR expandedX, GM_ADDR expandedScale, GM_ADDR inverse, GM_ADDR counts,
        const __gm__ MoeInitRoutingTilingData* tiling, uint16_t tId, uint16_t tCnt)
    {
        InitCommon(x, scale, expertIds, expandedX, expandedScale, inverse, counts, tiling, tId, tCnt);
        pipe.InitBuffer(keysBuf, AlignUp(routes * sizeof(int32_t)));
        pipe.InitBuffer(activationBuf, AlignUp(width));
        pipe.InitBuffer(scaleBuf, AlignUp(scaleBytes));
        pipe.InitBuffer(inverseBuf, kMoeInitRoutingDmaAlign);
        pipe.InitBuffer(countBuf, AlignUp(groupTile * sizeof(int64_t)));
    }

    __aicore__ inline void Process();

private:
    TBuf<TPosition::VECCALC> inverseBuf;
};

__aicore__ inline void KernelMoeInitRouting::Process()
{
    if (routes == 0) {
        pipe.Destroy();
        return;
    }

    auto localKeys = keysBuf.Get<int32_t>();
    DataCopy(localKeys, expertIdsGm, routes);
    AwaitKeys();

    auto localInverse = inverseBuf.Get<int32_t>();
    auto localActivation = activationBuf.Get<uint8_t>();
    auto localScale = scaleBuf.Get<uint8_t>();

    // Direct ranking is quadratic in the route count, so run it on the AIV
    // lanes and keep every lane's keys resident in UB.
    for (uint32_t position = blockIdx; position < routes; position += blockDim) {
        const uint32_t token = position / topk;
        DataCopy(localActivation, xGm[token * width], width);
        DataCopy(localScale, scaleGm[token * scaleBytes], scaleBytes);

        const int32_t expert = localKeys.GetValue(position);
        const bool isValid = static_cast<uint32_t>(expert) < experts;
        int32_t row = 0;
        if (isValid) {
            for (uint32_t other = 0; other < routes; ++other) {
                const int32_t otherExpert = localKeys.GetValue(other);
                if (static_cast<uint32_t>(otherExpert) < experts) {
                    row += otherExpert < expert || (otherExpert == expert && other < position);
                }
            }
        } else {
            // Place invalid experts after all valid routes in [validCount, routes - 1],
            // satisfying aclnnMoeFinalizeRoutingV2(drop_pad_mode=2)'s [0, routes - 1] contract without colliding with valid routes.
            for (uint32_t other = 0; other < routes; ++other) {
                const int32_t otherExpert = localKeys.GetValue(other);
                const bool otherValid = static_cast<uint32_t>(otherExpert) < experts;
                row += otherValid || (!otherValid && other < position);
            }
        }
        localInverse.SetValue(0, row);
        AwaitScalarStores();
        DataCopyPad(inverseGm[position], localInverse, {1, sizeof(int32_t), 0, 0, 0});

        // Activation and scale are copied UB -> GM; wait for the inbound MTE2
        // copies before reusing the same buffers on the next slice.
        SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        if (row >= 0 && static_cast<uint32_t>(row) < routes) {
            if (!isValid) {
                // Deterministically zero-fill trailing expanded rows for invalid routes to avoid uninitialized data downstream (zero overhead on valid routes).
                ZeroUb(localActivation, localScale, width, scaleBytes);
            }
            DataCopy(expandedXGm[row * width], localActivation, width);
            DataCopy(expandedScaleGm[row * scaleBytes], localScale, scaleBytes);
        }
        PipeBarrier<PIPE_ALL>();
    }

    auto localCounts = countBuf.Get<int64_t>();
    const uint32_t lastExpert = experts - 1u;
    for (uint32_t first = blockIdx * groupTile; first < experts;
         first += blockDim * groupTile) {
        int64_t count0 = 0;
        int64_t count1 = 0;
        int64_t count2 = 0;
        int64_t count3 = 0;
        for (uint32_t position = 0; position < routes; ++position) {
            const int32_t expert = localKeys.GetValue(position);
            // Attribute zero-padded tail rows from invalid experts to the last expert so sum(counts)==routes satisfies GMM groupListType=1;
            // zero tail inputs produce zero GMM outputs and zero Finalize contribution (M3).
            const uint32_t mapped = (static_cast<uint32_t>(expert) < experts)
                                        ? static_cast<uint32_t>(expert)
                                        : lastExpert;
            count0 += mapped == first;
            count1 += mapped == (first + 1);
            count2 += mapped == (first + 2);
            count3 += mapped == (first + 3);
        }
        localCounts.SetValue(0, count0);
        localCounts.SetValue(1, count1);
        localCounts.SetValue(2, count2);
        localCounts.SetValue(3, count3);
        AwaitScalarStores();
        DataCopy(countsGm[first], localCounts, groupTile);
        PipeBarrier<PIPE_ALL>();
    }

    pipe.Destroy();
}

constexpr uint32_t kMoeSimdLanes = 64;
constexpr uint32_t kMoeSimdMaxQueries = 64;

__simd_vf__ inline void SimdComputeRanksAndCounts(
    __ubuf__ int32_t* keys,
    __ubuf__ int32_t* idx64,
    __ubuf__ int32_t* qPos,
    __ubuf__ int32_t* qExp,
    uint32_t numRankQ,
    uint32_t countBegin,
    uint32_t numCountQ,
    uint32_t routes,
    int32_t experts,
    __ubuf__ float* outBlocks)
{
    using namespace AscendC::MicroAPI;
    MaskReg full = CreateMask<int32_t, MaskPattern::ALL>();
    MaskReg fullF = CreateMask<float, MaskPattern::ALL>();
    RegTensor<int32_t> laneIdx;
    LoadAlign(laneIdx, idx64);

    RegTensor<float> oneF, zeroF;
    Duplicate(oneF, 1.0f, fullF);
    Duplicate(zeroF, 0.0f, fullF);

    const uint32_t numChunks = (routes + kMoeSimdLanes - 1u) / kMoeSimdLanes;

    // 1) Compute dstRow for each requested route position:
    //    valid:   #{j : 0<=keys[j]<e} + #{j < pos : keys[j]==e}
    //    invalid: #{j : 0<=keys[j]<experts} + #{j < pos : keys[j]<0 || keys[j]>=experts}
    for (uint32_t q = 0; q < numRankQ; ++q) {
        const int32_t pos = qPos[q];
        const int32_t e = qExp[q];
        const bool validE = static_cast<uint32_t>(e) < static_cast<uint32_t>(experts);
        RegTensor<float> acc, inc, sumF;
        Duplicate(acc, 0.0f, fullF);
        for (uint32_t c = 0; c < numChunks; ++c) {
            const uint32_t base = c * kMoeSimdLanes;
            MaskReg cMask = full;
            if (base + kMoeSimdLanes > routes) {
                Compares<int32_t, CMPMODE::LT>(cMask, laneIdx, static_cast<int32_t>(routes - base), full);
            }
            RegTensor<int32_t> kv;
            LoadAlign(kv, keys + base);
            MaskReg mGe0, mValid;
            Compares<int32_t, CMPMODE::GE>(mGe0, kv, 0, cMask);
            Compares<int32_t, CMPMODE::LT>(mValid, kv, experts, mGe0);
            MaskReg mHit = mValid;
            if (validE) {
                Compares<int32_t, CMPMODE::LT>(mHit, kv, e, mValid);
            }
            if (static_cast<int32_t>(base) < pos) {
                MaskReg baseMask = validE ? mValid : cMask;
                MaskReg preMask = baseMask;
                if (static_cast<int32_t>(base + kMoeSimdLanes) > pos) {
                    Compares<int32_t, CMPMODE::LT>(preMask, laneIdx, pos - static_cast<int32_t>(base), baseMask);
                }
                if (validE) {
                    MaskReg mEq;
                    Compares<int32_t, CMPMODE::EQ>(mEq, kv, e, preMask);
                    Or(mHit, mHit, mEq, mValid);
                } else {
                    MaskReg mLt0, mGeE, mInvPre;
                    Compares<int32_t, CMPMODE::LT>(mLt0, kv, 0, preMask);
                    Compares<int32_t, CMPMODE::GE>(mGeE, kv, experts, preMask);
                    Or(mInvPre, mLt0, mGeE, preMask);
                    Or(mHit, mHit, mInvPre, cMask);
                }
            }
            Select(inc, oneF, zeroF, mHit);
            Add(acc, acc, inc, fullF);
        }
        ReduceSum(sumF, acc, fullF);
        StoreAlign(outBlocks + q * kMoeSimdLanes, sumF, fullF);
    }

    // 2) Compute expert_counts for [countBegin, countBegin + numCountQ).
    //    Zero-padded tail rows for invalid routes follow the last expert's valid rows and fold into counts[experts-1] so sum(counts)==routes (M3).
    for (uint32_t cIdx = 0; cIdx < numCountQ; ++cIdx) {
        const int32_t e = static_cast<int32_t>(countBegin + cIdx);
        const bool isLastExpert = (e == experts - 1);
        RegTensor<float> acc, inc, sumF;
        Duplicate(acc, 0.0f, fullF);
        for (uint32_t c = 0; c < numChunks; ++c) {
            const uint32_t base = c * kMoeSimdLanes;
            MaskReg cMask = full;
            if (base + kMoeSimdLanes > routes) {
                Compares<int32_t, CMPMODE::LT>(cMask, laneIdx, static_cast<int32_t>(routes - base), full);
            }
            RegTensor<int32_t> kv;
            LoadAlign(kv, keys + base);
            MaskReg mEq;
            Compares<int32_t, CMPMODE::EQ>(mEq, kv, e, cMask);
            if (isLastExpert) {
                MaskReg mLt0, mGeE, mInv;
                Compares<int32_t, CMPMODE::LT>(mLt0, kv, 0, cMask);
                Compares<int32_t, CMPMODE::GE>(mGeE, kv, experts, cMask);
                Or(mInv, mLt0, mGeE, cMask);
                Or(mEq, mEq, mInv, cMask);
            }
            Select(inc, oneF, zeroF, mEq);
            Add(acc, acc, inc, fullF);
        }
        ReduceSum(sumF, acc, fullF);
        StoreAlign(outBlocks + (numRankQ + cIdx) * kMoeSimdLanes, sumF, fullF);
    }
}

class KernelMoeInitRoutingShared : public KernelMoeInitRoutingBase {
public:
    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR scale, GM_ADDR expertIds,
        GM_ADDR expandedX, GM_ADDR expandedScale, GM_ADDR inverse, GM_ADDR counts,
        const __gm__ MoeInitRoutingTilingData* tiling, uint16_t tId, uint16_t tCnt)
    {
        InitCommon(x, scale, expertIds, expandedX, expandedScale, inverse, counts, tiling, tId, tCnt);
        // Allocate 256B-aligned buffers first (TPipe starts at UB offset 0).
        pipe.InitBuffer(keysBuf, Align256(routes * sizeof(int32_t)));
        // 256B idx64 + 256B qPos + 256B qExp + 64 * 256B outBlocks = 17 KiB (256B aligned)
        pipe.InitBuffer(simdScratchBuf, Align256(768 + kMoeSimdMaxQueries * 256));
        pipe.InitBuffer(rankBuf, AlignUp(routes * sizeof(int32_t)));
        pipe.InitBuffer(activationBuf, 2 * AlignUp(width));
        pipe.InitBuffer(scaleBuf, 2 * AlignUp(scaleBytes));
        pipe.InitBuffer(countBuf, AlignUp(experts * sizeof(int64_t)));
    }

    __aicore__ inline void Process();

private:
    TBuf<TPosition::VECCALC> rankBuf, simdScratchBuf;
};

__aicore__ inline void KernelMoeInitRoutingShared::Process()
{
    if (routes == 0) {
        pipe.Destroy();
        return;
    }

    auto localKeys = keysBuf.Get<int32_t>();
    auto localRank = rankBuf.Get<int32_t>();
    auto activation = activationBuf.Get<uint8_t>();
    auto scale = scaleBuf.Get<uint8_t>();
    auto counts = countBuf.Get<int64_t>();

    // Phase 0: Load expert_ids immediately.
    DataCopy(localKeys, expertIdsGm, routes);

    // Decoupled 64-core balanced partitions:
    // 1) Scatter writes split evenly across routes (zero idle cores at BS4/BS8/BS16).
    // 2) Inverse map writes split across whole tokens (naturally 32B-aligned for topk=8).
    // 3) Expert counts split across 4-expert (32B-aligned) groups.
    const uint32_t routeBegin = routes * blockIdx / blockDim;
    const uint32_t routeEnd = routes * (blockIdx + 1) / blockDim;
    const uint32_t firstTok = routeBegin < routeEnd ? routeBegin / topk : 0;
    const uint32_t tokSpan = routeBegin < routeEnd ? ((routeEnd - 1) / topk - firstTok + 1) : 0;

    const uint32_t countBegin = (experts / groupTile * blockIdx / blockDim) * groupTile;
    const uint32_t countEnd = (experts / groupTile * (blockIdx + 1) / blockDim) * groupTile;

    const uint32_t numCountQ = countEnd - countBegin;

    auto scratch = simdScratchBuf.Get<uint8_t>();
    uint64_t scratchAddr = scratch.GetPhyAddr();
    __ubuf__ int32_t* ubIdx64 = reinterpret_cast<__ubuf__ int32_t*>(scratchAddr);
    __ubuf__ int32_t* ubQPos = reinterpret_cast<__ubuf__ int32_t*>(scratchAddr + 256);
    __ubuf__ int32_t* ubQExp = reinterpret_cast<__ubuf__ int32_t*>(scratchAddr + 512);
    __ubuf__ float* ubOutBlocks = reinterpret_cast<__ubuf__ float*>(scratchAddr + 768);

    // Hide idx64 initialization under the expert_ids MTE2 load latency.
    for (uint32_t i = 0; i < kMoeSimdLanes; ++i) {
        ubIdx64[i] = static_cast<int32_t>(i);
    }

    // Wait for small expert_ids first, then immediately launch async MTE2 prefetch
    // for up to 2 activation/scale tokens so HBM reads overlap with ranking.
    AwaitKeys();
    const uint32_t initialPrefetch = tokSpan < 2 ? tokSpan : 2;
    for (uint32_t p = 0; p < initialPrefetch; ++p) {
        const auto ready = (p & 1) ? EVENT_ID1 : EVENT_ID0;
        const uint32_t token = firstTok + p;
        DataCopy(activation[(p & 1) * width], xGm[token * width], width);
        DataCopy(scale[(p & 1) * scaleBytes], scaleGm[token * scaleBytes], scaleBytes);
        SetFlag<HardEvent::MTE2_MTE3>(ready);
    }

    __ubuf__ int32_t* ubKeys = reinterpret_cast<__ubuf__ int32_t*>(localKeys.GetPhyAddr());
    __ubuf__ int32_t* ubRank = reinterpret_cast<__ubuf__ int32_t*>(localRank.GetPhyAddr());
    __ubuf__ int64_t* ubCounts = reinterpret_cast<__ubuf__ int64_t*>(counts.GetPhyAddr());

    // Align inverse writes with [routeBegin, routeEnd): 64 cores share rank computation evenly with no redundant work or tail imbalance.
    const uint32_t qCnt = routeEnd - routeBegin;
    for (uint32_t i = 0; i < qCnt; ++i) {
        const uint32_t pos = routeBegin + i;
        ubQPos[i] = static_cast<int32_t>(pos);
        ubQExp[i] = ubKeys[pos];
    }

    if (qCnt > 0 || numCountQ > 0) {
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
        SimdComputeRanksAndCounts(
            ubKeys, ubIdx64, ubQPos, ubQExp, qCnt, countBegin, numCountQ,
            routes, static_cast<int32_t>(experts), ubOutBlocks);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);

        for (uint32_t i = 0; i < qCnt; ++i) {
            ubRank[i] = static_cast<int32_t>(ubOutBlocks[i * kMoeSimdLanes]);
        }
        for (uint32_t i = 0; i < numCountQ; ++i) {
            ubCounts[i] = static_cast<int64_t>(ubOutBlocks[(qCnt + i) * kMoeSimdLanes]);
        }
    }

    if (countEnd > countBegin || qCnt > 0) {
        AwaitScalarStores();
        if (countEnd > countBegin) {
            DataCopy(countsGm[countBegin], counts, countEnd - countBegin);
        }
        if (qCnt > 0) {
            DataCopyPad(inverseGm[routeBegin], localRank,
                        DataCopyExtParams{1, qCnt * static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0});
        }
    }

    // Scatter activation and scale rows for [routeBegin, routeEnd) using double-buffered
    // prefetched token rows; zero redundant token loads across routes of the same token.
    for (uint32_t i = 0; i < tokSpan; ++i) {
        const uint32_t token = firstTok + i;
        const auto slot = i & 1;
        const auto event = slot ? EVENT_ID1 : EVENT_ID0;
        auto data = activation[slot * width];
        auto mx = scale[slot * scaleBytes];
        WaitFlag<HardEvent::MTE2_MTE3>(event);

        const uint32_t tokRouteBegin = token * topk;
        const uint32_t tokRouteEnd = tokRouteBegin + topk;
        const uint32_t posBegin = tokRouteBegin > routeBegin ? tokRouteBegin : routeBegin;
        const uint32_t posEnd = tokRouteEnd < routeEnd ? tokRouteEnd : routeEnd;
        bool hasInvalid = false;
        for (uint32_t pos = posBegin; pos < posEnd; ++pos) {
            const uint32_t e = static_cast<uint32_t>(ubKeys[pos]);
            const int32_t dstRow = ubRank[pos - routeBegin];
            if (e < experts && dstRow >= 0 && static_cast<uint32_t>(dstRow) < routes) {
                const uint32_t dst = static_cast<uint32_t>(dstRow);
                DataCopy(expandedXGm[dst * width], data, width);
                DataCopy(expandedScaleGm[dst * scaleBytes], mx, scaleBytes);
            } else if (e >= experts && dstRow >= 0 && static_cast<uint32_t>(dstRow) < routes) {
                hasInvalid = true;
            }
        }
        if (hasInvalid) {
            // Only when invalid routes exist: after valid routes for this token are written, zero-fill and scatter tail positions (zero extra ops on normal path).
            ZeroUb(data, mx, width, scaleBytes);
            for (uint32_t pos = posBegin; pos < posEnd; ++pos) {
                const uint32_t e = static_cast<uint32_t>(ubKeys[pos]);
                const int32_t dstRow = ubRank[pos - routeBegin];
                if (e >= experts && dstRow >= 0 && static_cast<uint32_t>(dstRow) < routes) {
                    const uint32_t dst = static_cast<uint32_t>(dstRow);
                    DataCopy(expandedXGm[dst * width], data, width);
                    DataCopy(expandedScaleGm[dst * scaleBytes], mx, scaleBytes);
                }
            }
        }

        if (i + 2 < tokSpan) {
            SetFlag<HardEvent::MTE3_MTE2>(event);
            WaitFlag<HardEvent::MTE3_MTE2>(event);
            const uint32_t nextTok = firstTok + i + 2;
            DataCopy(activation[slot * width], xGm[nextTok * width], width);
            DataCopy(scale[slot * scaleBytes], scaleGm[nextTok * scaleBytes], scaleBytes);
            SetFlag<HardEvent::MTE2_MTE3>(event);
        }
    }
    PipeBarrier<PIPE_ALL>();
    pipe.Destroy();
}

__aicore__ inline void RunMoeInitRouting(
    GM_ADDR x, GM_ADDR scale, GM_ADDR expertIds,
    GM_ADDR expandedX, GM_ADDR expandedScale, GM_ADDR inverse, GM_ADDR counts,
    const __gm__ MoeInitRoutingTilingData* tiling,
    uint16_t tId, uint16_t tCnt)
{
    if (tiling->shareRows != 0) {
        KernelMoeInitRoutingShared op;
        op.Init(x, scale, expertIds, expandedX, expandedScale, inverse, counts, tiling, tId, tCnt);
        op.Process();
    } else {
        KernelMoeInitRouting op;
        op.Init(x, scale, expertIds, expandedX, expandedScale, inverse, counts, tiling, tId, tCnt);
        op.Process();
    }
}

#endif  // MOE_INIT_ROUTING_H
