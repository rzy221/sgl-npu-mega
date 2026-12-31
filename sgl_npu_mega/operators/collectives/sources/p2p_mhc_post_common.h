/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 * BladeRT is licensed under Mulan PSL v2.
 * You can use this software according to the terms and conditions of the Mulan PSL v2.
 * You may obtain a copy of Mulan PSL v2 at:
 *          http://license.coscl.org.cn/MulanPSL2
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See the Mulan PSL v2 for more details.
 */

// Shared P2P OneShot / Direct-Push TwoShot synchronization primitives and fused 4-stream MhcPost epilogue (0-ULP).
#ifndef MK_P2P_MHC_POST_COMMON_H
#define MK_P2P_MHC_POST_COMMON_H

#include "kernel_operator.h"

namespace p2p_reg {
using namespace AscendC;
using namespace AscendC::MicroAPI;
using BF = bfloat16_t;
using F = RegTensor<float>;
constexpr CastTrait WIDEN = {RegLayout::ZERO, SatMode::SAT, MaskMergeMode::ZEROING, RoundMode::CAST_NONE};
constexpr CastTrait RNE = {RegLayout::ZERO, SatMode::SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

__simd_callee__ inline void Load64(F &x, __ubuf__ BF *src, MaskReg &mask)
{
    RegTensor<BF> packed;
    LoadAlign<BF, LoadDist::DIST_UNPACK_B16>(packed, src);
    Cast<float, BF, WIDEN>(x, packed, mask);
}

__simd_callee__ inline void Save64(__ubuf__ BF *dst, F &x, MaskReg &mask)
{
    RegTensor<BF> packed;
    Cast<BF, float, RNE>(packed, x, mask);
    StoreAlign<BF, StoreDist::DIST_PACK_B32>(dst, packed, mask);
}

#ifdef MK_FUSE_MHC_POST
#define MK_MHC_COEFF_PARAMS                                                                       \
    float p0, float p1, float p2, float p3,                                                       \
    float h00, float h01, float h02, float h03, float h10, float h11, float h12, float h13,       \
    float h20, float h21, float h22, float h23, float h30, float h31, float h32, float h33
#define MK_MHC_COEFF_ARGS(p, r)                                                                   \
    (p)[0], (p)[1], (p)[2], (p)[3],                                                               \
    (r)[0][0], (r)[0][1], (r)[0][2], (r)[0][3], (r)[1][0], (r)[1][1], (r)[1][2], (r)[1][3],       \
    (r)[2][0], (r)[2][1], (r)[2][2], (r)[2][3], (r)[3][0], (r)[3][1], (r)[3][2], (r)[3][3]
#define MK_MHC_COEFF_PASS                                                                         \
    p0, p1, p2, p3, h00, h01, h02, h03, h10, h11, h12, h13, h20, h21, h22, h23, h30, h31, h32, h33

__simd_callee__ inline void Accumulate(F &a, F &b, F &c, F &d, __ubuf__ BF *src,
                                       float ha, float hb, float hc, float hd, MaskReg &mask)
{
    F x;
    Load64(x, src, mask);
    // CANN 9.2 FP32 Axpy emits vaxpy directly on dav-c310, avoiding double rounding.
    Axpy(a, x, ha, mask);
    Axpy(b, x, hb, mask);
    Axpy(c, x, hc, mask);
    Axpy(d, x, hd, mask);
}

template <uint32_t TileStride>
__simd_callee__ inline void MhcPostStep64(
    F &sum, __ubuf__ BF *x, __ubuf__ BF *y, uint32_t chunk, uint32_t off, MaskReg &mask,
    MK_MHC_COEFF_PARAMS)
{
    F a, b, c, d;
    Muls(a, sum, p0, mask);
    Muls(b, sum, p1, mask);
    Muls(c, sum, p2, mask);
    Muls(d, sum, p3, mask);
    Accumulate(a, b, c, d, x + off, h00, h01, h02, h03, mask);
    Accumulate(a, b, c, d, x + chunk + off, h10, h11, h12, h13, mask);
    Accumulate(a, b, c, d, x + 2U * chunk + off, h20, h21, h22, h23, mask);
    Accumulate(a, b, c, d, x + 3U * chunk + off, h30, h31, h32, h33, mask);
    Save64(y + off, a, mask);
    Save64(y + TileStride + off, b, mask);
    Save64(y + 2U * TileStride + off, c, mask);
    Save64(y + 3U * TileStride + off, d, mask);
}
#endif
}  // namespace p2p_reg

#define MK_DEFINE_AIV_ENTRY_IMPL(entry, impl)                                                     \
    extern "C" __global__ __aicore__ void entry(GM_ADDR, GM_ADDR, GM_ADDR) {}                     \
    static const FunLevelKType mkType __attribute__((used, section(".ascend.meta." #entry))) = {  \
        {{F_TYPE_KTYPE, sizeof(unsigned int)}, K_TYPE_AIV}};                                      \
    SK_BIND(entry, 0, impl, impl, impl, impl)
#define MK_DEFINE_AIV_ENTRY(entry, impl) MK_DEFINE_AIV_ENTRY_IMPL(entry, impl)

static constexpr uint32_t kP2pMaxWorld = 8;

static __aicore__ inline uint64_t CommitEpoch(AscendC::LocalTensor<uint64_t> flag_ub)
{
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
    const uint64_t epoch = flag_ub.GetValue(0) + 1ULL;
    flag_ub.SetValue(0, epoch);
    return epoch;
}

static __aicore__ inline void PushPeerFlags(
    const uint64_t *peer_base, uint32_t world, uint32_t my_rank,
    uint64_t flag_offset, AscendC::LocalTensor<uint64_t> flag_ub)
{
    const uint64_t off = flag_offset + my_rank * 64ULL;
    for (uint32_t step = 1; step < world; ++step) {
        const uint32_t r = (my_rank + step) % world;
        AscendC::GlobalTensor<uint64_t> pflag;
        pflag.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t *>(peer_base[r] + off), 4);
        AscendC::DataCopy(pflag, flag_ub, 4);
    }
}

template <int EventId>
static __aicore__ inline void PollPeerFlags(
    uint64_t local_flags, uint32_t world, uint32_t my_rank, uint64_t epoch,
    AscendC::LocalTensor<uint64_t> poll_ub)
{
    AscendC::GlobalTensor<uint64_t> flags_gm;
    flags_gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t *>(local_flags), kP2pMaxWorld * 8);
    while (true) {
        AscendC::DataCopy(poll_ub, flags_gm, kP2pMaxWorld * 8);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EventId);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EventId);
        bool ready = true;
        for (uint32_t r = 0; r < world; ++r) {
            if (r == my_rank) continue;
            if (poll_ub.GetValue(r * 8) < epoch) {
                ready = false;
                break;
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EventId);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EventId);
        if (ready) break;
    }
}

#ifdef MK_FUSE_MHC_POST
static constexpr uint32_t kMhcHidden = 4096;
static constexpr uint32_t kMhcStreams = 4;
static constexpr uint32_t kMhcMaxRowsPerCore = 4;

static __aicore__ inline void LoadMhcPostCoeffsMte2(
    const __gm__ float *hres_ptr, const __gm__ float *hpost_ptr,
    uint32_t row_start, uint32_t n_rows,
    AscendC::LocalTensor<float> hres_ub, AscendC::LocalTensor<float> hpost_ub)
{
    AscendC::GlobalTensor<float> hres_gm, hpost_gm;
    hres_gm.SetGlobalBuffer(const_cast<__gm__ float *>(hres_ptr + row_start * 16U), n_rows * 16U);
    AscendC::DataCopy(hres_ub, hres_gm, n_rows * 16U);
    hpost_gm.SetGlobalBuffer(const_cast<__gm__ float *>(hpost_ptr + row_start * 4U), n_rows * 4U);
    AscendC::DataCopyPad(
        hpost_ub, hpost_gm,
        {1, static_cast<uint32_t>(n_rows * 4U * sizeof(float)), 0, 0, 0},
        {false, 0, 0, 0});
}

static __aicore__ inline void UnpackMhcPostCoeffs(
    uint32_t n_rows,
    AscendC::LocalTensor<float> hres_ub, AscendC::LocalTensor<float> hpost_ub,
    float hr[kMhcMaxRowsPerCore][kMhcStreams][kMhcStreams],
    float hp[kMhcMaxRowsPerCore][kMhcStreams])
{
    for (uint32_t ri = 0; ri < n_rows; ++ri) {
        for (uint32_t j = 0; j < kMhcStreams; ++j) {
            for (uint32_t i = 0; i < kMhcStreams; ++i) {
                hr[ri][j][i] = hres_ub.GetValue(ri * 16U + j * 4U + i);
            }
        }
        for (uint32_t i = 0; i < kMhcStreams; ++i) {
            hp[ri][i] = hpost_ub.GetValue(ri * 4U + i);
        }
    }
}

static __aicore__ inline void PrefetchXRange(
    const __gm__ bfloat16_t *x_ptr,
    uint32_t elem_off, uint32_t chunk,
    uint32_t off_begin, uint32_t off_end,
    AscendC::LocalTensor<bfloat16_t> x_ub_lt)
{
    for (uint32_t off = off_begin; off < off_end;) {
        const uint32_t g_pos = elem_off + off;
        const uint32_t row = g_pos / kMhcHidden;
        const uint32_t col = g_pos - row * kMhcHidden;
        uint32_t seg = off_end - off;
        const uint32_t row_rem = kMhcHidden - col;
        if (seg > row_rem) seg = row_rem;
        const uint64_t row_base = static_cast<uint64_t>(row) * (kMhcStreams * kMhcHidden) + col;
        for (uint32_t j = 0; j < kMhcStreams; ++j) {
            AscendC::GlobalTensor<bfloat16_t> x_gm;
            x_gm.SetGlobalBuffer(
                const_cast<__gm__ bfloat16_t *>(x_ptr + row_base + static_cast<uint64_t>(j) * kMhcHidden), seg);
            AscendC::DataCopy(x_ub_lt[j * chunk + off], x_gm, seg);
        }
        off += seg;
    }
}

// Shared 4-stream MhcPost UB buffers; RowAlign uses the register epilogue only and skips fallback FP32 buffers (saving 10 KiB UB).
template <uint32_t TileElems>
struct MhcPostUbBase {
    AscendC::TBuf<AscendC::TPosition::VECCALC> hres_buf, hpost_buf, x_buf, tile_bf16_buf;
    AscendC::LocalTensor<float> hres, hpost;
    AscendC::LocalTensor<bfloat16_t> x, tile_bf16;

    __aicore__ inline void Init(AscendC::TPipe &pipe, uint32_t chunk)
    {
        pipe.InitBuffer(hres_buf, kMhcMaxRowsPerCore * 16U * sizeof(float));
        pipe.InitBuffer(hpost_buf, kMhcMaxRowsPerCore * 8U * sizeof(float));
        pipe.InitBuffer(x_buf, kMhcStreams * chunk * sizeof(bfloat16_t));
        pipe.InitBuffer(tile_bf16_buf, kMhcStreams * TileElems * sizeof(bfloat16_t));
        hres = hres_buf.Get<float>();
        hpost = hpost_buf.Get<float>();
        x = x_buf.Get<bfloat16_t>();
        tile_bf16 = tile_bf16_buf.Get<bfloat16_t>();
    }
};

template <uint32_t TileElems>
struct MhcPostUb : MhcPostUbBase<TileElems> {
    AscendC::TBuf<AscendC::TPosition::VECCALC> y_f32_buf, tile_f32_buf;
    AscendC::LocalTensor<float> y_f32, tile_f32;

    __aicore__ inline void Init(AscendC::TPipe &pipe, uint32_t chunk)
    {
        MhcPostUbBase<TileElems>::Init(pipe, chunk);
        pipe.InitBuffer(y_f32_buf, kMhcStreams * TileElems * sizeof(float));
        pipe.InitBuffer(tile_f32_buf, TileElems * sizeof(float));
        y_f32 = y_f32_buf.Get<float>();
        tile_f32 = tile_f32_buf.Get<float>();
    }
};

template <uint32_t TileStride>
static __aicore__ inline void StoreMhcStreams(
    __gm__ bfloat16_t *y_ptr, uint32_t row, uint32_t col, uint32_t seg,
    AscendC::LocalTensor<bfloat16_t> tile)
{
    const uint64_t base = static_cast<uint64_t>(row) * (kMhcStreams * kMhcHidden) + col;
    for (uint32_t i = 0; i < kMhcStreams; ++i) {
        AscendC::GlobalTensor<bfloat16_t> y_gm;
        y_gm.SetGlobalBuffer(y_ptr + base + static_cast<uint64_t>(i) * kMhcHidden, seg);
        AscendC::DataCopy(y_gm, tile[i * TileStride], seg);
    }
}

// OneShot shares the same segmented store across the register path and generic epilogue.
template <uint32_t TileElems>
static __aicore__ inline void StoreMhcSegment(
    __gm__ bfloat16_t *y_ptr, uint32_t row, uint32_t col, uint32_t seg,
    AscendC::LocalTensor<bfloat16_t> tile, bool more)
{
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(2);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(2);
    StoreMhcStreams<TileElems>(y_ptr, row, col, seg, tile);
    if (more) {
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(3);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(3);
    }
}

template <uint32_t TileElems>
static __aicore__ inline void RunMhcPostEpilogue(
    __gm__ bfloat16_t *y_ptr,
    uint32_t elem_off, uint32_t chunk, uint32_t row_start,
    const float hr[kMhcMaxRowsPerCore][kMhcStreams][kMhcStreams],
    const float hp[kMhcMaxRowsPerCore][kMhcStreams],
    AscendC::LocalTensor<bfloat16_t> reduced_lt,
    AscendC::LocalTensor<bfloat16_t> x_ub_lt,
    AscendC::LocalTensor<float> y_f32_lt,
    AscendC::LocalTensor<bfloat16_t> tile_bf16_lt,
    AscendC::LocalTensor<float> tile_f32_lt)
{
    // Perform the residual update in UB matching the exact CANN MhcPost FMA order (0-ULP parity).
    for (uint32_t off = 0; off < chunk;) {
        const uint32_t g_pos = elem_off + off;
        const uint32_t row = g_pos / kMhcHidden;
        const uint32_t col = g_pos - row * kMhcHidden;
        const uint32_t ri = row - row_start;
        uint32_t seg = chunk - off;
        const uint32_t row_rem = kMhcHidden - col;
        if (seg > row_rem) seg = row_rem;
        if (seg > TileElems) seg = TileElems;

        AscendC::Cast(tile_f32_lt, reduced_lt[off], AscendC::RoundMode::CAST_NONE, seg);
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t i = 0; i < kMhcStreams; ++i) {
            AscendC::Muls(y_f32_lt[i * TileElems], tile_f32_lt, hp[ri][i], seg);
        }
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t j = 0; j < kMhcStreams; ++j) {
            AscendC::Cast(tile_f32_lt, x_ub_lt[j * chunk + off], AscendC::RoundMode::CAST_NONE, seg);
            AscendC::PipeBarrier<PIPE_V>();
            for (uint32_t i = 0; i < kMhcStreams; ++i) {
                AscendC::Axpy(y_f32_lt[i * TileElems], tile_f32_lt, hr[ri][j][i], seg);
            }
            AscendC::PipeBarrier<PIPE_V>();
        }
        for (uint32_t i = 0; i < kMhcStreams; ++i) {
            AscendC::Cast(tile_bf16_lt[i * TileElems], y_f32_lt[i * TileElems], AscendC::RoundMode::CAST_RINT, seg);
        }
        off += seg;
        StoreMhcSegment<TileElems>(y_ptr, row, col, seg, tile_bf16_lt, off < chunk);
    }
}
#endif

#endif  // MK_P2P_MHC_POST_COMMON_H
