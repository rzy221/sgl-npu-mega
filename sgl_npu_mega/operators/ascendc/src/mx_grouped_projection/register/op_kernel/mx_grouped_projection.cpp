#include "pk_kernel.h"
#include "blaze/gemm/block/block_mmad_qgmm_mx.h"

namespace {
namespace te = asc::te;
using ND = te::nd_ext_layout_ptn;
using Policy = Blaze::Gemm::GroupedMatmulWithScaleMx<0, false, Blaze::Gemm::KernelGroupedMmadWithScaleMx>;
using Dot = Blaze::Gemm::Block::BlockMmad<Policy, fp8_e4m3fn_t, ND, fp8_e4m3fn_t, te::zn_layout_ptn,
                                          bfloat16_t, ND, float, ND>;

struct MxGroupedProjectionArgs {
    uint32_t mode;
    uint32_t numExperts;
    uint32_t rows;
};

template <class Format, int C0, class T>
__aicore__ inline auto matrix(uint64_t base, int64_t offset, int64_t rows, int64_t cols)
{
    auto shape = te::frame_layout_format<Format, AscendC::Std::Int<C0>>{}(rows, cols);
    auto addr = reinterpret_cast<__gm__ T *>(base) + offset;
    return te::make_tensor(te::make_mem_ptr<te::location::gm>(addr), shape);
}

template <int64_t K, int64_t N, int64_t BN, int64_t BK, int64_t KL, int64_t SL, int Stages, bool Sparse>
__aicore__ inline void project(const __gm__ uint64_t *args, uint32_t tileId, uint32_t numExperts, uint32_t maxRows)
{
    constexpr int64_t BM = 32, S = K / 32, tiles = N / BN;
    static_assert(BK * BN <= 32768 && (BM + BN) * (KL * Stages + SL / 16) <= 512 * 1024);
    static_assert(BM * BN * 4 <= AscendC::TOTAL_L0C_SIZE / 2);
    static_assert((BM + BN) * (KL + SL / 32) + (Stages == 3 ? KL * BN : 0) <= AscendC::TOTAL_L1_SIZE / 2);
    Dot dot;
    dot.Init({BM, N, K, 0}, {{BM, BN, BK, 0}, {KL, KL, SL}, false, true, Stages});
    // Sparse routing stores zero-terminated (expert, rows) pairs; dense routing stores per-expert row counts and skips empty experts.
    // In sparse mode, tiles cores cooperatively step across M blocks per expert (supporting m > BM); dense mode advances a global 32-core cursor.
    auto counts = reinterpret_cast<const __gm__ int64_t *>(args[4]);
    uint32_t todo = tileId;
    int64_t row = 0;
    static_assert(tiles <= 32 && 32 % tiles == 0);
    int scanned = 0;
    if constexpr (Sparse) todo %= tiles;
    const uint32_t sparseCap = maxRows < numExperts ? maxRows : numExperts;
    const int limit = Sparse ? static_cast<int>(sparseCap) : static_cast<int>(numExperts);
    for (int j = Sparse ? static_cast<int>(tileId / tiles) : 0;
         j < limit; j += Sparse ? static_cast<int>(32 / tiles) : 1) {
        const int64_t m = counts[Sparse ? 2 * j + 1 : j];
        if (m < 0) return;
        if (m == 0) {
            if constexpr (Sparse) break;
            continue;
        }
        if constexpr (Sparse) {
            for (; scanned < j; ++scanned) {
                const int64_t prev = counts[2 * scanned + 1];
                if (prev < 0 || prev > static_cast<int64_t>(maxRows) - row) return;
                row += prev;
            }
        }
        const int64_t e = Sparse ? counts[2 * j] : static_cast<int64_t>(j);
        if (e < 0 || e >= static_cast<int64_t>(numExperts) || m > static_cast<int64_t>(maxRows) - row) return;
        const uint32_t tasks = ((m + BM - 1) / BM) * tiles;
        for (; todo < tasks; todo += (Sparse ? tiles : 32)) {
            const int64_t offset = (todo / tiles) * BM;
            const int64_t r = m - offset > BM ? BM : m - offset;
            const int64_t col = (todo % tiles) * BN;
            dot.UpdateParamsForNextProblem({r, N, K, 0});
            auto a = matrix<ND, 32, fp8_e4m3fn_t>(args[0], (row + offset) * K, r, K);
            auto sa = matrix<te::scalea_nd_layout_ptn, 2, fp8_e8m0_t>(args[1], (row + offset) * S, r, S);
            auto b = matrix<te::zn_layout_ptn, 32, fp8_e4m3fn_t>(args[2], e * N * K, K, N);
            auto sb = matrix<te::scaleb_dn_layout_ptn, 2, fp8_e8m0_t>(args[3], e * N * S, S, N);
            b.set_l2_cache_hint(te::cache_mode::disable);
            sb.set_l2_cache_hint(te::cache_mode::disable);
            auto bias = matrix<ND, 8, float>(args[0], 0, 1, BN);
            auto c = matrix<ND, 16, bfloat16_t>(args[5], (row + offset) * N, r, N);
            auto right = b.slice(te::make_coord(int64_t(0), col), te::make_shape(K, BN));
            auto scales = sb.slice(te::make_coord(int64_t(0), col), te::make_shape(S, BN));
            auto out = c.slice(te::make_coord(int64_t(0), col), te::make_shape(r, BN));
            dot(a, right, sa, scales, bias, out, {r, BN, K, 0});
        }
        if constexpr (Sparse) {
            todo = tileId % tiles;
        } else {
            todo -= tasks;
            row += m;
        }
    }
}
}  // namespace

extern "C" __attribute__((noinline)) __aicore__ void mx_grouped_projection_impl_v2(
    const __gm__ uint64_t *packedArgs, const __gm__ uint8_t *tiling,
    uint16_t tileId, uint16_t tileCnt)
{
    (void)tileCnt;
    if (!packedArgs || !tiling || tileId >= 32U) {
        return;
    }
    const auto *args = reinterpret_cast<const __gm__ MxGroupedProjectionArgs *>(tiling);
    switch (args->mode) {
        case 0U: project<4096, 512, 128, 256, 512, 4096, 3, true>(packedArgs, tileId, args->numExperts, args->rows); break;
        case 1U: project<256, 4096, 512, 64, 128, 256, 3, true>(packedArgs, tileId, args->numExperts, args->rows); break;
        case 2U: project<4096, 512, 256, 128, 256, 4096, 3, false>(packedArgs, tileId, args->numExperts, args->rows); break;
        case 3U: project<256, 4096, 512, 64, 256, 256, 2, false>(packedArgs, tileId, args->numExperts, args->rows); break;
        default: return;
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

extern "C" __global__ __aicore__ void mx_grouped_projection()
{
    mx_grouped_projection_impl_v2(nullptr, nullptr, 0, 0);
}
