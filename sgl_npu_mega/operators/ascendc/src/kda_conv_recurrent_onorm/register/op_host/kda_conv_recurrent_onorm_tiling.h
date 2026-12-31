#pragma once

#include <cstdint>

namespace mk::operators {
// One logical tile per (batch row, head), capped at the 64 AIV lanes.
constexpr uint16_t kdaChainBlocks(uint32_t batch)
{
    return batch < 8 ? batch * 8 : 64;
}

struct KdaChainTiling {
    uint32_t batch;
    uint32_t width;
    uint32_t convSlots;
    uint32_t stateSlots;
    uint32_t betaFp32;
    uint32_t qkvStride;  // Default 3072; total column width (e.g. 3336) when reading fused_qkvbfg directly, with beta right after offset 3072
};

struct KdaChainDirectTiling {
    KdaChainTiling chain;
    uint32_t temporalSlots;
    uint32_t phase;
};
}  // namespace mk::operators
