#include "common/register_macros.h"
#include "kda_conv_recurrent_onorm/register/op_host/kda_conv_recurrent_onorm_tiling.h"

namespace mk::operators {

SchemaBuilder defineKdaDirectSchema()
{
    auto op = schemaBuilder("kda_conv_recurrent_onorm_direct")
        .inputs("qkv", "beta", "gate", "g", "weight", "norm", "a_log", "bias", "slots",
                "accepted", "bounds", "indices", "invalid", "conv", "state");
    op.inputs("temporal", "source_slots").outputs("normed", "conv_ref", "state_ref");
    op.output("normed").like(op.input("gate"))
        .shape({dim("gate", 0), dim("gate", 1), dim("gate", 2)}).poolHint(MemoryPool::Recyclable);
    AddExtLike(op, "conv_ref", "conv", 3);
    AddExtLike(op, "state_ref", "state", 4);

    // Every lane sees the complete bindings. Dynamic slots cannot be tiled on the host.
    auto tNorm = op.outputTile("normed").tileDims("t", "h", "d");
    ReadsAll(tNorm, {{"qkv", 2}, {"beta", 2}, {"gate", 3}, {"g", 3}, {"weight", 2}, {"norm", 1},
                     {"a_log", 1}, {"bias", 1}, {"slots", 1}, {"accepted", 1}, {"bounds", 1},
                     {"indices", 1}, {"invalid", 1}, {"conv", 3}, {"state", 4}, {"temporal", 4}, {"source_slots", 1}});
    auto tConv = op.outputTile("conv_ref").tileDims("s", "w", "c");
    ReadsAll(tConv, {{"conv", 3}, {"qkv", 2}, {"slots", 1}, {"accepted", 1}, {"invalid", 1},
                     {"bounds", 1}, {"indices", 1}, {"temporal", 4}, {"source_slots", 1}});
    auto tState = op.outputTile("state_ref").tileDims("s", "h", "v", "k");
    ReadsAll(tState, {{"state", 4}, {"indices", 1}, {"bounds", 1}, {"invalid", 1}, {"slots", 1},
                      {"accepted", 1}, {"conv", 3}, {"qkv", 2}, {"weight", 2}, {"beta", 2},
                      {"gate", 3}, {"a_log", 1}, {"bias", 1}, {"temporal", 4}, {"source_slots", 1}});
    return op;
}

std::vector<TileSize> tileKdaDirect(const OpTilingContext &ctx, KdaChainDirectTiling &data)
{
    const auto &in = ctx.inputs;
    if (in.size() != 17u || in[0].shape.size() != 2 || in[1].shape.size() != 2 ||
        in[2].shape.size() != 3 || in[3].shape.size() != 3 || in[4].shape.size() != 2 ||
        in[5].shape.size() != 1 || in[6].shape.size() != 1 || in[7].shape.size() != 1 ||
        in[8].shape.size() != 1 || in[9].shape.size() != 1 || in[10].shape.size() != 1 ||
        in[11].shape.size() != 1 || in[12].shape.size() != 1 ||
        in[13].shape.size() != 3 || in[14].shape.size() != 4 ||
        in[15].shape.size() != 4 || in[16].shape.size() != 1) {
        throw std::runtime_error("Invalid kda_conv_recurrent_onorm_direct bindings");
    }
    const int64_t tokens = in[0].shape[0], batch = in[8].shape[0];
    const int64_t width = batch > 0 ? tokens / batch : 0;
    const int64_t convSlots = in[13].shape[0], stateSlots = in[14].shape[0];
    const int64_t qkvStride = in[0].shape[1];
    const int64_t betaFp32 = ctx.attrs.get<int64_t>("beta_fp32", 0);
    const bool fusedQkv = (qkvStride == 3336 && in[1].dtype == DType::BF16 && in[1].shape[1] == 3336);
    const bool betaValid = fusedQkv
        ? (betaFp32 == 0)
        : (in[1].shape[1] == 8 && ((betaFp32 == 0 && in[1].dtype == DType::BF16) ||
                                   (betaFp32 == 1 && in[1].dtype == DType::F32)));
    if (batch < 1 || tokens != batch * width || width < 2 || width > 8 ||
        in[0].dtype != DType::BF16 || (qkvStride != 3072 && !fusedQkv) ||
        in[1].shape[0] != tokens || !betaValid ||
        in[2].dtype != DType::BF16 || in[2].shape[0] != tokens || in[2].shape[1] != 8 || in[2].shape[2] != 128 ||
        in[3].dtype != DType::BF16 || in[3].shape[0] != tokens || in[3].shape[1] != 8 || in[3].shape[2] != 128 ||
        in[4].dtype != DType::BF16 || in[4].shape[0] != 4 || in[4].shape[1] != 3072 ||
        in[5].dtype != DType::BF16 || in[5].shape[0] != 128 ||
        in[6].dtype != DType::F32 || in[6].shape[0] != 8 ||
        in[7].dtype != DType::F32 || in[7].shape[0] != 1024 ||
        in[8].dtype != DType::I64 ||
        in[9].dtype != DType::I32 || in[9].shape[0] != batch ||
        in[10].dtype != DType::I32 || in[10].shape[0] != batch + 1 ||
        in[11].dtype != DType::I32 || in[11].shape[0] != tokens ||
        in[12].dtype != DType::U8 || in[12].shape[0] != batch ||
        in[13].dtype != DType::BF16 || convSlots <= 0 || convSlots > UINT32_MAX ||
        in[13].shape[1] != width + 2 || in[13].shape[2] != 3072 ||
        in[14].dtype != DType::F32 || stateSlots < tokens || stateSlots > UINT32_MAX ||
        in[14].shape[1] != 8 || in[14].shape[2] != 128 || in[14].shape[3] != 128) {
        throw std::runtime_error("Invalid Verify geometry");
    }
    const auto &temporal = in[15], &source = in[16];
    if (temporal.dtype != DType::F32 || temporal.shape[0] <= 0 ||
        temporal.shape[0] > UINT32_MAX || temporal.shape[1] != 8 || temporal.shape[2] != 128 ||
        temporal.shape[3] != 128 || source.dtype != DType::I64 || source.shape[0] != batch) {
        throw std::runtime_error("Invalid KDA committed state or source slot binding");
    }
    data.temporalSlots = static_cast<uint32_t>(temporal.shape[0]);
    data.chain = {uint32_t(batch), uint32_t(width), uint32_t(convSlots), uint32_t(stateSlots),
                  uint32_t(betaFp32), uint32_t(qkvStride)};
    data.phase = ctx.attrs.get<int64_t>("phase", 0);
    if (data.phase && (data.phase > 2 || batch != 1 || width < 2 || width > 8 || !fusedQkv)) {
        throw std::runtime_error("Invalid split KDA phase or geometry");
    }
    const uint16_t blocks = data.phase == 1 ? 32 : kdaChainBlocks(data.chain.batch);
    return {repeatedTile("normed", {tokens, 8, 128}, blocks),
            repeatedTile("conv_ref", {convSlots, width + 2, 3072}, blocks),
            repeatedTile("state_ref", {stateSlots, 8, 128, 128}, blocks)};
}
}  // namespace mk::operators

MK_REGISTER_VEC_OP(kda_conv_recurrent_onorm_direct, kda_conv_recurrent_onorm, 3,
                   KdaChainDirectTiling, defineKdaDirectSchema, tileKdaDirect);
