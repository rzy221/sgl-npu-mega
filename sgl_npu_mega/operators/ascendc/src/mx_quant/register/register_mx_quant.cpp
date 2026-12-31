#include "common/register_macros.h"

namespace mk::operators {

struct RmsDualMxTiling {
    float eps;
    uint32_t rows, tilesPerRow;
};

SchemaBuilder DefineRmsDualMx()
{
    auto op = schemaBuilder("rms_dual_mx_quant").inputs("x", "weight")
        .outputs("norm_bf16", "shared", "shared_scale", "routed", "routed_scale");
    AddDualMxOutputs(op, dim("x", 0), dim("x", 1), {{"x", 2}, {"weight", 1}});
    return op;
}

std::vector<TileSize> TileRmsDualMx(const OpTilingContext &ctx, RmsDualMxTiling &data)
{
    const int64_t blocks = ctx.attrs.get<int64_t>("blocks", 0);
    data.eps = static_cast<float>(ctx.attrs.get<double>("eps", 0.0));
    if (!std::isnormal(data.eps) || data.eps <= 0 ||
        ctx.inputs.size() != 2 || ctx.inputs[0].dtype != DType::BF16 || ctx.inputs[1].dtype != DType::BF16 ||
        ctx.inputs[0].shape.size() != 2 || ctx.inputs[0].shape[1] != 4096 ||
        ctx.inputs[1].shape.size() != 1 || ctx.inputs[1].shape[0] != 4096) {
        throw std::runtime_error("rms_dual_mx_quant invalid input shape, dtype, or epsilon");
    }
    const int64_t rows = ctx.inputs[0].shape[0];
    if (rows <= 0 || rows > 128) throw std::runtime_error("rms_dual_mx_quant rows must be in 1..128");
    // For large batches (rows >= 16), prefer full-row/half-row core mapping to avoid 4x redundant 4096-col RMS reductions and HBM rereads.
    uint32_t tilesPerRow = 4u;
    if (rows >= 16 && blocks <= rows) tilesPerRow = 1u;
    else if (rows >= 16 && blocks <= rows * 2) tilesPerRow = 2u;
    else if (blocks > rows * 4 && blocks <= rows * 8 && blocks <= 64) tilesPerRow = 8u;
    if (blocks <= 0 || blocks > 64 || blocks > rows * static_cast<int64_t>(tilesPerRow)) {
        throw std::runtime_error("rms_dual_mx_quant blocks out of range");
    }
    data.rows = uint32_t(rows);
    data.tilesPerRow = tilesPerRow;
    return DualMxTiles(rows, blocks, 4096);
}

struct ClippedSwigluMxTiling {
    uint32_t rows;
};

SchemaBuilder DefineClippedSwigluMx()
{
    auto op = schemaBuilder("clipped_swiglu_mx_quant").inputs("x").outputs("q", "scale");
    const auto rows = dim("x", 0);
    AddRecyc(op, "q", {rows, CVal(256)}, DType::FP8_E4M3);
    AddRecyc(op, "scale", {rows, CVal(4), CVal(2)}, DType::FP8_E8M0);
    auto tQ = op.outputTile("q").tileDims("row", "col");
    auto tS = op.outputTile("scale").tileDims("row", "col", "pair");
    ReadsAll(tQ, {{"x", 2}});
    ReadsAll(tS, {{"x", 2}});
    return op;
}

std::vector<TileSize> TileClippedSwigluMx(const OpTilingContext &ctx, ClippedSwigluMxTiling &data)
{
    if (ctx.inputs.size() != 1 || ctx.inputs[0].dtype != DType::BF16 ||
        ctx.inputs[0].shape.size() != 2 || ctx.inputs[0].shape[1] != 512) {
        throw std::runtime_error("clipped_swiglu_mx_quant input must be [rows, 512] BF16");
    }
    const int64_t rows = ctx.inputs[0].shape[0], blocks = ctx.attrs.get<int64_t>("blocks", 0);
    if (rows <= 0 || rows > 1024 || blocks <= 0 || blocks > 64 || blocks > rows) {
        throw std::runtime_error("clipped_swiglu_mx_quant rows or blocks out of range");
    }
    data.rows = uint32_t(rows);
    return {repeatedTile("q", {rows, 256}, blocks), repeatedTile("scale", {rows, 4, 2}, blocks)};
}
}  // namespace mk::operators

MK_REGISTER_VEC_OP(rms_dual_mx_quant, mx_quant, 5,
                   RmsDualMxTiling, DefineRmsDualMx, TileRmsDualMx);
MK_REGISTER_VEC_OP(clipped_swiglu_mx_quant, mx_quant, 2,
                   ClippedSwigluMxTiling, DefineClippedSwigluMx, TileClippedSwigluMx);
