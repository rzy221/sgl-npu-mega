#include "common/register_macros.h"

namespace mk::operators {

struct MxGroupedProjectionTiling {
    uint32_t mode;
    uint32_t numExperts;
    uint32_t rows;
};

SchemaBuilder DefineMxGroupedProjection()
{
    auto op = schemaBuilder("mx_grouped_projection")
                  .inputs("x", "sc", "w", "ws", "cnt")
                  .outputs("y");
    AddRecyc(op, "y", {dim("x", 0), attr("n")}, DType::BF16);
    auto tile = op.outputTile("y").tileDims("row", "col");
    ReadsAll(tile, {{"x", 2}, {"sc", 3}, {"w", 3}, {"ws", 4}, {"cnt", 1}});
    return op;
}

std::vector<TileSize> TileMxGroupedProjection(const OpTilingContext &ctx, MxGroupedProjectionTiling &data)
{
    const auto &in = ctx.inputs;
    if (in.size() != 5 || in[0].shape.size() != 2 || in[1].shape.size() != 3 ||
        in[2].shape.size() != 3 || in[3].shape.size() != 4 || in[4].shape.size() != 1) {
        throw std::runtime_error("mx_grouped_projection invalid input count or ranks");
    }
    const int64_t rows = in[0].shape[0];
    const int64_t k = in[0].shape[1];
    const int64_t n = ctx.attrs.get<int64_t>("n", 0);
    const int64_t sparse = ctx.attrs.get<int64_t>("sparse", 0);
    const int64_t experts = in[2].shape[0];
    const bool validScaleDtype = (in[1].dtype == DType::U8 || in[1].dtype == DType::FP8_E8M0) &&
                                 (in[3].dtype == DType::U8 || in[3].dtype == DType::FP8_E8M0);
    const bool validShape = ((k == 4096 && n == 512) || (k == 256 && n == 4096)) &&
                            experts > 0 &&
                            ((sparse == 1 && rows >= 8 && rows <= 64 && (rows % 8) == 0 && in[4].shape[0] == experts * 2) ||
                             (sparse == 0 && rows >= 8 && rows <= 1024 && (rows % 8) == 0 && in[4].shape[0] == experts));
    if (!validScaleDtype || !validShape ||
        in[0].dtype != DType::FP8_E4M3 || in[2].dtype != DType::FP8_E4M3 || in[4].dtype != DType::I64 ||
        in[1].shape[0] != rows || in[1].shape[1] != k / 64 || in[1].shape[2] != 2 ||
        in[2].shape[1] != n || in[2].shape[2] != k ||
        in[3].shape[0] != experts || in[3].shape[1] != n || in[3].shape[2] != k / 64 || in[3].shape[3] != 2) {
        throw std::runtime_error("mx_grouped_projection invalid input shape, dtype, or routing window");
    }
    const uint32_t mode = (sparse ? 0U : 2U) + (k == 4096 ? 0U : 1U);
    data = {mode, static_cast<uint32_t>(experts), static_cast<uint32_t>(rows)};
    return {repeatedTile("y", {rows, n}, 32)};
}

}  // namespace mk::operators

MK_REGISTER_CUBE_OP(mx_grouped_projection, mx_grouped_projection, 1,
                    MxGroupedProjectionTiling, DefineMxGroupedProjection, TileMxGroupedProjection);
