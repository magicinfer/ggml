#include "op_tensor.h"
#include "common.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

/**
 * @brief Computes the byte span of a ggml tensor.
 *
 * Follows the scalar and block-quantized span formulas of ggml_nbytes,
 * including gaps within strided layouts. Checks dimensions and arithmetic for
 * overflow before calculating the span.
 *
 * @param tensor The tensor metadata to inspect.
 * @param size The output storage span in bytes.
 * @return True on success, false if metadata is invalid or size arithmetic
 * overflows.
 */
bool ggml_allspark_nbytes(const ggml_tensor * tensor, size_t & size) {
    size = 0;
    if (!tensor || tensor->type < 0 || tensor->type >= GGML_TYPE_COUNT) {
        return false;
    }
    for (int i = 0; i < GGML_MAX_DIMS; i++) {
        if (tensor->ne[i] < 0) {
            return false;
        }
    }
    for (int i = 0; i < GGML_MAX_DIMS; i++) {
        if (tensor->ne[i] == 0) {
            return true;
        }
    }
    const size_t type_size = ggml_type_size(tensor->type);
    const size_t block_size = ggml_blck_size(tensor->type);
    if (!type_size || !block_size) {
        return false;
    }
    size_t elements = 1;
    for (int i = 0; i < GGML_MAX_DIMS; i++) {
        if ((uint64_t) tensor->ne[i] > SIZE_MAX / elements) {
            return false;
        }
        elements *= (size_t) tensor->ne[i];
    }
    // Match ggml_nbytes, including permuted block-quantized layouts.
    int first_dim = 0;
    if (block_size == 1) {
        size = type_size;
    } else {
        if (tensor->nb[0] && (uint64_t) tensor->ne[0] > SIZE_MAX / tensor->nb[0]) {
            return false;
        }
        size = (size_t) tensor->ne[0] * tensor->nb[0] / block_size;
        first_dim = 1;
    }
    for (int i = first_dim; i < GGML_MAX_DIMS; i++) {
        const uint64_t count = tensor->ne[i] - 1;
        if (tensor->nb[i] && count > (SIZE_MAX - size) / tensor->nb[i]) {
            return false;
        }
        size += (size_t) count * tensor->nb[i];
    }
    return true;
}

/**
 * @brief Maps a supported ggml scalar type to its ACLIB data type.
 *
 * @param type The ggml tensor type.
 * @return The corresponding ACLIB type, or kDefault for an unsupported type.
 */
allspark::aclib::DataType ggml_allspark_dtype(ggml_type type) {
    using allspark::aclib::DataType;
    switch (type) {
        case GGML_TYPE_F32:  return DataType::kFloat32;
        case GGML_TYPE_F16:  return DataType::kFloat16;
        case GGML_TYPE_BF16: return DataType::kBfloat16;
        case GGML_TYPE_I8:   return DataType::kInt8;
        case GGML_TYPE_I16:  return DataType::kInt16;
        case GGML_TYPE_I32:  return DataType::kInt32;
        case GGML_TYPE_I64:  return DataType::kInt64;
        default:             return DataType::kDefault;
    }
}

/**
 * @brief Proves that successively wider strides separate storage units.
 *
 * @param tensor Validated nonempty tensor with a representable byte span.
 * @return True for disjoint units, false if the test is inconclusive.
 */
static bool ggml_allspark_disjoint_strides(const ggml_tensor * tensor) {
    std::array<int, GGML_MAX_DIMS> axes = { 0, 1, 2, 3 };
    std::sort(axes.begin(), axes.end(), [tensor](int a, int b) { return tensor->nb[a] < tensor->nb[b]; });
    const int64_t block = ggml_blck_size(tensor->type);
    size_t span = ggml_type_size(tensor->type);
    for (int axis : axes) {
        const int64_t count = axis == 0 ? tensor->ne[0] / block : tensor->ne[axis];
        if (count > 1) {
            if (tensor->nb[axis] < span) {
                return false;
            }
            span += (count - 1) * tensor->nb[axis];
        }
    }
    return true;
}

/**
 * @brief Checks whether a tensor layout can be represented by ACLIB.
 *
 * Validates the byte span and element-aligned strides. When overlap checking
 * is requested, sorting axes allows permutations and gaps but rejects overlap.
 *
 * @param tensor The tensor metadata to inspect.
 * @param element_size The size of one scalar element in bytes.
 * @param span_bytes The output storage span in bytes.
 * @param check_overlap Whether to reject internally overlapping elements.
 * @return True for a valid, nonempty layout, false otherwise.
 */
static bool ggml_allspark_valid_tensor(const ggml_tensor * tensor, size_t element_size, size_t & span_bytes, bool check_overlap) {
    if (!ggml_allspark_nbytes(tensor, span_bytes) || !span_bytes || span_bytes > INT64_MAX) {
        return false;
    }
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (tensor->nb[i] % element_size || tensor->nb[i] / element_size > INT64_MAX ||
            tensor->ne[i] <= 0) {
            return false;
        }
    }
    if (!check_overlap) {
        return true;
    }
    return ggml_allspark_disjoint_strides(tensor);
}

/**
 * @brief Bounds both the addressed span and the packed representation.
 *
 * @param tensor Tensor with scalar or whole-block strides.
 * @param write Require disjoint storage units for a writable view.
 * @param span Byte span used for alias checks.
 * @return False on overflow, incomplete blocks or invalid view bounds.
 */
bool ggml_allspark_storage_layout(const ggml_tensor * tensor, bool write, size_t & span) {
    if (!tensor || tensor->type < 0 || tensor->type >= GGML_TYPE_COUNT) {
        return false;
    }
    const int64_t block = ggml_blck_size(tensor->type);
    const size_t bytes = ggml_type_size(tensor->type);
    const size_t alignment = block == 1 ? bytes : 1;
    if (!block || !bytes || tensor->ne[0] % block || (block > 1 && tensor->nb[0] != bytes) ||
        !ggml_allspark_valid_tensor(tensor, alignment, span, write)) {
        return false;
    }
    int64_t count = 1;
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (tensor->ne[i] > INT64_MAX / count) {
            return false;
        }
        count *= tensor->ne[i];
    }
    const uintptr_t address = (uintptr_t) tensor->data;
    if ((uint64_t) (count / block) > INT64_MAX / bytes || address % alignment || address > UINTPTR_MAX - span) {
        return false;
    }
    if (tensor->view_src) {
        size_t capacity;
        if (!ggml_allspark_nbytes(tensor->view_src, capacity) || tensor->view_offs > capacity ||
            span > capacity - tensor->view_offs || tensor->view_offs % alignment) {
            return false;
        }
    }
    return true;
}

/**
 * @brief Checks the scalar types shared by the floating-point kernels.
 *
 * @param type The ggml operand type.
 * @return True for F32, F16 or BF16.
 */
static bool ggml_allspark_is_float(ggml_type type) {
    return type == GGML_TYPE_F32 || type == GGML_TYPE_F16 || type == GGML_TYPE_BF16;
}

/**
 * @brief Checks the rotation window and the four position planes of IMROPE.
 *
 * @param dst Node with ggml byte strides and an optional frequency vector.
 * @param plan Receives checked spans and the compact ACLIB layouts.
 * @return False for invalid parameters, views or unsafe output aliases.
 */
bool ggml_allspark_prepare_rope(const ggml_tensor * dst, ggml_allspark_rope_plan & plan) {
    if (!dst || dst->op != GGML_OP_ROPE || !ggml_allspark_is_float(dst->type) ||
        !dst->src[0] || !dst->src[1] || dst->src[3]) {
        return false;
    }

    const auto * x = dst->src[0];
    const auto * pos = dst->src[1];
    const auto * freq = dst->src[2];
    const size_t bytes = ggml_type_size(dst->type);
    if (x->type != dst->type || !ggml_are_same_shape(x, dst) || x->nb[0] != bytes || dst->nb[0] != bytes ||
        !ggml_allspark_storage_layout(x, false, plan.spans[0]) ||
        !ggml_allspark_storage_layout(dst, true, plan.spans[3])) {
        return false;
    }

    const int64_t dim = x->ne[0], heads = x->ne[1], tokens = x->ne[2], batches = x->ne[3];
    plan.rotary_dim = ggml_get_op_params_i32(dst, 1);
    plan.mode       = ggml_get_op_params_i32(dst, 2);
    plan.offset     = ggml_get_op_params_i32(dst, 15);
    const bool vision = plan.mode == GGML_ROPE_TYPE_VISION;
    const bool multi = plan.mode == GGML_ROPE_TYPE_IMROPE || plan.mode == GGML_ROPE_TYPE_MROPE || vision;
    if ((!multi && plan.mode != GGML_ROPE_TYPE_NORMAL && plan.mode != GGML_ROPE_TYPE_NEOX) ||
        ((plan.mode == GGML_ROPE_TYPE_MROPE || vision) && dst->type != GGML_TYPE_F32) ||
        (vision && (plan.offset != 0 || plan.rotary_dim != dim / 2)) ||
        dim % 2 || plan.rotary_dim <= 0 || plan.rotary_dim % 2 || plan.offset < 0 || plan.offset % 2 ||
        plan.offset > dim - plan.rotary_dim || ggml_nelements(x) > INT64_MAX / (int64_t) sizeof(float)) {
        return false;
    }

    const int64_t pairs = vision ? dim / 2 : plan.rotary_dim / 2;
    if (pos->type != GGML_TYPE_I32 || !ggml_is_vector(pos) || pos->nb[0] != sizeof(int32_t) ||
        pos->ne[0] != tokens * (multi ? 4 : 1) || !ggml_allspark_storage_layout(pos, false, plan.spans[1]) ||
        (freq && (freq->type != GGML_TYPE_F32 || freq->nb[0] != sizeof(float) || freq->ne[0] < pairs ||
                  !ggml_allspark_storage_layout(freq, false, plan.spans[2])))) {
        return false;
    }
    if (multi) {
        plan.period = 0;
        for (int i = 0; i < GGML_MROPE_SECTIONS; ++i) {
            const int length = ggml_get_op_params_i32(dst, 11 + i);
            if (length < 0 || (i < 3 && length > INT32_MAX / 3)) {
                return false;
            }
            plan.sections[i] = length;
            plan.period += length;
        }
        if (plan.period <= plan.sections[3] || plan.period > dim || plan.period > INT32_MAX) {
            return false;
        }
    }

    for (int i = 0; i < 3; ++i) {
        const auto * src = dst->src[i];
        if (src && dst->data && src->data &&
            ggml_allspark_ranges_overlap(dst->data, plan.spans[3], src->data, plan.spans[i]) &&
            !(i == 0 && dst->data == x->data && ggml_are_same_stride(x, dst))) {
            return false;
        }
    }

    // Keep untouched low-precision channels out of both casts.
    plan.width = plan.offset == 0 && dst->type == GGML_TYPE_F32 ? dim : plan.rotary_dim;
    plan.dense = {};
    plan.dense.append(batches, tokens * heads * plan.width);
    plan.dense.append(tokens, heads * plan.width);
    plan.dense.append(heads * plan.width, 1);
    plan.coefficients = {};
    plan.coefficients.append(batches, 0);
    plan.coefficients.append(tokens, pairs);
    plan.coefficients.append(pairs, 1);
    return true;
}

/**
 * @brief Plans a logical copy without relying on allocated data pointers.
 *
 * @param dst CPY node, including the self-reference used by ggml_cast.
 * @param plan Storage count, conversion and alias information.
 * @return True for supported source and destination layouts.
 */
bool ggml_allspark_prepare_cpy(const ggml_tensor * dst, ggml_allspark_cpy_plan & plan) {
    if (!dst || !dst->src[0] || dst->src[2] || dst->src[3]) {
        return false;
    }
    const auto * src = dst->src[0];
    // A copied graph may omit the ggml_cast self-reference.
    const auto * target = dst->src[1] ? dst->src[1] : dst;
    if (target == dst && (dst->view_src || !ggml_are_same_shape(src, dst))) {
        return false;
    }
    size_t in_span, out_span;
    const bool empty = ggml_is_empty(dst);
    if (empty) {
        if (!ggml_is_empty(src) || !ggml_allspark_nbytes(src, in_span) || !ggml_allspark_nbytes(dst, out_span)) {
            return false;
        }
    } else if (!ggml_allspark_storage_layout(src, false, in_span) || !ggml_allspark_storage_layout(dst, true, out_span)) {
        return false;
    }
    if (ggml_nelements(src) != ggml_nelements(dst) || target->type != dst->type ||
        !ggml_are_same_shape(target, dst) || !ggml_are_same_stride(target, dst) ||
        (target->data && dst->data && target->data != dst->data)) {
        return false;
    }
    if (target == dst && !ggml_is_contiguous(dst)) {
        return false;
    }
    plan.raw = src->type == dst->type;
    plan.count = ggml_nelements(dst) / ggml_blck_size(dst->type);
    plan.bytes = ggml_type_size(dst->type);
    plan.overlap = !empty && src->data && dst->data && ggml_allspark_ranges_overlap(src->data, in_span, dst->data, out_span);
    plan.clamp = !plan.raw && dst->type == GGML_TYPE_F8_E4M3;
    plan.decode = (src->type == GGML_TYPE_Q4_0 || src->type == GGML_TYPE_Q4_1 || src->type == GGML_TYPE_Q8_0) && dst->type == GGML_TYPE_F32;
    if (plan.raw) {
        return true;
    }
    if (plan.decode) {
        // The CPU decoder writes full blocks unless the destination is dense.
        return (uintptr_t) src->data % 2 == 0 && src->view_offs % 2 == 0 &&
               (src->nb[1] | src->nb[2] | src->nb[3]) % 2 == 0 &&
               dst->nb[0] == sizeof(float) && (dst->ne[0] % 32 == 0 || ggml_is_contiguous(dst));
    }
    const auto fp = [](ggml_type type) {
        return ggml_allspark_is_float(type) || type == GGML_TYPE_F8_E4M3;
    };
    return (fp(src->type) && fp(dst->type)) ||
           (src->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_I32) ||
           (src->type == GGML_TYPE_I32 && dst->type == GGML_TYPE_F32);
}

/**
 * @brief Checks dot types, grouped batches and disjoint F32 output storage.
 *
 * @param dst Matrix product with an optional F32 left scale.
 * @param plan Broadcast factors, tile limits and activation precision.
 * @return True if the dot product can be submitted as F32 Mm.
 */
bool ggml_allspark_prepare_mm(const ggml_tensor * dst, ggml_allspark_mm_plan & plan) {
    if (!dst || !dst->src[0] || !dst->src[1] || dst->src[3] || dst->type != GGML_TYPE_F32) {
        return false;
    }
    const auto * a = dst->src[0];
    const auto * b = dst->src[1];
    size_t out_span;
    const bool iq4 = a->type == GGML_TYPE_IQ4_NL;
    const bool q8 = a->type == GGML_TYPE_Q8_0 && (b->type == GGML_TYPE_Q8_0 || b->type == GGML_TYPE_F32);
    const bool quantized = q8 || (iq4 && b->type == GGML_TYPE_F32);
    if ((!quantized && (!ggml_allspark_is_float(a->type) || !ggml_allspark_is_float(b->type))) ||
        (a->type == GGML_TYPE_BF16 && b->type == GGML_TYPE_F16) ||
        a->nb[0] != ggml_type_size(a->type) || b->nb[0] != ggml_type_size(b->type) || ggml_is_transposed(a) ||
        !ggml_allspark_storage_layout(dst, true, out_span) || !ggml_is_contiguous(dst) ||
        a->ne[0] < 0 || a->ne[0] != b->ne[0] || dst->ne[0] != a->ne[1] || dst->ne[1] != b->ne[1]) {
        return false;
    }
    if (quantized && (a->ne[0] <= 0 || a->ne[0] % 32)) return false;
    if (quantized) {
        // Every quantized row starts with an F16 block scale.
        for (const auto * src : { a, b }) {
            if (src->type == GGML_TYPE_F32) continue;
            if ((uintptr_t(src->data) | src->view_offs | src->nb[1] | src->nb[2] | src->nb[3]) % sizeof(ggml_fp16_t)) return false;
        }
    }
    if (const auto * scale = dst->src[2]) {
        size_t scale_span;
        if (scale->type != GGML_TYPE_F32 || (!ggml_is_scalar(scale) &&
            (!ggml_is_vector(scale) || scale->ne[0] != a->ne[1])) ||
            !ggml_allspark_storage_layout(scale, false, scale_span)) return false;
    }
    for (int i = 2; i < GGML_MAX_DIMS; ++i) {
        if (a->ne[i] <= 0 || b->ne[i] != dst->ne[i] || b->ne[i] % a->ne[i]) {
            return false;
        }
    }
    const auto acc = ggml_prec_get_acc(dst);
    const auto prec = ggml_prec_get_src(dst, 1);
    if ((acc != GGML_PREC_UNDEFINED && acc != GGML_PREC_F32 && acc != GGML_PREC_F16 && acc != GGML_PREC_BF16) ||
        (prec != GGML_PREC_UNDEFINED && prec != GGML_PREC_F32 && prec != GGML_PREC_BF16 &&
         prec != GGML_PREC_F16 && prec != GGML_PREC_Q8 && prec != GGML_PREC_Q4)) {
        return false;
    }
    plan = {};
    if (a->ne[0] == 0) {
        return !dst->view_src;
    }
    for (const auto * src : { a, b }) {
        size_t span;
        if (!ggml_allspark_storage_layout(src, false, span) ||
            (dst->view_src && (dst->view_src == src || dst->view_src == src->view_src)) ||
            (dst->data && src->data && ggml_allspark_ranges_overlap(src->data, span, dst->data, out_span))) {
            return false;
        }
    }
    plan.r2 = b->ne[2] / a->ne[2];
    plan.r3 = b->ne[3] / a->ne[3];
    plan.round_bf16 = a->type == GGML_TYPE_BF16 && b->type == GGML_TYPE_F32 && prec != GGML_PREC_F32;
    // IQ4_NL needs 16 indices, 32 lookup values, one scale and 32 outputs per block.
    const int64_t tile_floats = 8 * 1024 * 1024 / sizeof(float);
    const int64_t rows = std::max<int64_t>(1, iq4 ? tile_floats / (16 + 32 + 1 + 32) / (a->ne[0] / 32)
                                                  : tile_floats / a->ne[0]);
    plan.tile_m = a->type == GGML_TYPE_F32 ? a->ne[1] : std::min(a->ne[1], rows);
    plan.tile_n = b->type == GGML_TYPE_F32 && !plan.round_bf16 ? b->ne[1] : std::min(b->ne[1], rows);
    return a->ne[0] <= INT64_MAX / 4 / std::max(plan.tile_m, plan.tile_n);
}

/**
 * @brief Checks non-quantized binary types before binding ACLIB tensors.
 *
 * A wider ADD output alone cannot prevent rounding to the input type.
 *
 * @param tensor The binary destination with two valid sources.
 * @return True if the operand types are supported.
 */
static bool ggml_allspark_supports_binary_types(const ggml_tensor * tensor) {
    const ggml_type src0 = tensor->src[0]->type;
    const ggml_type src1 = tensor->src[1]->type;
    if (!ggml_allspark_is_float(src0) || (src1 != src0 && src1 != GGML_TYPE_F32)) {
        return false;
    }

    switch (tensor->op) {
        case GGML_OP_ADD:
            return tensor->type == src0 || (src1 == GGML_TYPE_F32 && tensor->type == GGML_TYPE_F32);
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
            return tensor->type == src0;
        default:
            return false;
    }
}

/**
 * @brief Checks interleaved writes that fail the stride test.
 *
 * Sort contiguous runs by address, falling back to individual elements
 * when the innermost axis has gaps. Reads need no such restriction.
 *
 * @param tensor Scalar output with validated dimensions and strides.
 * @param span Addressed byte span, including gaps.
 * @return True if no two output elements share storage.
 */
static bool ggml_allspark_disjoint_writes(const ggml_tensor * tensor, size_t span) {
    const size_t bytes = ggml_type_size(tensor->type);
    const size_t count = ggml_nelements(tensor);
    if (count > span / bytes) {
        return false;
    }
    const size_t width = tensor->nb[0] == bytes ? tensor->ne[0] : 1;
    std::vector<size_t> starts;
    if (count / width > starts.max_size()) {
        return false;
    }
    try {
        starts.reserve(count / width);
        for (size_t i = 0; i < count; i += width) {
            size_t offset = 0;
            size_t index = i;
            for (int axis = 0; axis < GGML_MAX_DIMS; ++axis) {
                offset += index % tensor->ne[axis] * tensor->nb[axis];
                index /= tensor->ne[axis];
            }
            starts.push_back(offset);
        }
    } catch (const std::bad_alloc &) {
        return false;
    }
    std::sort(starts.begin(), starts.end());
    for (size_t i = 1; i < starts.size(); ++i) {
        if (starts[i] - starts[i - 1] < width * bytes) {
            return false;
        }
    }
    return true;
}

/**
 * @brief Constructs the strided destination shared by ACC and SET.
 *
 * Both operations encode three byte strides, an offset and an in-place
 * flag. Read rows may overlap. Only ambiguous write layouts need sorting.
 *
 * @param dst ACC or SET with a contiguous base and a row-wise patch.
 * @param target Unbound view of the patch region within dst.
 * @return True if the layout is supported before or after allocation.
 */
bool ggml_allspark_prepare_patch(const ggml_tensor * dst, ggml_tensor & target) {
    if (!dst || !dst->src[0] || !dst->src[1] || (dst->op != GGML_OP_ACC && dst->op != GGML_OP_SET) ||
        (dst->type != GGML_TYPE_F32 && !(dst->op == GGML_OP_SET && dst->type == GGML_TYPE_I32))) {
        return false;
    }
    const auto * base = dst->src[0];
    const auto * patch = dst->src[1];
    const size_t bytes = ggml_type_size(dst->type);
    const int32_t offset = ggml_get_op_params_i32(dst, 3);
    const int32_t inplace = ggml_get_op_params_i32(dst, 4);
    size_t span, capacity;
    if (base->type != dst->type || patch->type != dst->type || !ggml_are_same_shape(base, dst) ||
        !ggml_is_contiguous(base) || !ggml_is_contiguous(dst) || patch->nb[0] != bytes ||
        (inplace != 0 && inplace != 1) || offset < 0 || offset >= (1 << 30) || offset % bytes ||
        !ggml_allspark_storage_layout(base, true, span) || !ggml_allspark_storage_layout(dst, true, capacity) ||
        size_t(offset) > capacity) {
        return false;
    }

    target = *patch;
    target.data = nullptr;
    target.view_src = nullptr;
    target.view_offs = offset;
    for (int axis = 1; axis < GGML_MAX_DIMS; ++axis) {
        const int32_t stride = ggml_get_op_params_i32(dst, axis - 1);
        if (stride < 0 || stride % bytes || patch->nb[axis] % bytes) {
            return false;
        }
        target.nb[axis] = stride;
    }
    if (ggml_is_empty(patch)) {
        return true;
    }
    return ggml_allspark_storage_layout(patch, false, span) &&
           ggml_allspark_storage_layout(&target, false, span) && span <= capacity - target.view_offs &&
           ggml_nelements(patch) <= ggml_nelements(base) &&
           (ggml_allspark_disjoint_strides(&target) || ggml_allspark_disjoint_writes(&target, span));
}

/**
 * @brief Validates binary element-wise metadata and computes the operand byte spans.
 *
 * Checks scalar type mappings and ggml repetition rules, including whether a
 * repeated axis can be split without overflowing its element stride.
 *
 * @param tensor The binary destination tensor with its two sources.
 * @param plan The operand types, element sizes and storage spans to fill.
 * @return True if the operand layouts are supported, false otherwise.
 */
static bool ggml_allspark_validate_binary_layout(const ggml_tensor * tensor, ggml_allspark_binary_plan & plan) {
    if (!tensor || !tensor->src[0] || !tensor->src[1]) {
        return false;
    }
    const ggml_tensor * a = tensor->src[0];
    const ggml_tensor * b = tensor->src[1];
    if (tensor->src[2] || !ggml_allspark_supports_binary_types(tensor)) {
        return false;
    }
    const std::array<const ggml_tensor *, 3> tensors = { a, b, tensor };
    for (size_t i = 0; i < tensors.size(); ++i) {
        plan.dtypes[i] = ggml_allspark_dtype(tensors[i]->type);
        plan.element_sizes[i] = ggml_type_size(tensors[i]->type);
        if (!ggml_allspark_valid_tensor(tensors[i], plan.element_sizes[i], plan.span_bytes[i], false)) {
            return false;
        }
        plan.pack[i] = !ggml_allspark_disjoint_strides(tensors[i]);
        if (plan.pack[i] && !ggml_allspark_storage_layout(tensors[i], false, plan.span_bytes[i])) {
            return false;
        }
    }
    if (!ggml_are_same_shape(a, tensor) || !ggml_can_repeat(b, a) ||
        (plan.pack[2] && !ggml_allspark_disjoint_writes(tensor, plan.span_bytes[2]))) {
        return false;
    }
    // Packed submissions use a separate result until all input reads finish.
    plan.pack[2] = plan.pack[0] || plan.pack[1] || plan.pack[2];
    for (int i = ggml_n_dims(tensor) - 1; i >= 0; --i) {
        if (a->ne[i] > b->ne[i] && b->ne[i] > 1) {
            for (size_t j = 0; j < tensors.size(); ++j) {
                const int64_t stride = tensors[j]->nb[i] / plan.element_sizes[j];
                if (stride > INT64_MAX / b->ne[i]) {
                    return false;
                }
            }
        }
    }
    return true;
}

/**
 * @brief Identifies the layouts supported by both graph and in-place dispatch.
 *
 * @param dst Binary destination with two sources.
 * @return True for contiguous F32 operands of the same shape.
 */
bool ggml_allspark_dense_f32_binary(const ggml_tensor * dst) {
    for (const auto * t : { dst->src[0], dst->src[1] }) {
        if (t->type != GGML_TYPE_F32 || !ggml_are_same_shape(dst, t) || !ggml_is_contiguous(t)) {
            return false;
        }
    }
    return dst->type == GGML_TYPE_F32 && ggml_is_contiguous(dst);
}

/**
 * @brief Classifies the destination against each validated input range.
 *
 * @param dst Binary node in ggml operand order.
 * @param device Device owning the three tensors.
 * @param spans Byte spans including any stride gaps.
 * @param route Direct, in-place or staged dispatch for this binding.
 * @return False for invalid storage.
 */
bool ggml_allspark_check_binary_storage(const ggml_tensor * dst, int device, const std::array<size_t, 3> & spans,
        ggml_allspark_binary_route & route) {
    const ggml_tensor * tensors[] = { dst->src[0], dst->src[1], dst };
    for (size_t i = 0; i < spans.size(); ++i) {
        const auto * t = tensors[i];
        const size_t alignment = ggml_is_quantized(t->type) ? sizeof(ggml_fp16_t) : ggml_type_size(t->type);
        if (!ggml_allspark_tensor_storage(t, device, spans[i]) || (uintptr_t) t->data % alignment) {
            GGML_LOG_ERROR("AllSpark: invalid operand %zu for %s on device %d\n", i, dst->name, device);
            return false;
        }
    }

    const bool overlap0 = ggml_allspark_ranges_overlap(dst->data, spans[2], tensors[0]->data, spans[0]);
    const bool overlap1 = ggml_allspark_ranges_overlap(dst->data, spans[2], tensors[1]->data, spans[1]);
    if (!overlap0 && !overlap1) {
        route = GGML_ALLSPARK_BINARY_DIRECT;
        return true;
    }

    const auto exact = [&](size_t i) {
        const auto * src = tensors[i];
        return dst->buffer == src->buffer && dst->data == src->data && spans[2] == spans[i] &&
            ggml_are_same_layout(dst, src);
    };
    if (exact(0)) {
        // Preserve the original right operand if the in-place update would overwrite it.
        route = overlap1 && !exact(1) ? GGML_ALLSPARK_BINARY_SNAPSHOT : GGML_ALLSPARK_BINARY_SELF_0;
        return true;
    }
    // Only commutative operations can swap the two ACLIB inputs.
    if ((dst->op == GGML_OP_ADD || dst->op == GGML_OP_MUL) && !overlap0 && exact(1) &&
        ggml_allspark_dense_f32_binary(dst)) {
        route = GGML_ALLSPARK_BINARY_SELF_1;
        return true;
    }
    route = GGML_ALLSPARK_BINARY_STAGED;
    return true;
}

/**
 * @brief Preflights binary layouts and storage without building ACLIB descriptors.
 *
 * @param dst Allocated ADD or MUL node.
 * @param device Expected device for this submission.
 * @param route Selected writeback for the validated operands.
 * @return True when the original bindings have a valid execution path.
 */
bool ggml_allspark_validate_binary_binding(const ggml_tensor * dst, int device, ggml_allspark_binary_route & route) {
    ggml_allspark_binary_plan plan;
    const bool quantized = dst->op == GGML_OP_ADD && dst->src[0] && ggml_is_quantized(dst->src[0]->type);
    const bool valid = quantized ? ggml_allspark_prepare_binary(dst, plan) : ggml_allspark_validate_binary_layout(dst, plan);
    if (!valid || !ggml_allspark_check_binary_storage(dst, device, plan.span_bytes, route)) {
        return false;
    }
    if (plan.pack[2]) {
        route = GGML_ALLSPARK_BINARY_STAGED;
    }
    return true;
}

/**
 * @brief Prepares the layouts used to execute a binary element-wise node.
 *
 * After validation, splits repeated non-singleton dimensions into repeat and
 * original axes for ACLIB broadcasting. Quantized ADD binds each batch
 * separately and only needs byte spans and storage alignment here.
 *
 * @param tensor The binary destination tensor with its two sources.
 * @param plan The output plan containing layouts, spans and type information.
 * @return True if the layouts were prepared successfully, false otherwise.
 */
bool ggml_allspark_prepare_binary(const ggml_tensor * tensor, ggml_allspark_binary_plan & plan) {
    plan.pack = {};
    if (tensor && tensor->op == GGML_OP_ADD && tensor->src[0] && ggml_is_quantized(tensor->src[0]->type)) {
        const auto * a = tensor->src[0];
        const auto * b = tensor->src[1];
        if (!ggml_allspark_is_float(tensor->type)) return false;
        // The scale and optional minimum require half alignment.
        plan.element_sizes = { sizeof(ggml_fp16_t), sizeof(float), ggml_type_size(tensor->type) };
        return (a->type == GGML_TYPE_Q8_0 || a->type == GGML_TYPE_Q4_0 || a->type == GGML_TYPE_Q4_1) &&
               b && b->type == GGML_TYPE_F32 && !tensor->src[2] && !tensor->view_src &&
               ggml_are_same_shape(a, b) && ggml_are_same_shape(a, tensor) &&
               b->nb[0] == sizeof(float) && ggml_is_contiguous(tensor) &&
               (a->view_offs | a->nb[1] | a->nb[2] | a->nb[3]) % sizeof(ggml_fp16_t) == 0 &&
               ggml_allspark_storage_layout(a, true, plan.span_bytes[0]) &&
               ggml_allspark_storage_layout(b, true, plan.span_bytes[1]) &&
               ggml_allspark_storage_layout(tensor, true, plan.span_bytes[2]);
    }
    if (!ggml_allspark_validate_binary_layout(tensor, plan)) {
        return false;
    }
    const ggml_tensor * a = tensor->src[0];
    const ggml_tensor * b = tensor->src[1];
    const std::array<const ggml_tensor *, 3> tensors = { a, b, tensor };
    // All three descriptors use the same axes; the repeated input broadcasts the new axis.
    plan.layouts = {};
    for (int i = ggml_n_dims(tensor) - 1; i >= 0; --i) {
        const int64_t repeats = a->ne[i] / b->ne[i];
        const bool split = repeats > 1 && b->ne[i] > 1;
        for (size_t j = 0; j < tensors.size(); ++j) {
            const int64_t stride = tensors[j]->nb[i] / plan.element_sizes[j];
            if (split) {
                plan.layouts[j].append(j == 1 ? 1 : repeats, stride * b->ne[i]);
            }
            plan.layouts[j].append(split ? b->ne[i] : tensors[j]->ne[i], stride);
        }
    }
    for (size_t j = 0; j < tensors.size(); ++j) {
        if (plan.pack[j]) {
            auto & layout = plan.layouts[j];
            int64_t stride = 1;
            for (size_t axis = layout.rank; axis > 0; --axis) {
                layout.strides[axis - 1] = stride;
                stride *= layout.shape[axis - 1];
            }
        }
    }
    return true;
}

/**
 * @brief Prepares unary input and output descriptors, preserving in-place LOG strides.
 *
 * Row gaps in the original destination are handled during copyback. A valid
 * non-overlapping output span bounds the dense stride products below.
 *
 * @param tensor The unary destination and its source.
 * @param plan Layouts, byte spans and optional clamp bounds for submission.
 * @return False on unsupported metadata or unordered bounds, including NaN.
 */
bool ggml_allspark_prepare_unary(const ggml_tensor * tensor, ggml_allspark_unary_plan & plan) {
    if (!tensor || !tensor->src[0] || tensor->src[1] || !ggml_allspark_is_float(tensor->type)) {
        return false;
    }
    const ggml_tensor * src = tensor->src[0];
    if (tensor->type != src->type || !ggml_are_same_shape(tensor, src)) {
        return false;
    }
    if (tensor->op == GGML_OP_LOG && tensor->view_src) {
        if (!ggml_are_same_stride(tensor, src) ||
            (tensor->data && src->data && tensor->data != src->data) ||
            !ggml_allspark_storage_layout(tensor, true, plan.span_bytes[1])) {
            return false;
        }
        plan.element_size = ggml_type_size(tensor->type);
        plan.dtype = ggml_allspark_dtype(tensor->type);
        plan.span_bytes[0] = plan.span_bytes[1];
        plan.layouts = {};
        for (int i = ggml_n_dims(tensor) - 1; i >= 0; --i) {
            plan.layouts[0].append(tensor->ne[i], tensor->nb[i] / plan.element_size);
        }
        plan.layouts[1] = plan.layouts[0];
        return true;
    }
    if (tensor->op == GGML_OP_LOG || (tensor->op == GGML_OP_UNARY && ggml_get_unary_op(tensor) != GGML_UNARY_OP_ABS)) {
        if (tensor->op == GGML_OP_UNARY) switch (ggml_get_unary_op(tensor)) {
            case GGML_UNARY_OP_SIGMOID:
            case GGML_UNARY_OP_SILU:
            case GGML_UNARY_OP_SOFTPLUS:
            case GGML_UNARY_OP_GELU:
            case GGML_UNARY_OP_EXP:
            case GGML_UNARY_OP_NEG:
            case GGML_UNARY_OP_SGN:
                break;
            default:
                return false;
        }
        plan.element_size = ggml_type_size(tensor->type);
        plan.dtype = ggml_allspark_dtype(tensor->type);
        if (!ggml_is_contiguous(tensor) ||
            !ggml_allspark_nbytes(src, plan.span_bytes[0]) ||
            !ggml_allspark_nbytes(tensor, plan.span_bytes[1]) ||
            !plan.span_bytes[0] || !plan.span_bytes[1] ||
            plan.span_bytes[0] > INT64_MAX || plan.span_bytes[1] > INT64_MAX) {
            return false;
        }
        plan.layouts = {};
        const int rank = ggml_n_dims(tensor);
        int64_t stride = ggml_nelements(tensor);
        for (int i = rank - 1; i >= 0; --i) {
            if (src->nb[i] % plan.element_size || src->nb[i] / plan.element_size > INT64_MAX) {
                return false;
            }
            stride /= tensor->ne[i];
            plan.layouts[0].append(src->ne[i], src->nb[i] / plan.element_size);
            plan.layouts[1].append(tensor->ne[i], stride);
        }
        return true;
    }
    if (tensor->op == GGML_OP_CLAMP) {
        memcpy(plan.bounds, tensor->op_params, sizeof(plan.bounds));
        if (!(plan.bounds[0] <= plan.bounds[1]) ||
            (tensor->view_src && (!ggml_are_same_stride(tensor, src) ||
                (tensor->data && src->data && tensor->data != src->data)))) {
            return false;
        }
    } else if (tensor->op != GGML_OP_UNARY || ggml_get_unary_op(tensor) != GGML_UNARY_OP_ABS) {
        return false;
    }

    plan.element_size = ggml_type_size(tensor->type);
    plan.dtype = ggml_allspark_dtype(tensor->type);
    if (src->nb[0] != plan.element_size || tensor->nb[0] != plan.element_size ||
        !ggml_allspark_valid_tensor(src, plan.element_size, plan.span_bytes[0], true) ||
        !ggml_allspark_valid_tensor(tensor, plan.element_size, plan.span_bytes[1], true)) {
        return false;
    }

    plan.layouts = {};
    const int rank = ggml_n_dims(tensor);
    int64_t stride = ggml_nelements(tensor);
    for (int i = rank - 1; i >= 0; --i) {
        stride /= tensor->ne[i];
        plan.layouts[0].append(src->ne[i], src->nb[i] / plan.element_size);
        plan.layouts[1].append(tensor->ne[i], stride);
    }
    return true;
}

/**
 * @brief Checks whether a tensor is a metadata-only graph node.
 *
 * @param tensor The tensor to inspect.
 * @return True for VIEW, RESHAPE, TRANSPOSE or PERMUTE, false otherwise.
 */
bool ggml_allspark_is_metadata(const ggml_tensor * tensor) {
    return tensor && (tensor->op == GGML_OP_VIEW || tensor->op == GGML_OP_RESHAPE ||
        tensor->op == GGML_OP_TRANSPOSE || tensor->op == GGML_OP_PERMUTE);
}

/**
 * @brief Creates a non-owning ACLIB descriptor for a ggml tensor.
 *
 * Validates the type, strides and address, reverses the ggml axis order and
 * converts byte strides to element strides. The resulting descriptor refers
 * directly to existing storage.
 *
 * @param tensor The ggml tensor defining dtype, shape and byte strides.
 * @param data The address of the first logical element, including any view
 * offset.
 * @return The resulting ACLIB tensor descriptor.
 *
 * @throws std::invalid_argument if the dtype, layout or address is invalid.
 */
std::shared_ptr<allspark::aclib::Tensor> ggml_allspark_to_aclib(const ggml_tensor * tensor, void * data) {
    const auto dtype = tensor ? ggml_allspark_dtype(tensor->type) : allspark::aclib::DataType::kDefault;
    if (dtype == allspark::aclib::DataType::kDefault) {
        throw std::invalid_argument("invalid AllSpark tensor layout");
    }
    const size_t element_size = ggml_type_size(tensor->type);
    size_t span_bytes;
    if (!ggml_allspark_valid_tensor(tensor, element_size, span_bytes, true) || !data || (uintptr_t) data % element_size) {
        throw std::invalid_argument("invalid AllSpark tensor storage");
    }
    ggml_allspark_tensor_layout layout;
    for (int i = ggml_n_dims(tensor) - 1; i >= 0; --i) {
        layout.append(tensor->ne[i], tensor->nb[i] / element_size);
    }
    return ggml_allspark_bind_aclib_tensor(dtype, data, layout);
}

/**
 * @brief Binds a prepared layout to an existing device address.
 *
 * Constructs the descriptor with a non-owning pointer and zero offset because
 * the address already identifies the first logical element. No data is copied.
 *
 * @param dtype The validated ACLIB data type.
 * @param data The address of the first logical element.
 * @param layout The prepared ACLIB shape and element strides.
 * @return A descriptor referencing the provided storage.
 *
 * @pre The caller has validated the layout and storage and must keep the
 * storage alive through execution.
 */
std::shared_ptr<allspark::aclib::Tensor> ggml_allspark_bind_aclib_tensor(allspark::aclib::DataType dtype, void * data,
        const ggml_allspark_tensor_layout & layout) {
    GGML_ASSERT(data && layout.rank > 0 && layout.rank <= layout.shape.size());
    return std::make_shared<allspark::aclib::Tensor>(dtype,
        std::vector<int64_t>(layout.shape.begin(), layout.shape.begin() + layout.rank),
        std::shared_ptr<void>(data, [](void *) {}),
        std::vector<int64_t>(layout.strides.begin(), layout.strides.begin() + layout.rank), 0);
}
