#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

static bool check_set_rows(ggml_backend_t device, ggml_backend_t cpu) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * target = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 8, 5);
    auto * update = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 8, 2);
    auto * indices = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 2);
    auto * result = ggml_set_rows(ctx.get(), target, update, indices);
    if (!ggml_backend_supports_op(device, result)) return false;
    indices->type = GGML_TYPE_F32;
    const bool rejected = !ggml_backend_supports_op(device, result);
    indices->type = GGML_TYPE_I32;
    if (!rejected) return false;
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, result);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), device));
    if (!buffer) return false;
    std::vector<float> original(40, 1), values(16);
    for (size_t index = 0; index < values.size(); ++index) values[index] = float(index) / 4;
    const int32_t rows[] = { 3, 1 };
    ggml_backend_tensor_set(target, original.data(), 0, original.size() * sizeof(float));
    ggml_backend_tensor_set(update, values.data(), 0, values.size() * sizeof(float));
    ggml_backend_tensor_set(indices, rows, 0, sizeof(rows));
    auto copy = ggml_backend_graph_copy(cpu, graph);
    if (!copy.buffer) return false;
    const bool cpu_ok = ggml_backend_graph_compute(cpu, copy.graph) == GGML_STATUS_SUCCESS;
    std::vector<float> expected(40), actual(40);
    if (cpu_ok) ggml_backend_tensor_get(ggml_graph_node(copy.graph, ggml_graph_n_nodes(copy.graph) - 1), expected.data(), 0, expected.size() * sizeof(float));
    ggml_backend_graph_copy_free(copy);
    if (!cpu_ok || ggml_backend_graph_compute(device, graph) != GGML_STATUS_SUCCESS) return false;
    ggml_backend_tensor_get(result, actual.data(), 0, actual.size() * sizeof(float));
    return actual == expected;
}

static bool check_bf16_updates(ggml_backend_t device, ggml_backend_t cpu, ggml_type target_type, ggml_type index_type) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * target = ggml_new_tensor_2d(ctx.get(), target_type, 8, 5);
    auto * update = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_BF16, 8, 2);
    auto * indices = ggml_new_tensor_1d(ctx.get(), index_type, 2);
    auto * result = ggml_set_rows(ctx.get(), target, update, indices);
    if (!ggml_backend_supports_op(device, result)) return false;
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, result);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), device));
    if (!buffer) return false;
    std::vector<float> initial(40, 1.0f), values(16);
    for (size_t index = 0; index < values.size(); ++index) values[index] = float(index) / 4.0f;
    std::vector<ggml_bf16_t> updates(values.size());
    ggml_fp32_to_bf16_row_ref(values.data(), updates.data(), updates.size());
    std::vector<uint8_t> original(ggml_nbytes(target));
    if (target_type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(target, initial.data(), 0, original.size());
    } else {
        ggml_get_type_traits(target_type)->from_float_ref(initial.data(), original.data(), initial.size());
        ggml_backend_tensor_set(target, original.data(), 0, original.size());
    }
    ggml_backend_tensor_set(update, updates.data(), 0, updates.size() * sizeof(ggml_bf16_t));
    const int32_t rows32[] = { 3, 1 };
    const int64_t rows64[] = { 3, 1 };
    ggml_backend_tensor_set(indices, index_type == GGML_TYPE_I32 ? (const void *) rows32 : (const void *) rows64, 0, ggml_nbytes(indices));
    auto reference = ggml_backend_graph_copy(cpu, graph);
    if (!reference.buffer) return false;
    const bool cpu_ok = ggml_backend_graph_compute(cpu, reference.graph) == GGML_STATUS_SUCCESS;
    std::vector<uint8_t> expected(original.size()), actual(original.size());
    if (cpu_ok) ggml_backend_tensor_get(ggml_graph_node(reference.graph, ggml_graph_n_nodes(reference.graph) - 1), expected.data(), 0, expected.size());
    ggml_backend_graph_copy_free(reference);
    if (!cpu_ok || ggml_backend_graph_compute(device, graph) != GGML_STATUS_SUCCESS) return false;
    ggml_backend_tensor_get(result, actual.data(), 0, actual.size());
    std::vector<float> expected_values(40), actual_values(40);
    if (target_type == GGML_TYPE_F32) {
        std::memcpy(expected_values.data(), expected.data(), expected.size());
        std::memcpy(actual_values.data(), actual.data(), actual.size());
    } else {
        ggml_get_type_traits(target_type)->to_float(expected.data(), expected_values.data(), expected_values.size());
        ggml_get_type_traits(target_type)->to_float(actual.data(), actual_values.data(), actual_values.size());
    }
    double error = 0, norm = 0;
    for (size_t index = 0; index < actual_values.size(); ++index) {
        const double delta = actual_values[index] - expected_values[index];
        error += delta * delta;
        norm += double(expected_values[index]) * expected_values[index];
    }
    return norm > 0 && error / norm <= 1e-7;
}

/**
 * @brief Encodes Q4_0 index guard data with a single rounding before truncation.
 *
 * Host compilers may leave the multiply and add in from_float_ref unfused.
 * Use explicit FMA so the expected bytes do not depend on compiler flags.
 *
 * @param data Complete blocks of 32 input values.
 * @param dst Output storage for the packed blocks.
 */
static void encode_q4_0_fma(const std::vector<float> & data, uint8_t * dst) {
    for (size_t i = 0; i < data.size(); i += 32) {
        const float * x = data.data() + i;
        float peak = 0.0f;
        for (int j = 0; j < 32; ++j) {
            if (std::fabs(x[j]) > std::fabs(peak)) peak = x[j];
        }
        const float d = peak / -8.0f;
        const float inv = d ? 1.0f / d : 0.0f;
        const ggml_fp16_t scale = ggml_fp32_to_fp16(d);
        std::memcpy(dst, &scale, sizeof(scale));
        dst += sizeof(scale);
        const auto code = [inv](float v) { return std::min(15, int(std::fma(v, inv, 8.5f))); };
        for (int j = 0; j < 16; ++j) {
            *dst++ = uint8_t(code(x[j]) | (code(x[j + 16]) << 4));
        }
    }
}

// The second index plane has a non-adjacent duplicate. Both planes repeat across batches.
template <typename T>
static bool check_index_guards(ggml_backend_t device, ggml_type update_type, ggml_type target_type) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    const ggml_type index_type = sizeof(T) == 4 ? GGML_TYPE_I32 : GGML_TYPE_I64;
    const int width = ggml_is_quantized(target_type) ? 64 : 4;
    constexpr int height = 5, count = 3, batches = 4;
    auto * target = ggml_new_tensor_3d(ctx.get(), target_type, width, height, batches);
    auto * update = ggml_new_tensor_3d(ctx.get(), update_type, width, count, batches);
    auto * backing = ggml_new_tensor_2d(ctx.get(), index_type, 2, count);
    auto * indices = ggml_transpose(ctx.get(), backing);
    auto * result = ggml_set_rows(ctx.get(), target, update, indices);
    if (!ggml_backend_supports_op(device, result)) return false;
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, result);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), device));
    if (!buffer) return false;

    std::vector<float> values(ggml_nelements(update));
    for (size_t i = 0; i < values.size(); ++i) values[i] = float(i + 1);
    const auto encode = [](ggml_type type, const std::vector<float> & data) {
        std::vector<uint8_t> bytes(ggml_row_size(type, data.size()));
        if (type == GGML_TYPE_F32) {
            std::memcpy(bytes.data(), data.data(), bytes.size());
        } else if (type == GGML_TYPE_Q4_0) {
            encode_q4_0_fma(data, bytes.data());
        } else {
            ggml_get_type_traits(type)->from_float_ref(data.data(), bytes.data(), data.size());
        }
        return bytes;
    };
    const auto input = encode(update_type, values);
    ggml_backend_tensor_set(update, input.data(), 0, input.size());
    std::vector<float> expected(ggml_nelements(target), -1.0f);
    const auto original = encode(target_type, expected);
    std::vector<uint8_t> actual(original.size());
    ggml_backend_tensor_set(target, original.data(), 0, original.size());
    T rows[] = { 0, 3, 1, 2, 4, 3 };
    // A bad final index must leave even the first valid batch untouched.
    for (T invalid : { T(-1), T(height), std::numeric_limits<T>::max() }) {
        rows[5] = invalid;
        ggml_backend_tensor_set(backing, rows, 0, sizeof(rows));
        if (ggml_backend_graph_compute(device, graph) != GGML_STATUS_FAILED) return false;
        ggml_backend_tensor_get(target, actual.data(), 0, actual.size());
        if (actual != original) return false;
    }
    rows[5] = 3;
    ggml_backend_tensor_set(backing, rows, 0, sizeof(rows));
    for (int b = 0; b < batches; ++b) {
        for (int i = 0; i < count; ++i) {
            const int row = rows[2 * i + b % 2];
            std::memcpy(&expected[(b * height + row) * width], &values[(b * count + i) * width], width * sizeof(float));
        }
    }
    if (ggml_backend_graph_compute(device, graph) != GGML_STATUS_SUCCESS) return false;
    ggml_backend_tensor_get(result, actual.data(), 0, actual.size());
    const auto reference = encode(target_type, expected);
    for (size_t i = 0; i < actual.size(); ++i) {
        if (actual[i] != reference[i]) {
            std::fprintf(stderr, "SET_ROWS %s indices %s byte %zu: expected %02x, got %02x\n",
                         ggml_type_name(target_type), ggml_type_name(index_type), i, reference[i], actual[i]);
            return false;
        }
    }
    return true;
}

/**
 * @brief Compares full block bytes and padding with the scalar reference.
 *
 * @param device AllSpark backend.
 * @param type Q4_0 or Q8_0 target.
 * @param single Use a single block and a single row for decode.
 * @return True if only the indexed rows changed and all bytes match.
 */
static bool check_quantized_rows(ggml_backend_t device, ggml_type type, bool single) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    const int width = single ? 32 : 128;
    const int count = single ? 1 : 9;
    const int height = count + 2;
    const int pitch = width + 4;
    const size_t row_bytes = ggml_row_size(type, width);
    const size_t stride = row_bytes + 8;
    auto * storage = ggml_new_tensor_2d(ctx.get(), type, width + 32, height);
    auto * target = ggml_view_2d(ctx.get(), storage, width, height, stride, 8);
    auto * source = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, pitch, count);
    auto * update = ggml_view_2d(ctx.get(), source, width, count, pitch * sizeof(float), sizeof(float));
    auto * indices = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I64, count);
    auto * result = ggml_set_rows(ctx.get(), target, update, indices);
    if (!ggml_backend_supports_op(device, result)) return false;
    auto * half = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, width, count);
    if (ggml_backend_supports_op(device, ggml_set_rows(ctx.get(), target, half, indices))) return false;
    auto * overlap = ggml_view_2d(ctx.get(), storage, width, height, row_bytes - 2, 0);
    if (ggml_backend_supports_op(device, ggml_set_rows(ctx.get(), overlap, update, indices))) return false;
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, result);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), device));
    if (!buffer) return false;

    std::vector<float> values(count * pitch, 42.0f);
    std::vector<int64_t> rows(count);
    std::vector<uint8_t> expected(ggml_nbytes(storage), 0xa5), actual(expected.size());
    ggml_backend_tensor_set(storage, expected.data(), 0, expected.size());
    const int limit = type == GGML_TYPE_Q4_0 ? 8 : 127;
    for (int i = 0; i < count; ++i) {
        rows[i] = count - i;
        float * row = values.data() + i * pitch + 1;
        for (int j = 0; j < width; j += 32) {
            const int block = (i * width + j) / 32;
            float * x = row + j;
            if (block == 1) {
                for (int k = 0; k < 32; ++k) x[k] = k % 2 ? 0.0f : -0.0f;
                continue;
            }
            x[0] = block % 2 ? -limit : limit;
            x[1] = -x[0];
            for (int k = 2; k < 32; ++k) {
                const int n = block * 30 + k - 2;
                float v = float((n / 6) % limit) + 0.5f;
                if (n % 3 == 1) v = std::nextafter(v, 0.0f);
                if (n % 3 == 2) v = std::nextafter(v, float(limit));
                x[k] = (n / 3) % 2 ? -v : v;
            }
        }
        ggml_get_type_traits(type)->from_float_ref(row, expected.data() + 8 + rows[i] * stride, width);
    }
    ggml_backend_tensor_set(source, values.data(), 0, values.size() * sizeof(float));
    ggml_backend_tensor_set(indices, rows.data(), 0, rows.size() * sizeof(int64_t));
    if (ggml_backend_graph_compute(device, graph) != GGML_STATUS_SUCCESS) return false;
    ggml_backend_tensor_get(storage, actual.data(), 0, actual.size());
    for (size_t i = 0; i < expected.size(); ++i) {
        if (actual[i] != expected[i]) {
            std::fprintf(stderr, "%s width %d byte %zu: expected %02x, got %02x\n",
                         ggml_type_name(type), width, i, expected[i], actual[i]);
            return false;
        }
    }
    return true;
}

/**
 * @brief Verifies that an earlier scatter cannot destroy later F32 updates.
 *
 * @param device AllSpark backend.
 * @param type Q4_0 or Q8_0 target.
 * @return True if both planes use the original input bytes.
 */
static bool check_quantized_alias(ggml_backend_t device, ggml_type type) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * target = ggml_new_tensor_3d(ctx.get(), type, 32, 16, 2);
    auto * update = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, 32, 2, 2);
    auto * indices = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 2);
    auto * result = ggml_set_rows(ctx.get(), target, update, indices);
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, result);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), device));
    if (!buffer || !ggml_backend_supports_op(device, result)) return false;

    const int32_t rows[] = { 15, 14 };
    std::vector<float> values(ggml_nelements(update));
    for (size_t i = 0; i < values.size(); ++i) values[i] = std::sin(float(i)) * 0.003f;
    std::vector<uint8_t> expected(ggml_nbytes(target), 0xa5), actual(expected.size());
    update->data = target->data;
    std::memcpy(expected.data(), values.data(), ggml_nbytes(update));
    ggml_backend_tensor_set(target, expected.data(), 0, expected.size());
    ggml_backend_tensor_set(indices, rows, 0, sizeof(rows));
    for (int i = 0; i < 4; ++i) {
        const size_t offset = (i / 2) * target->nb[2] + rows[i % 2] * target->nb[1];
        ggml_get_type_traits(type)->from_float_ref(values.data() + 32 * i, expected.data() + offset, 32);
    }
    if (ggml_backend_graph_compute(device, graph) != GGML_STATUS_SUCCESS) return false;
    ggml_backend_tensor_get(target, actual.data(), 0, actual.size());
    return actual == expected;
}

int main() {
    ggml_backend_load_all();
    ggml_backend_ptr device(ggml_backend_init_by_name("allspark:0", nullptr));
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    if (!device || !cpu) return 1;
    ggml_backend_cpu_set_n_threads(cpu.get(), 1);
    bool ok = check_set_rows(device.get(), cpu.get());
    for (auto target : { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16 }) {
        for (auto index : { GGML_TYPE_I32, GGML_TYPE_I64 }) {
            ok = check_bf16_updates(device.get(), cpu.get(), target, index) && ok;
        }
        ok = check_index_guards<int32_t>(device.get(), GGML_TYPE_BF16, target) && ok;
        ok = check_index_guards<int64_t>(device.get(), GGML_TYPE_BF16, target) && ok;
    }
    ok = check_index_guards<int32_t>(device.get(), GGML_TYPE_F32, GGML_TYPE_F32) && ok;
    ok = check_index_guards<int64_t>(device.get(), GGML_TYPE_F16, GGML_TYPE_F16) && ok;
    for (auto type : { GGML_TYPE_Q4_0, GGML_TYPE_Q8_0 }) {
        ok = check_index_guards<int32_t>(device.get(), GGML_TYPE_F32, type) && ok;
        ok = check_index_guards<int64_t>(device.get(), GGML_TYPE_F32, type) && ok;
        ok = check_quantized_rows(device.get(), type, true) && ok;
        ok = check_quantized_rows(device.get(), type, false) && ok;
        ok = check_quantized_alias(device.get(), type) && ok;
    }
    std::printf("SET_ROWS scalar and quantized updates, aliases, duplicate indices and bounds: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
