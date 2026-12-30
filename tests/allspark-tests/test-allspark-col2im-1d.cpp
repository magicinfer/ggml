#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

/**
 * @brief Compares overlapping cropped frames against the native CPU result.
 *
 * @param device AllSpark backend.
 * @param cpu Reference backend.
 * @return True when the output matches and the invalid dtype is rejected.
 */
static bool check_col2im(ggml_backend_t device, ggml_backend_t cpu) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    if (!ctx) return false;
    auto * input = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 12, 7);
    auto * output = ggml_col2im_1d(ctx.get(), input, 2, 3, 1);
    if (!ggml_backend_supports_op(device, output)) return false;
    ggml_tensor invalid = *output;
    invalid.type = GGML_TYPE_I32;
    if (ggml_backend_supports_op(device, &invalid)) return false;
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, output);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), device));
    if (!buffer) return false;
    std::vector<float> values(ggml_nelements(input));
    for (size_t index = 0; index < values.size(); ++index) values[index] = float(index % 13) / 8;
    ggml_backend_tensor_set(input, values.data(), 0, values.size() * sizeof(float));
    auto copy = ggml_backend_graph_copy(cpu, graph);
    if (!copy.buffer) return false;
    const bool cpu_ok = ggml_backend_graph_compute(cpu, copy.graph) == GGML_STATUS_SUCCESS;
    std::vector<float> expected(ggml_nelements(output));
    if (cpu_ok) ggml_backend_tensor_get(ggml_graph_node(copy.graph, ggml_graph_n_nodes(copy.graph) - 1),
                                       expected.data(), 0, expected.size() * sizeof(float));
    ggml_backend_graph_copy_free(copy);
    if (!cpu_ok || ggml_backend_graph_compute(device, graph) != GGML_STATUS_SUCCESS) return false;
    std::vector<float> actual(expected.size());
    ggml_backend_tensor_get(output, actual.data(), 0, actual.size() * sizeof(float));
    for (size_t index = 0; index < actual.size(); ++index) {
        if (!(std::fabs(actual[index] - expected[index]) <= 0.00012f * (1 + std::fabs(expected[index])))) return false;
    }
    // A caller can submit a graph directly after the original support query.
    input->data = static_cast<char *>(input->data) + 1;
    return !ggml_backend_supports_op(device, output) &&
           ggml_backend_graph_compute(device, graph) == GGML_STATUS_FAILED;
}

/**
 * @brief Checks canonicalization of single-frame input and mono output views.
 *
 * @param device AllSpark backend.
 * @param type Storage type of the samples.
 * @return True if the offset frame is copied exactly without changing strides.
 */
static bool check_single_frame(ggml_backend_t device, ggml_type type) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    if (!ctx) return false;
    const size_t unit = ggml_type_size(type);
    auto * base = ggml_new_tensor_1d(ctx.get(), type, 10);
    auto * input = ggml_view_2d(ctx.get(), base, 8, 1, 10 * unit, unit);
    auto * output = ggml_col2im_1d(ctx.get(), input, 2, 1, 0);
    output->nb[1] = 11 * unit;
    if (!ggml_backend_supports_op(device, output)) return false;

    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, output);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), device));
    if (!buffer) return false;
    std::vector<uint8_t> bytes(ggml_nbytes(base));
    for (int i = 0; i < 10; ++i) {
        const float value = float(i + 1);
        auto * sample = bytes.data() + i * unit;
        if (type == GGML_TYPE_F32) {
            std::memcpy(sample, &value, unit);
        } else if (type == GGML_TYPE_F16) {
            const auto half = ggml_fp32_to_fp16(value);
            std::memcpy(sample, &half, unit);
        } else {
            const auto bf = ggml_fp32_to_bf16(value);
            std::memcpy(sample, &bf, unit);
        }
    }
    ggml_backend_tensor_set(base, bytes.data(), 0, bytes.size());
    if (ggml_backend_graph_compute(device, graph) != GGML_STATUS_SUCCESS) return false;
    std::vector<uint8_t> actual(ggml_nbytes(output));
    ggml_backend_tensor_get(output, actual.data(), 0, actual.size());
    return std::memcmp(actual.data(), bytes.data() + unit, actual.size()) == 0 &&
           input->nb[1] == 10 * unit && output->nb[1] == 11 * unit;
}

/**
 * @brief Tests byte bounds without allocating the oversized tensors.
 *
 * @param device AllSpark backend queried before allocation.
 * @return True if invalid strides, offsets, addresses and spans are rejected.
 */
static bool check_layout(ggml_backend_t device) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    if (!ctx) return false;
    auto * base = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 20);
    auto * src = ggml_view_2d(ctx.get(), base, 8, 2, 32, 4);
    auto * dst = ggml_col2im_1d(ctx.get(), src, 2, 2, 0);
    if (!ggml_backend_supports_op(device, dst)) return false;
    src->view_offs = 1;
    if (ggml_backend_supports_op(device, dst)) return false;
    src->view_offs = 20;
    if (ggml_backend_supports_op(device, dst)) return false;
    src->view_offs = 4;
    src->nb[1] += sizeof(float);
    if (ggml_backend_supports_op(device, dst)) return false;
    src->nb[1] -= sizeof(float);
    alignas(float) char storage[128];
    dst->data = storage + 1;
    if (ggml_backend_supports_op(device, dst)) return false;

    // Exercise each side of the signed byte limit independently.
    auto * huge = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 1LL << 31, 1LL << 30);
    auto * wide = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 65536, 16386);
    return !ggml_backend_supports_op(device, ggml_col2im_1d(ctx.get(), huge, 1, 1, 0)) &&
           !ggml_backend_supports_op(device, ggml_col2im_1d(ctx.get(), wide, INT32_MAX, 65536, 0));
}

/**
 * @brief Runs the AllSpark COL2IM_1D regressions.
 *
 * @return Zero if every case passes.
 */
int main() {
    ggml_backend_load_all();
    ggml_backend_ptr device(ggml_backend_init_by_name("allspark:0", nullptr));
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    if (!device || !cpu) return 1;
    const bool result = check_col2im(device.get(), cpu.get()) && check_layout(device.get()) &&
                        check_single_frame(device.get(), GGML_TYPE_F32) &&
                        check_single_frame(device.get(), GGML_TYPE_F16) &&
                        check_single_frame(device.get(), GGML_TYPE_BF16);
    std::printf("COL2IM_1D: %s\n", result ? "PASS" : "FAIL");
    return result ? 0 : 1;
}
