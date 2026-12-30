#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cmath>
#include <cstdio>
#include <vector>

/**
 * @brief Compares periodic sums with CPU for dense and padded rows.
 *
 * @param device AllSpark backend.
 * @param cpu Reference backend.
 * @param strided Use a view with a nonzero offset and a row gap.
 * @return True if the results match and invalid output types are rejected.
 */
static bool check_repeat_back(ggml_backend_t device, ggml_backend_t cpu, bool strided) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    if (!ctx) return false;
    auto * root = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, strided ? 10 : 8, 6);
    auto * input = strided ? ggml_view_2d(ctx.get(), root, 8, 6, root->nb[1], sizeof(float)) : root;
    auto * target = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 4, 3);
    auto * output = ggml_repeat_back(ctx.get(), input, target);
    if (!ggml_backend_supports_op(device, output)) return false;
    ggml_tensor invalid = *output;
    invalid.type = GGML_TYPE_F16;
    if (ggml_backend_supports_op(device, &invalid)) return false;
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, output);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), device));
    if (!buffer) return false;
    std::vector<float> values(ggml_nelements(root));
    for (size_t index = 0; index < values.size(); ++index) values[index] = float(index % 13) / 8;
    ggml_backend_tensor_set(root, values.data(), 0, values.size() * sizeof(float));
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
 * @brief Checks that empty sums overwrite every output with positive zero.
 *
 * @param device AllSpark backend.
 * @param allocate_input Include the empty tensor in the device allocation.
 * @return True if the empty source needs no storage and all outputs are zero.
 */
static bool check_empty_sum(ggml_backend_t device, bool allocate_input) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    ggml_context_ptr inputs(ggml_init({ 1024 * 1024, nullptr, true }));
    if (!ctx || !inputs) return false;
    auto * input = ggml_new_tensor_2d(allocate_input ? ctx.get() : inputs.get(), GGML_TYPE_F32, 0, 6);
    auto * target = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 4, 3);
    auto * output = ggml_repeat_back(ctx.get(), input, target);
    if (!ggml_backend_supports_op(device, output)) return false;
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, output);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), device));
    if (!buffer || (!allocate_input && input->data)) return false;
    std::vector<float> values(ggml_nelements(output), -5.0f);
    ggml_backend_tensor_set(output, values.data(), 0, ggml_nbytes(output));
    if (ggml_backend_graph_compute(device, graph) != GGML_STATUS_SUCCESS) return false;
    ggml_backend_tensor_get(output, values.data(), 0, ggml_nbytes(output));
    for (float value : values) {
        if (value != 0.0f || std::signbit(value)) return false;
    }
    return true;
}

/**
 * @brief Tests byte strides, address bounds and empty shape arithmetic.
 *
 * @param device AllSpark backend queried without allocating device storage.
 * @return True if legal views pass and out-of-range metadata is rejected.
 */
static bool check_layout(ggml_backend_t device) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    if (!ctx) return false;
    auto * root = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 64);
    auto * view = ggml_view_2d(ctx.get(), root, 8, 2, 40, 4);
    auto * target = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 2);
    auto * dst = ggml_repeat_back(ctx.get(), view, target);
    if (!ggml_backend_supports_op(device, dst)) return false;
    view->view_offs = 1;
    if (ggml_backend_supports_op(device, dst)) return false;
    view->view_offs = 4;
    view->nb[1] = 252;
    if (ggml_backend_supports_op(device, dst)) return false;

    auto * src = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 8, 2);
    dst->src[0] = src;
    alignas(float) char storage[128];
    src->data = storage + 1;
    if (ggml_backend_supports_op(device, dst)) return false;
    src->data = nullptr;
    src->nb[1] = 33;
    if (ggml_backend_supports_op(device, dst)) return false;
    src->nb[1] = INT64_MAX - 3;
    if (ggml_backend_supports_op(device, dst)) return false;
    src->nb[1] = 32;
    // A singleton stride does not contribute to the span, but still has a byte limit.
    src->nb[2] = size_t(INT64_MAX) + 1;
    if (ggml_backend_supports_op(device, dst)) return false;
    src->nb[2] = 64;
    dst->nb[3] = size_t(INT64_MAX) + 1;
    if (ggml_backend_supports_op(device, dst)) return false;
    dst->nb[3] = 8;
    src->ne[2] = 32768;
    if (!ggml_backend_supports_op(device, dst)) return false;
    src->ne[2]++;
    if (ggml_backend_supports_op(device, dst)) return false;

    // A zero stride keeps the addressed span small even when logical bytes overflow.
    src->ne[2] = 1;
    src->ne[1] = 1LL << 58;
    src->nb[1] = 0;
    if (ggml_backend_supports_op(device, dst)) return false;

    auto * empty = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 0, 2);
    auto * other = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 3, 0);
    auto * both = ggml_repeat_back(ctx.get(), empty, other);
    if (!ggml_backend_supports_op(device, both)) return false;
    empty->ne[1] = INT64_MAX;
    empty->ne[2] = 2;
    return !ggml_backend_supports_op(device, both);
}

/**
 * @brief Runs the AllSpark REPEAT_BACK regressions.
 *
 * @return Zero if every case passes.
 */
int main() {
    ggml_backend_load_all();
    ggml_backend_ptr device(ggml_backend_init_by_name("allspark:0", nullptr));
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    if (!device || !cpu) return 1;
    const bool contiguous = check_repeat_back(device.get(), cpu.get(), false);
    const bool strided = check_repeat_back(device.get(), cpu.get(), true);
    const bool layout = check_layout(device.get());
    const bool empty = check_empty_sum(device.get(), true);
    const bool unallocated = check_empty_sum(device.get(), false);
    std::printf("REPEAT_BACK contiguous=%d strided=%d layout=%d empty=%d null_input=%d\n",
                contiguous, strided, layout, empty, unallocated);
    return contiguous && strided && layout && empty && unallocated ? 0 : 1;
}
