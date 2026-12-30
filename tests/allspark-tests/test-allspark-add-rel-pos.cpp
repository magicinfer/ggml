#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cmath>
#include <cstdio>
#include <vector>

/**
 * @brief Compares distinct row and column biases and both batches with CPU.
 *
 * @param device AllSpark backend.
 * @param cpu Reference backend.
 * @param inplace Add the biases directly into the input view.
 * @return True if the result matches and invalid direct submissions fail.
 */
static bool check_add_rel_pos(ggml_backend_t device, ggml_backend_t cpu, bool inplace) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    if (!ctx) return false;
    auto * input = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, 9, 6, 2, 2);
    auto * width = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, 3, 2, 3, 2);
    auto * height = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, 3, 2, 3, 2);
    auto * output = inplace ? ggml_add_rel_pos_inplace(ctx.get(), input, width, height)
                            : ggml_add_rel_pos(ctx.get(), input, width, height);
    if (!ggml_backend_supports_op(device, output)) return false;
    ggml_tensor invalid = *output;
    invalid.type = GGML_TYPE_F16;
    if (ggml_backend_supports_op(device, &invalid)) return false;
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, output);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), device));
    if (!buffer) return false;
    for (auto * tensor : {input, width, height}) {
        std::vector<float> values(ggml_nelements(tensor));
        for (size_t index = 0; index < values.size(); ++index) {
            values[index] = tensor == height ? -float(index % 7) / 4 : float(index % 13) / 8;
        }
        // The diagonal must add height first, so cancellation leaves the width bias.
        values[0] = tensor == input ? 1e8f : tensor == height ? -1e8f : 1.0f;
        ggml_backend_tensor_set(tensor, values.data(), 0, values.size() * sizeof(float));
    }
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
    if (actual[0] != 1.0f) return false;
    if (inplace) {
        output->data = static_cast<char *>(input->data) + sizeof(float);
    } else {
        height->data = static_cast<char *>(height->data) + 1;
    }
    return !ggml_backend_supports_op(device, output) &&
           ggml_backend_graph_compute(device, graph) == GGML_STATUS_FAILED;
}

/**
 * @brief Verifies that both overlapping biases are read before any writes.
 *
 * @param device AllSpark backend.
 * @return True if the offset input view is updated and both guards survive.
 */
static bool check_overlap(ggml_backend_t device) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    if (!ctx) return false;
    auto * root = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 6);
    auto * input = ggml_view_1d(ctx.get(), root, 4, sizeof(float));
    auto * pw = ggml_view_1d(ctx.get(), input, 2, 0);
    auto * ph = ggml_view_1d(ctx.get(), input, 2, 2 * sizeof(float));
    auto * dst = ggml_add_rel_pos_inplace(ctx.get(), input, pw, ph);
    if (!ggml_backend_supports_op(device, dst)) return false;
    ggml_tensor invalid = *dst;
    invalid.view_offs += sizeof(float);
    if (ggml_backend_supports_op(device, &invalid)) return false;
    invalid = *dst;
    invalid.nb[3] += sizeof(float);
    if (ggml_backend_supports_op(device, &invalid)) return false;
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, dst);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), device));
    if (!buffer || dst->data != input->data || !ggml_backend_supports_op(device, dst)) return false;
    std::vector<float> values = {-9, 1, 2, 3, 4, -8};
    ggml_backend_tensor_set(root, values.data(), 0, ggml_nbytes(root));
    if (ggml_backend_graph_compute(device, graph) != GGML_STATUS_SUCCESS) return false;
    ggml_backend_tensor_get(root, values.data(), 0, ggml_nbytes(root));
    return values == std::vector<float>({-9, 5, 7, 8, 10, -8});
}

/**
 * @brief Checks byte limits for dense, empty and offset tensors.
 *
 * @param device Backend queried without allocating oversized tensors.
 * @return True if invalid addresses, capacities and strides are rejected.
 */
static bool check_layout(ggml_backend_t device) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    if (!ctx) return false;
    auto * root = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 18);
    auto * input = ggml_view_2d(ctx.get(), root, 4, 4, 16, 4);
    auto * bias = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, 2, 2, 2);
    auto * dst = ggml_add_rel_pos(ctx.get(), input, bias, bias);
    if (!ggml_backend_supports_op(device, dst)) return false;
    input->view_offs = 1;
    if (ggml_backend_supports_op(device, dst)) return false;
    input->view_offs = 12;
    if (ggml_backend_supports_op(device, dst)) return false;
    input->view_offs = 4;
    dst->nb[3] = size_t(INT64_MAX) + 1;
    if (ggml_backend_supports_op(device, dst)) return false;

    auto * huge = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, 4, 4, 1, 1LL << 57);
    if (ggml_backend_supports_op(device, ggml_add_rel_pos(ctx.get(), huge, bias, bias))) return false;
    auto * empty = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, 4, 4, 1, 0);
    auto * out = ggml_add_rel_pos(ctx.get(), empty, bias, bias);
    if (!ggml_backend_supports_op(device, out)) return false;
    empty->nb[3] = size_t(INT64_MAX) + 1;
    return !ggml_backend_supports_op(device, out);
}

/**
 * @brief Runs ADD_REL_POS value, alias and layout regressions.
 *
 * @return Zero if all cases pass.
 */
int main() {
    ggml_backend_load_all();
    ggml_backend_ptr device(ggml_backend_init_by_name("allspark:0", nullptr));
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    if (!device || !cpu) return 1;
    const bool normal = check_add_rel_pos(device.get(), cpu.get(), false);
    const bool inplace = check_add_rel_pos(device.get(), cpu.get(), true);
    const bool overlap = check_overlap(device.get());
    const bool layout = check_layout(device.get());
    std::printf("ADD_REL_POS normal=%d inplace=%d overlap=%d layout=%d\n", normal, inplace, overlap, layout);
    return normal && inplace && overlap && layout ? 0 : 1;
}
