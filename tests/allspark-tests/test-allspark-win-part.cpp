#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cstdio>
#include <cstring>
#include <vector>

/**
 * @brief Compares padded and exact windows byte for byte with CPU.
 *
 * @param device AllSpark backend.
 * @param cpu Reference backend.
 * @param single Use offset storage with noncanonical singleton strides.
 * @return True if partitioning preserves both data and view metadata.
 */
static bool check_win_part(ggml_backend_t device, ggml_backend_t cpu, bool single) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    if (!ctx) return false;
    auto * root = single ? ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 29) :
                           ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, 3, 5, 4, 1);
    auto * input = single ? ggml_view_4d(ctx.get(), root, 3, 3, 3, 1, 12, 36, 116, 4) : root;
    auto * output = ggml_win_part(ctx.get(), input, 3);
    if (single) output->nb[3] = 120;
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
    if (std::memcmp(actual.data(), expected.data(), ggml_nbytes(output)) ||
        (single && (input->nb[3] != 116 || output->nb[3] != 120))) return false;
    output->data = static_cast<char *>(output->data) + 1;
    return !ggml_backend_supports_op(device, output) &&
           ggml_backend_graph_compute(device, graph) == GGML_STATUS_FAILED;
}

/**
 * @brief Rejects bad view offsets, row gaps and oversized padded grids.
 *
 * @param device Backend queried without allocating oversized tensors.
 * @return True for correct support decisions at the signed byte limit.
 */
static bool check_layout(ggml_backend_t device) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    if (!ctx) return false;
    auto * base = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 18);
    auto * input = ggml_view_2d(ctx.get(), base, 4, 4, 16, 4);
    auto * output = ggml_win_part(ctx.get(), input, 2);
    if (!ggml_backend_supports_op(device, output)) return false;
    input->view_offs = 1;
    if (ggml_backend_supports_op(device, output)) return false;
    input->view_offs = 12;
    if (ggml_backend_supports_op(device, output)) return false;
    input->view_offs = 4;
    input->nb[1] = 0;
    if (ggml_backend_supports_op(device, output)) return false;
    auto * scalar = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
    auto * large = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1LL << 29);
    return ggml_backend_supports_op(device, ggml_win_part(ctx.get(), scalar, 23170)) &&
           !ggml_backend_supports_op(device, ggml_win_part(ctx.get(), scalar, 23171)) &&
           !ggml_backend_supports_op(device, ggml_win_part(ctx.get(), large, 1));
}

/**
 * @brief Runs WIN_PART layout and numerical regressions.
 *
 * @return Zero if all cases pass.
 */
int main() {
    ggml_backend_load_all();
    ggml_backend_ptr device(ggml_backend_init_by_name("allspark:0", nullptr));
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    if (!device || !cpu) return 1;
    const bool result = check_layout(device.get()) && check_win_part(device.get(), cpu.get(), false) &&
                        check_win_part(device.get(), cpu.get(), true);
    std::printf("WIN_PART: %s\n", result ? "PASS" : "FAIL");
    return result ? 0 : 1;
}
