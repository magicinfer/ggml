#include "test-allspark-elementwise.h"

/**
 * @brief Checks the FP16 table lookup byte for byte, including signed zeros.
 *
 * @param backends AllSpark and CPU backends.
 * @param width Equal query and key lengths.
 * @param dim Number of elements per table entry.
 * @param padded Use an offset view with padding on the singleton row axis.
 * @return True if the lookup matches CPU and F32 input is rejected.
 */
static bool check_get_rel_pos(const test_backends & backends, int width, int dim, bool padded = false) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    if (!ctx) return false;
    auto * input = padded ? padded_input(ctx.get(), GGML_TYPE_F16, dim, 2 * width - 1) :
                            ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, dim, 2 * width - 1);
    auto * dst = ggml_get_rel_pos(ctx.get(), input, width, width);
    if (!ggml_backend_supports_op(backends.device.get(), dst)) return false;
    ggml_tensor invalid_input = *input;
    invalid_input.type = GGML_TYPE_F32;
    ggml_tensor invalid = *dst;
    invalid.src[0] = &invalid_input;
    if (ggml_backend_supports_op(backends.device.get(), &invalid)) return false;
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, dst);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backends.device.get()));
    if (!buffer) return false;
    set_values(input, {-1.f, 0.25f, 2.f, 0.5f, -0.0f, 0.0f});
    auto copy = ggml_backend_graph_copy(backends.cpu.get(), graph);
    if (!copy.buffer) return false;
    const bool cpu_ok = ggml_backend_graph_compute(backends.cpu.get(), copy.graph) == GGML_STATUS_SUCCESS;
    auto expected = cpu_ok ? read_storage(ggml_graph_node(copy.graph, ggml_graph_n_nodes(copy.graph) - 1)) : std::vector<uint8_t>{};
    ggml_backend_graph_copy_free(copy);
    if (!cpu_ok || ggml_backend_graph_compute(backends.device.get(), graph) != GGML_STATUS_SUCCESS) return false;
    return read_storage(dst) == expected;
}

/**
 * @brief Runs dense and single-row lookup regressions.
 *
 * @return Zero if all cases pass.
 */
int main() {
    test_backends backends;
    return backends.device && backends.cpu && check_get_rel_pos(backends, 1, 1) &&
           check_get_rel_pos(backends, 3, 7) && check_get_rel_pos(backends, 14, 64) &&
           check_get_rel_pos(backends, 1, 7, true) ? 0 : 1;
}
