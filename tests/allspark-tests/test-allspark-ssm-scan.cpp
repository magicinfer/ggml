#include "test-allspark-elementwise.h"

static bool check_scan(const test_backends & backends, int tokens, bool scalar_decay) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * state = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, 4, 2, 2, 2);
    auto * x = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, 2, 2, tokens, 2);
    auto * dt = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, 2, tokens, 2);
    auto * decay = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, scalar_decay ? 1 : 4, 2);
    auto * b = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, 4, 1, tokens, 2);
    auto * c = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, 4, 1, tokens, 2);
    auto * ids = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 2);
    auto * dst = ggml_ssm_scan(ctx.get(), state, x, dt, decay, b, c, ids, 1);
    if (!ggml_backend_supports_op(backends.device.get(), dst)) return false;
    ggml_tensor invalid = *dst;
    invalid.type = GGML_TYPE_F16;
    if (ggml_backend_supports_op(backends.device.get(), &invalid)) return false;
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, dst);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backends.device.get()));
    if (!buffer) return false;
    set_values(state, {-0.1f, 0.2f, 0.3f});
    set_values(x, {-0.2f, 0.1f, 0.3f});
    set_values(dt, {0.1f, -0.2f});
    set_values(decay, {-0.3f, -0.1f});
    set_values(b, {0.2f, -0.3f});
    set_values(c, {0.1f, 0.3f, -0.2f});
    const int32_t index[] = {1, 0};
    ggml_backend_tensor_set(ids, index, 0, sizeof(index));
    auto copy = ggml_backend_graph_copy(backends.cpu.get(), graph);
    if (!copy.buffer) return false;
    const bool cpu_ok = ggml_backend_graph_compute(backends.cpu.get(), copy.graph) == GGML_STATUS_SUCCESS;
    auto expected = cpu_ok ? read_values(ggml_graph_node(copy.graph, ggml_graph_n_nodes(copy.graph) - 1)) : std::vector<float>{};
    ggml_backend_graph_copy_free(copy);
    if (!cpu_ok || ggml_backend_graph_compute(backends.device.get(), graph) != GGML_STATUS_SUCCESS) return false;
    auto actual = read_values(dst);
    if (actual.size() != expected.size()) return false;
    for (size_t index_out = 0; index_out < actual.size(); ++index_out) {
        if (!std::isfinite(actual[index_out]) || std::abs(actual[index_out] - expected[index_out]) > 0.00012f * (1.f + std::abs(expected[index_out]))) return false;
    }
    return true;
}

int main() {
    test_backends backends;
    return backends.device && backends.cpu && check_scan(backends, 1, true) &&
           check_scan(backends, 2, true) && check_scan(backends, 2, false) ? 0 : 1;
}
