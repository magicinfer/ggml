#include "test-allspark-elementwise.h"

static bool check_rwkv(const test_backends & backends, int width, int batch) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    const int heads = 2, tokens = 2 * batch;
    auto * key = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, width, heads, tokens);
    auto * value = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, width, heads, tokens);
    auto * receptance = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, width, heads, tokens);
    auto * first = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, width, heads);
    auto * decay = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, width, heads, tokens);
    auto * state = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, width * width * heads, batch);
    auto * dst = ggml_rwkv_wkv6(ctx.get(), key, value, receptance, first, decay, state);
    if (!ggml_backend_supports_op(backends.device.get(), dst)) return false;
    ggml_tensor invalid = *dst;
    invalid.type = GGML_TYPE_F16;
    if (ggml_backend_supports_op(backends.device.get(), &invalid)) return false;
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, dst);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backends.device.get()));
    if (!buffer) return false;
    set_values(key, {-0.2f, 0.1f, 0.3f});
    set_values(value, {-0.3f, 0.4f, 0.2f});
    set_values(receptance, {0.1f, 0.2f, -0.1f});
    set_values(first, {0.3f, -0.2f});
    set_values(decay, {0.f, 0.5f, 0.8f});
    set_values(state, {0.1f, -0.2f, 0.05f});
    auto copy = ggml_backend_graph_copy(backends.cpu.get(), graph);
    if (!copy.buffer) return false;
    const bool cpu_ok = ggml_backend_graph_compute(backends.cpu.get(), copy.graph) == GGML_STATUS_SUCCESS;
    auto expected = cpu_ok ? read_values(ggml_graph_node(copy.graph, ggml_graph_n_nodes(copy.graph) - 1)) : std::vector<float>{};
    ggml_backend_graph_copy_free(copy);
    if (!cpu_ok || ggml_backend_graph_compute(backends.device.get(), graph) != GGML_STATUS_SUCCESS) return false;
    auto actual = read_values(dst);
    if (actual.size() != expected.size()) return false;
    for (size_t index = 0; index < actual.size(); ++index) {
        if (!std::isfinite(actual[index]) || std::abs(actual[index] - expected[index]) > 0.00012f * (1.f + std::abs(expected[index]))) return false;
    }
    return true;
}

int main() {
    test_backends backends;
    return backends.device && backends.cpu && check_rwkv(backends, 64, 1) &&
           check_rwkv(backends, 128, 2) ? 0 : 1;
}
