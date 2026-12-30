#include "test-allspark-elementwise.h"

static bool check_mask(const test_backends & backends, ggml_type type, bool optional) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * mask = ggml_new_tensor_4d(ctx.get(), type, 8, 1, 1, 1);
    auto * top = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_I32, 3, 2, 1, 1);
    auto * score = optional ? ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, 4, 2, 1, 1) : nullptr;
    auto * blocks = optional ? ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, 2, 4) : nullptr;
    auto * extra = optional ? ggml_new_tensor_4d(ctx.get(), GGML_TYPE_I32, 1, 2, 1, 1) : nullptr;
    auto * dst = ggml_top_k_mask(ctx.get(), mask, top, score, blocks, extra);
    if (!ggml_backend_supports_op(backends.device.get(), dst)) return false;
    ggml_tensor invalid = *dst;
    invalid.type = GGML_TYPE_I32;
    if (ggml_backend_supports_op(backends.device.get(), &invalid)) return false;
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, dst);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backends.device.get()));
    if (!buffer) return false;
    set_values(mask, {-1.f, 0.25f, 2.f, 0.5f});
    const int32_t picks[] = {0, 1, -1, 3, 2, 1};
    ggml_backend_tensor_set(top, picks, 0, sizeof(picks));
    if (optional) {
        set_values(score, {1.f, -1.f, 0.f, 2.f});
        const int32_t cells[] = {0, 1, 2, 3, 4, 5, 6, 7};
        const int32_t extras[] = {7, 0};
        ggml_backend_tensor_set(blocks, cells, 0, sizeof(cells));
        ggml_backend_tensor_set(extra, extras, 0, sizeof(extras));
    }
    auto copy = ggml_backend_graph_copy(backends.cpu.get(), graph);
    if (!copy.buffer) return false;
    const bool cpu_ok = ggml_backend_graph_compute(backends.cpu.get(), copy.graph) == GGML_STATUS_SUCCESS;
    auto expected = cpu_ok ? read_storage(ggml_graph_node(copy.graph, ggml_graph_n_nodes(copy.graph) - 1)) : std::vector<uint8_t>{};
    ggml_backend_graph_copy_free(copy);
    if (!cpu_ok || ggml_backend_graph_compute(backends.device.get(), graph) != GGML_STATUS_SUCCESS) return false;
    return read_storage(dst) == expected;
}

int main() {
    test_backends backends;
    if (!backends.device || !backends.cpu) return 1;
    for (auto type : {GGML_TYPE_F16, GGML_TYPE_F32}) for (bool optional : {false, true}) {
        if (!check_mask(backends, type, optional)) return 1;
    }
    return 0;
}
