#include "test-allspark-elementwise.h"

/**
 * @brief Compares a dense or padded combination matrix with CPU.
 *
 * @param backends AllSpark and CPU backends.
 * @param strided Whether to pad the input rows.
 * @param iterations Normalization iterations.
 * @return True if the device output matches CPU within tolerance.
 */
static bool check_comb(const test_backends & backends, bool strided, int32_t iterations) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * mixes = strided ? padded_input(ctx.get(), GGML_TYPE_F32, 24, 3) :
                             ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 24, 3);
    auto * scale = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 3);
    auto * base = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 24);
    auto * dst = ggml_dsv4_hc_comb(ctx.get(), mixes, scale, base, 1e-6f, iterations);
    if (!ggml_backend_supports_op(backends.device.get(), dst)) return false;
    ggml_tensor invalid = *dst;
    invalid.type = GGML_TYPE_F16;
    if (ggml_backend_supports_op(backends.device.get(), &invalid)) return false;
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, dst);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backends.device.get()));
    if (!buffer) return false;
    set_values(mixes, {-1.f, 0.25f, 2.f, 0.5f});
    set_values(scale, {0.2f, -0.1f, 0.5f});
    set_values(base, {0.5f, 1.f, -0.5f});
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

/**
 * @brief Tests logical size and padded row span without allocating data.
 *
 * @param device AllSpark backend.
 * @return True if both bounds are enforced independently.
 */
static bool check_capacity(ggml_backend_t device) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    if (!ctx) {
        return false;
    }
    constexpr int64_t max_elements = INT32_MAX / sizeof(float);
    constexpr int64_t max_tokens = max_elements / 24;
    auto * scale = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 3);
    auto * base = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 24);
    auto * mixes = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 24, max_tokens);
    auto * dst = ggml_dsv4_hc_comb(ctx.get(), mixes, scale, base, 1e-6f, 1);
    if (!ggml_backend_supports_op(device, dst)) {
        return false;
    }

    // Overlapping rows keep the span small even when the logical size exceeds the limit.
    mixes = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 24, max_tokens + 1);
    dst = ggml_dsv4_hc_comb(ctx.get(), mixes, scale, base, 1e-6f, 1);
    if (ggml_backend_supports_op(device, dst)) {
        return false;
    }
    mixes->nb[1] = sizeof(float);
    if (ggml_backend_supports_op(device, dst)) {
        return false;
    }

    mixes = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 24, 2);
    dst = ggml_dsv4_hc_comb(ctx.get(), mixes, scale, base, 1e-6f, 1);
    mixes->nb[1] = (max_elements - 24) * sizeof(float);
    if (!ggml_backend_supports_op(device, dst)) {
        return false;
    }
    mixes->nb[1] += sizeof(float);
    return !ggml_backend_supports_op(device, dst);
}

/**
 * @brief Runs DSV4_HC_COMB layout and capacity regressions.
 *
 * @return Zero if all cases pass.
 */
int main() {
    test_backends backends;
    if (!backends.device || !backends.cpu || !check_capacity(backends.device.get())) return 1;
    for (bool strided : {false, true}) for (int32_t iterations : {1, 4}) {
        if (!check_comb(backends, strided, iterations)) return 1;
    }
    return 0;
}
