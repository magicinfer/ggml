#include "test-allspark-elementwise.h"

enum class scan_layout { dense, state_view, dt_view, decay_view };

/**
 * @brief Compares the readouts and all requested state slots against CPU.
 *
 * @param backends AllSpark and CPU backends.
 * @param tokens Number of time steps.
 * @param scalar_decay Use one coefficient per head instead of per state.
 * @param layout Input with a noncanonical singleton stride.
 * @return True if the valid scan matches CPU and invalid layouts are rejected.
 */
static bool check_scan(const test_backends & backends, int tokens, bool scalar_decay,
        scan_layout layout = scan_layout::dense) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    if (!ctx) {
        return false;
    }
    const int seqs = layout == scan_layout::dense ? 2 : 1;
    const int heads = layout == scan_layout::decay_view ? 1 : 2;
    const int slots = layout == scan_layout::dt_view ? 2 : 1;
    auto * state = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, 4, 2, heads, seqs);
    auto * x = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, 2, heads, tokens, seqs);
    auto * dt = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, heads, tokens, seqs);
    auto * decay = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, scalar_decay ? 1 : 4, heads);
    auto * b = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, 4, 1, tokens, seqs);
    auto * c = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, 4, 1, tokens, seqs);
    auto * ids = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, seqs);
    if (layout == scan_layout::state_view) {
        state = ggml_view_4d(ctx.get(), state, 4, 2, heads, 1, state->nb[1], state->nb[2], 2 * state->nb[3], 0);
    } else if (layout == scan_layout::dt_view) {
        dt = ggml_view_3d(ctx.get(), dt, heads, tokens, 1, dt->nb[1], 2 * dt->nb[2], 0);
    } else if (layout == scan_layout::decay_view) {
        decay = ggml_view_2d(ctx.get(), decay, decay->ne[0], 1, 2 * decay->nb[1], 0);
    }
    auto * dst = ggml_ssm_scan(ctx.get(), state, x, dt, decay, b, c, ids, slots);
    if (!ggml_backend_supports_op(backends.device.get(), dst)) return false;
    ggml_tensor invalid = *dst;
    invalid.type = GGML_TYPE_F16;
    if (ggml_backend_supports_op(backends.device.get(), &invalid)) return false;
    if (tokens > 1) {
        ggml_tensor gap = *dt;
        gap.nb[1] *= 2;
        invalid = *dst;
        invalid.src[2] = &gap;
        if (ggml_backend_supports_op(backends.device.get(), &invalid)) return false;
    }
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
    const int32_t index[] = {seqs - 1, 0};
    ggml_backend_tensor_set(ids, index, 0, seqs * sizeof(int32_t));
    auto copy = ggml_backend_graph_copy(backends.cpu.get(), graph);
    if (!copy.buffer) return false;
    const bool cpu_ok = ggml_backend_graph_compute(backends.cpu.get(), copy.graph) == GGML_STATUS_SUCCESS;
    auto expected = cpu_ok ? read_values(ggml_graph_node(copy.graph, ggml_graph_n_nodes(copy.graph) - 1)) : std::vector<float>{};
    ggml_backend_graph_copy_free(copy);
    if (!cpu_ok || ggml_backend_graph_compute(backends.device.get(), graph) != GGML_STATUS_SUCCESS) return false;
    auto actual = read_values(dst);
    if (actual.size() != expected.size()) return false;
    for (size_t i = 0; i < actual.size(); ++i) {
        if (!std::isfinite(actual[i]) || std::abs(actual[i] - expected[i]) > 0.00012f * (1.f + std::abs(expected[i]))) {
            return false;
        }
    }
    return true;
}

/**
 * @brief Checks the packed output, padded input and overlapping input limits.
 *
 * @param device AllSpark backend queried with metadata only.
 * @return True if both sides of each signed byte limit are classified correctly.
 */
static bool check_capacity(ggml_backend_t device) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    if (!ctx) {
        return false;
    }
    constexpr int64_t limit = INT32_MAX / sizeof(float);
    auto * x = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, 1, 1, 2, 1);
    auto * dt = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, 1, 2, 1);
    auto * decay = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 1, 1);
    auto * ids = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 1);
    auto * state = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, 1, 1, 1, 1);
    auto * bc = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, 1, 1, 2, 1);
    auto supports = [&](int64_t slots) {
        return ggml_backend_supports_op(device, ggml_ssm_scan(ctx.get(), state, x, dt, decay, bc, bc, ids, slots));
    };

    // Two readouts followed by one element per snapshot.
    if (!supports(limit - 2) || supports(limit - 1)) return false;

    x->nb[2] = (limit - 1) * sizeof(float);
    if (!supports(1)) return false;
    x->nb[2] += sizeof(float);
    if (supports(1)) return false;
    x->nb[2] = sizeof(float);

    // Overlap the two coefficient rows to isolate logical size from storage span.
    for (int64_t width : {limit / 2, limit / 2 + 1}) {
        state = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, width, 1, 1, 1);
        bc = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, width, 1, 2, 1);
        bc->nb[2] = sizeof(float);
        if (supports(1) != (width == limit / 2)) return false;
    }
    return true;
}

/**
 * @brief Runs the layout and capacity regressions for both decay modes.
 *
 * @return Zero if all cases pass.
 */
int main() {
    test_backends backends;
    return backends.device && backends.cpu && check_capacity(backends.device.get()) &&
           check_scan(backends, 1, true) && check_scan(backends, 2, true) && check_scan(backends, 2, false) &&
           check_scan(backends, 2, true, scan_layout::state_view) &&
           check_scan(backends, 2, true, scan_layout::dt_view) &&
           check_scan(backends, 2, false, scan_layout::decay_view) ? 0 : 1;
}
