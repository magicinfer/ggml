#include "test-allspark-elementwise.h"

enum class scan_layout { dense, state_view, dt_view, decay_view, padded, seq_major };

/**
 * @brief Compares the readouts and all requested state slots against CPU.
 *
 * @param backends AllSpark and CPU backends.
 * @param tokens Number of time steps.
 * @param scalar_decay Use one coefficient per head instead of per state.
 * @param layout Dense inputs, a singleton view or packed x/B/C storage.
 * @return True if the valid scan matches CPU and invalid layouts are rejected.
 */
static bool check_scan(const test_backends & backends, int tokens, bool scalar_decay,
        scan_layout layout = scan_layout::dense) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    if (!ctx) {
        return false;
    }
    const bool seq_major = layout == scan_layout::seq_major;
    const bool packed = seq_major || layout == scan_layout::padded;
    const int seqs = layout == scan_layout::dense || seq_major ? 2 : 1;
    const int heads = layout == scan_layout::decay_view ? 1 : 2;
    const int slots = layout == scan_layout::dt_view || layout == scan_layout::padded ? 2 : 1;
    const int width = packed ? 64 : 4;
    const int dim = packed ? 16 : 2;
    auto * state = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, width, dim, heads, seqs);
    auto * dt = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, heads, tokens, seqs);
    auto * decay = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, scalar_decay ? 1 : width, heads);
    ggml_tensor * xbc = nullptr;
    ggml_tensor * x;
    ggml_tensor * b;
    ggml_tensor * c;
    if (packed) {
        const size_t f = sizeof(float);
        const int inner = dim * heads;
        const int row = inner + 2 * width + 2;
        xbc = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, row, seq_major ? seqs : tokens, seq_major ? tokens : seqs);
        const size_t nt = xbc->nb[seq_major ? 2 : 1];
        const size_t ns = xbc->nb[seq_major ? 1 : 2];
        x = ggml_view_4d(ctx.get(), xbc, dim, heads, tokens, seqs, dim * f, nt, ns, f);
        b = ggml_view_4d(ctx.get(), xbc, width, 1, tokens, seqs, width * f, nt, ns, (1 + inner) * f);
        c = ggml_view_4d(ctx.get(), xbc, width, 1, tokens, seqs, width * f, nt, ns, (1 + inner + width) * f);
    } else {
        x = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, dim, heads, tokens, seqs);
        b = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, width, 1, tokens, seqs);
        c = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, width, 1, tokens, seqs);
    }
    auto * ids = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, seqs);
    if (layout == scan_layout::state_view) {
        state = ggml_view_4d(ctx.get(), state, width, dim, heads, 1, state->nb[1], state->nb[2], 2 * state->nb[3], 0);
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
    set_values(dt, {0.1f, -0.2f});
    set_values(decay, {-0.3f, -0.1f});
    if (xbc) {
        set_values(xbc, {-0.2f, 0.1f, 0.3f, 0.2f, -0.3f, 0.4f, -0.1f});
    } else {
        set_values(x, {-0.2f, 0.1f, 0.3f});
        set_values(b, {0.2f, -0.3f});
        set_values(c, {0.1f, 0.3f, -0.2f});
    }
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
           check_scan(backends, 2, false, scan_layout::decay_view) &&
           check_scan(backends, 2, true, scan_layout::padded) &&
           check_scan(backends, 1, true, scan_layout::seq_major) ? 0 : 1;
}
