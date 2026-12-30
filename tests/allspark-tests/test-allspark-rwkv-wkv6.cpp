#include "test-allspark-recurrent.h"

/**
 * @brief Compares WKV6 readouts and final states with the CPU backend.
 *
 * @param device AllSpark backend.
 * @param cpu Reference backend.
 * @param width Channels per head.
 * @param tokens Total tokens across all sequences.
 * @param batch Number of sequences.
 * @param layout Singleton stride to vary on the input views.
 * @return True if the graph matches CPU and invalid layouts are rejected.
 */
static bool check_rwkv(ggml_backend_t device, ggml_backend_t cpu, int64_t width, int64_t tokens,
        int64_t batch, recurrent_layout layout = recurrent_layout::dense) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    if (!ctx) {
        return false;
    }
    auto inputs = recurrent_inputs(ctx.get(), 4, width, tokens, batch, layout);
    auto * first = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, width, inputs[0]->ne[1]);
    if (layout == recurrent_layout::head_view) {
        first = ggml_view_2d(ctx.get(), first, width, 1, 2 * first->nb[1], 0);
    }
    inputs.insert(inputs.begin() + 3, first);
    auto * dst = ggml_rwkv_wkv6(ctx.get(), inputs[0], inputs[1], inputs[2], first, inputs[4], inputs[5]);
    ggml_tensor invalid = *dst;
    invalid.type = GGML_TYPE_F16;
    return !ggml_backend_supports_op(device, &invalid) &&
           check_recurrent_graph(device, cpu, ctx.get(), inputs, 4, dst);
}

/**
 * @brief Checks the packed F32 output byte limit without allocating data.
 *
 * @param device AllSpark backend.
 * @return True if only the last representable token count is accepted.
 */
static bool check_capacity(ggml_backend_t device) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    if (!ctx) {
        return false;
    }
    constexpr int64_t width = 64;
    constexpr int64_t max_rows = INT64_MAX / sizeof(float) / width;
    auto * key = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, width, 1, 1);
    auto * first = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, width, 1);
    auto * state = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, width * width, 1);
    auto * dst = ggml_rwkv_wkv6(ctx.get(), key, key, key, first, key, state);
    key->ne[2] = max_rows - width;
    dst->ne[1] = max_rows;
    if (!ggml_backend_supports_op(device, dst)) {
        return false;
    }
    ++key->ne[2];
    ++dst->ne[1];
    return !ggml_backend_supports_op(device, dst);
}

/**
 * @brief Runs dense, singleton-view and capacity regressions.
 *
 * @return Zero if all cases pass.
 */
int main() {
    ggml_backend_ptr device(ggml_backend_init_by_name("allspark:0", nullptr));
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    if (!device || !cpu) {
        return 1;
    }
    return check_capacity(device.get()) &&
           check_rwkv(device.get(), cpu.get(), 64, 2, 1) &&
           check_rwkv(device.get(), cpu.get(), 128, 4, 2) &&
           check_rwkv(device.get(), cpu.get(), 64, 1, 1, recurrent_layout::token_view) &&
           check_rwkv(device.get(), cpu.get(), 64, 1, 1, recurrent_layout::state_view) &&
           check_rwkv(device.get(), cpu.get(), 64, 2, 1, recurrent_layout::head_view) ? 0 : 1;
}
