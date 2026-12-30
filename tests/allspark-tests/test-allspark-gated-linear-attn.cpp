#include "test-allspark-recurrent.h"

#include <limits>

/**
 * @brief Checks a recurrent graph against CPU, including singleton views.
 *
 * @param device AllSpark backend.
 * @param cpu Reference backend.
 * @param width Channels per head.
 * @param tokens Total tokens.
 * @param batch Number of sequences.
 * @param scale Readout scale.
 * @param layout Input view to exercise.
 * @return True if the valid graph matches CPU and invalid inputs are rejected.
 */
static bool run_case(ggml_backend_t device, ggml_backend_t cpu, int64_t width, int64_t tokens,
        int64_t batch, float scale, recurrent_layout layout = recurrent_layout::dense) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    if (!ctx) {
        return false;
    }
    auto inputs = recurrent_inputs(ctx.get(), 4, width, tokens, batch, layout);
    auto * output = ggml_gated_linear_attn(ctx.get(), inputs[0], inputs[1], inputs[2], inputs[3], inputs[4], scale);
    auto * invalid = ggml_gated_linear_attn(ctx.get(), inputs[0], inputs[1], inputs[2], inputs[3], inputs[4],
            std::numeric_limits<float>::infinity());
    return !ggml_backend_supports_op(device, invalid) && check_recurrent_graph(device, cpu, ctx.get(), inputs, 3, output);
}

/**
 * @brief Runs dense and singleton-stride regression cases.
 *
 * @return Zero if all cases pass.
 */
int main() {
    ggml_backend_ptr device(ggml_backend_init_by_name("allspark:0", nullptr));
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    if (!device || !cpu) {
        return 1;
    }
    return run_case(device.get(), cpu.get(), 64, 4, 2, -0.125f) &&
           run_case(device.get(), cpu.get(), 128, 2, 2, 0.0f) &&
           run_case(device.get(), cpu.get(), 64, 1, 1, 0.125f, recurrent_layout::token_view) &&
           run_case(device.get(), cpu.get(), 64, 1, 1, 0.125f, recurrent_layout::state_view) &&
           run_case(device.get(), cpu.get(), 128, 4, 2, 0.125f, recurrent_layout::head_view) ? 0 : 1;
}
