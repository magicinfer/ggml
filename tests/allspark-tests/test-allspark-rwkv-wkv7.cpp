#include "test-allspark-recurrent.h"

/**
 * @brief Checks a recurrent graph against CPU, including singleton views.
 *
 * @param device AllSpark backend.
 * @param cpu Reference backend.
 * @param width Channels per head.
 * @param tokens Total tokens.
 * @param batch Number of sequences.
 * @param layout Input view to exercise.
 * @return True if the valid graph matches CPU and invalid inputs are rejected.
 */
static bool run_case(ggml_backend_t device, ggml_backend_t cpu, int64_t width, int64_t tokens,
        int64_t batch, recurrent_layout layout = recurrent_layout::dense) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    if (!ctx) {
        return false;
    }
    auto inputs = recurrent_inputs(ctx.get(), 6, width, tokens, batch, layout);
    auto * output = ggml_rwkv_wkv7(ctx.get(), inputs[0], inputs[1], inputs[2], inputs[3], inputs[4], inputs[5], inputs[6]);
    ggml_tensor half = *inputs[0];
    half.type = GGML_TYPE_F16;
    ggml_tensor invalid = *output;
    invalid.src[0] = &half;
    return !ggml_backend_supports_op(device, &invalid) && check_recurrent_graph(device, cpu, ctx.get(), inputs, 1, output);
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
    return run_case(device.get(), cpu.get(), 64, 4, 2) &&
           run_case(device.get(), cpu.get(), 128, 2, 2) &&
           run_case(device.get(), cpu.get(), 64, 1, 1, recurrent_layout::token_view) &&
           run_case(device.get(), cpu.get(), 64, 1, 1, recurrent_layout::state_view) &&
           run_case(device.get(), cpu.get(), 128, 4, 2, recurrent_layout::head_view) ? 0 : 1;
}
