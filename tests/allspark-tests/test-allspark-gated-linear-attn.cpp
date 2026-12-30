#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cmath>
#include <limits>
#include <vector>

static bool run_case(ggml_backend_t device, ggml_backend_t cpu, int64_t width, int64_t tokens, int64_t batch, float scale) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    std::vector<ggml_tensor *> inputs;
    for (int index = 0; index < 4; ++index) inputs.push_back(ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, width, 2, tokens));
    inputs.push_back(ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, width * width * 2, batch));
    auto * output = ggml_gated_linear_attn(ctx.get(), inputs[0], inputs[1], inputs[2], inputs[3], inputs[4], scale);
    auto * invalid = ggml_gated_linear_attn(ctx.get(), inputs[0], inputs[1], inputs[2], inputs[3], inputs[4], std::numeric_limits<float>::infinity());
    if (!ggml_backend_supports_op(device, output) || ggml_backend_supports_op(device, invalid)) return false;
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, output);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), device));
    if (!buffer) return false;
    for (size_t index = 0; index < inputs.size(); ++index) {
        std::vector<float> values(ggml_nelements(inputs[index]));
        for (size_t element = 0; element < values.size(); ++element) {
            values[element] = index == 3 ? 0.5f : float(int((element + index * 7) % 19) - 9) * 0.01f;
        }
        ggml_backend_tensor_set(inputs[index], values.data(), 0, values.size() * sizeof(float));
    }
    auto copy = ggml_backend_graph_copy(cpu, graph);
    if (!copy.buffer) return false;
    bool ok = ggml_backend_graph_compute(cpu, copy.graph) == GGML_STATUS_SUCCESS;
    std::vector<float> expected(ggml_nelements(output)), actual(expected.size());
    if (ok) ggml_backend_tensor_get(ggml_graph_node(copy.graph, ggml_graph_n_nodes(copy.graph) - 1), expected.data(), 0, expected.size() * sizeof(float));
    ggml_backend_graph_copy_free(copy);
    if (!ok || ggml_backend_graph_compute(device, graph) != GGML_STATUS_SUCCESS) return false;
    ggml_backend_tensor_get(output, actual.data(), 0, actual.size() * sizeof(float));
    double squared_error = 0, squared_reference = 0;
    for (size_t index = 0; index < actual.size(); ++index) {
        if (!std::isfinite(actual[index]) || std::fabs(actual[index] - expected[index]) > 0.00012f + 0.00012f * std::fabs(expected[index])) return false;
        double delta = double(actual[index]) - expected[index];
        squared_error += delta * delta;
        squared_reference += double(expected[index]) * expected[index];
    }
    return squared_error <= 1e-7 * squared_reference;
}

int main() {
    ggml_backend_ptr device(ggml_backend_init_by_name("allspark:0", nullptr));
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    if (!device || !cpu) return 1;
    return run_case(device.get(), cpu.get(), 64, 4, 2, -0.125f) &&
           run_case(device.get(), cpu.get(), 128, 2, 2, 0.0f) ? 0 : 1;
}
