#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cmath>
#include <cstdio>
#include <vector>

static bool check_add_rel_pos(ggml_backend_t device, ggml_backend_t cpu, bool inplace) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    if (!ctx) return false;
    auto * input = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, 9, 6, 2, 2);
    auto * width = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, 3, 2, 3, 2);
    auto * height = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, 3, 2, 3, 2);
    auto * output = inplace ? ggml_add_rel_pos_inplace(ctx.get(), input, width, height)
                            : ggml_add_rel_pos(ctx.get(), input, width, height);
    if (!ggml_backend_supports_op(device, output)) return false;
    ggml_tensor invalid = *output;
    invalid.type = GGML_TYPE_F16;
    if (ggml_backend_supports_op(device, &invalid)) return false;
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, output);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), device));
    if (!buffer) return false;
    for (auto * tensor : {input, width, height}) {
        std::vector<float> values(ggml_nelements(tensor));
        for (size_t index = 0; index < values.size(); ++index) values[index] = float(index % 13) / 8;
        ggml_backend_tensor_set(tensor, values.data(), 0, values.size() * sizeof(float));
    }
    auto copy = ggml_backend_graph_copy(cpu, graph);
    if (!copy.buffer) return false;
    const bool cpu_ok = ggml_backend_graph_compute(cpu, copy.graph) == GGML_STATUS_SUCCESS;
    std::vector<float> expected(ggml_nelements(output));
    if (cpu_ok) ggml_backend_tensor_get(ggml_graph_node(copy.graph, ggml_graph_n_nodes(copy.graph) - 1),
                                       expected.data(), 0, expected.size() * sizeof(float));
    ggml_backend_graph_copy_free(copy);
    if (!cpu_ok || ggml_backend_graph_compute(device, graph) != GGML_STATUS_SUCCESS) return false;
    std::vector<float> actual(expected.size());
    ggml_backend_tensor_get(output, actual.data(), 0, actual.size() * sizeof(float));
    for (size_t index = 0; index < actual.size(); ++index) {
        if (!(std::fabs(actual[index] - expected[index]) <= 0.00012f * (1 + std::fabs(expected[index])))) return false;
    }
    return true;
}

int main() {
    ggml_backend_load_all();
    ggml_backend_ptr device(ggml_backend_init_by_name("allspark:0", nullptr));
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    if (!device || !cpu) return 1;
    const bool normal = check_add_rel_pos(device.get(), cpu.get(), false);
    const bool inplace = check_add_rel_pos(device.get(), cpu.get(), true);
    std::printf("ADD_REL_POS normal: %s, inplace: %s\n", normal ? "PASS" : "FAIL", inplace ? "PASS" : "FAIL");
    return normal && inplace ? 0 : 1;
}
