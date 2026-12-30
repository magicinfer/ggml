#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cstdio>
#include <cstring>
#include <vector>

static bool check_im2col_3d(ggml_backend_t device, ggml_backend_t cpu, ggml_type kernel_type, bool strided) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    if (!ctx) return false;
    auto * kernel = ggml_new_tensor_4d(ctx.get(), kernel_type, 3, 2, 2, 2);
    auto * root = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, strided ? 8 : 6, 5, 4, 2);
    auto * input = strided ? ggml_view_4d(ctx.get(), root, 6, 5, 4, 2, root->nb[1], root->nb[2], root->nb[3], 0) : root;
    auto * output = ggml_im2col_3d(ctx.get(), kernel, input, 2, 1, 1, 1, 1, 0, 0, 1, 1, 1, GGML_TYPE_F32);
    if (!ggml_backend_supports_op(device, output)) return false;
    ggml_tensor invalid = *output;
    invalid.type = GGML_TYPE_I32;
    if (ggml_backend_supports_op(device, &invalid)) return false;
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, output);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), device));
    if (!buffer) return false;
    std::vector<float> values(ggml_nelements(root));
    for (size_t index = 0; index < values.size(); ++index) values[index] = float(index % 13) / 8;
    ggml_backend_tensor_set(root, values.data(), 0, values.size() * sizeof(float));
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
    return std::memcmp(actual.data(), expected.data(), actual.size() * sizeof(float)) == 0;
}

int main() {
    ggml_backend_load_all();
    ggml_backend_ptr device(ggml_backend_init_by_name("allspark:0", nullptr));
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    if (!device || !cpu) return 1;
    const bool contiguous = check_im2col_3d(device.get(), cpu.get(), GGML_TYPE_F32, false);
    const bool strided = check_im2col_3d(device.get(), cpu.get(), GGML_TYPE_F16, true);
    const bool bf16 = check_im2col_3d(device.get(), cpu.get(), GGML_TYPE_BF16, false);
    std::printf("IM2COL_3D contiguous: %s, strided: %s, BF16 kernel: %s\n",
        contiguous ? "PASS" : "FAIL", strided ? "PASS" : "FAIL", bf16 ? "PASS" : "FAIL");
    return contiguous && strided && bf16 ? 0 : 1;
}
