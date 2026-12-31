#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cstdio>
#include <cstring>
#include <vector>

/**
 * @brief Compares dense and offset 3D windows against CPU.
 *
 * @param device AllSpark backend.
 * @param cpu Reference backend.
 * @param kernel_type Type of the shape-only kernel.
 * @param strided Use padded input and kernel views.
 * @return True on exact agreement and rejection of misaligned storage.
 */
static bool check_im2col_3d(ggml_backend_t device, ggml_backend_t cpu, ggml_type kernel_type, bool strided) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    if (!ctx) return false;
    auto * weights = ggml_new_tensor_4d(ctx.get(), kernel_type, strided ? 5 : 3, 2, 2, 2);
    auto * kernel = strided ? ggml_view_4d(ctx.get(), weights, 3, 2, 2, 2, weights->nb[1],
                                            weights->nb[2], weights->nb[3], ggml_type_size(kernel_type)) : weights;
    auto * root = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, strided ? 8 : 6, 5, 4, 2);
    auto * input = strided ? ggml_view_4d(ctx.get(), root, 6, 5, 4, 2, root->nb[1], root->nb[2], root->nb[3], sizeof(float)) : root;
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
    if (std::memcmp(actual.data(), expected.data(), ggml_nbytes(output)) || kernel->type != kernel_type) return false;
    input->data = static_cast<char *>(input->data) + 1;
    return !ggml_backend_supports_op(device, output) &&
           ggml_backend_graph_compute(device, graph) == GGML_STATUS_FAILED;
}

/**
 * @brief Checks signed byte spans, positive strides and view bounds.
 *
 * @param device Backend queried without allocating oversized tensors.
 * @return True when invalid descriptors are rejected before dispatch.
 */
static bool check_layout(ggml_backend_t device) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    if (!ctx) return false;
    auto * kernel = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_BF16, 1);
    auto * root = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 10);
    auto * input = ggml_view_2d(ctx.get(), root, 4, 2, 20, 4);
    auto * dst = ggml_im2col_3d(ctx.get(), kernel, input, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1, GGML_TYPE_F32);
    if (!ggml_backend_supports_op(device, dst)) return false;
    input->view_offs = 1;
    if (ggml_backend_supports_op(device, dst)) return false;
    input->view_offs = 8;
    if (ggml_backend_supports_op(device, dst)) return false;
    input->view_offs = 4;
    for (auto * tensor : {kernel, input, dst}) {
        const size_t stride = tensor->nb[3];
        tensor->nb[3] = 0;
        if (ggml_backend_supports_op(device, dst)) return false;
        tensor->nb[3] = size_t(INT64_MAX) + 1;
        if (ggml_backend_supports_op(device, dst)) return false;
        tensor->nb[3] = stride;
    }
    kernel->ne[3] = 1LL << 30;
    if (ggml_backend_supports_op(device, dst)) return false;
    kernel->ne[3] = 1;
    auto * gaps = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 4, 2);
    dst->src[1] = gaps;
    gaps->nb[1] = size_t(INT32_MAX) - 19;
    if (!ggml_backend_supports_op(device, dst)) return false;
    gaps->nb[1] += sizeof(float);
    if (ggml_backend_supports_op(device, dst)) return false;

    auto * scalar = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
    auto * padded = ggml_im2col_3d(ctx.get(), kernel, scalar, 1, 1, 1, 1, 1 << 28, 0, 0, 1, 1, 1, GGML_TYPE_F32);
    return !ggml_backend_supports_op(device, padded);
}

/**
 * @brief Runs IM2COL_3D layout and numerical regressions.
 *
 * @return Zero if all cases pass.
 */
int main() {
    ggml_backend_load_all();
    ggml_backend_ptr device(ggml_backend_init_by_name("allspark:0", nullptr));
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    if (!device || !cpu) return 1;
    const bool contiguous = check_im2col_3d(device.get(), cpu.get(), GGML_TYPE_F32, false);
    const bool strided = check_im2col_3d(device.get(), cpu.get(), GGML_TYPE_F16, true);
    const bool bf16 = check_im2col_3d(device.get(), cpu.get(), GGML_TYPE_BF16, true);
    const bool layout = check_layout(device.get());
    std::printf("IM2COL_3D contiguous=%d strided=%d bf16=%d layout=%d\n", contiguous, strided, bf16, layout);
    return contiguous && strided && bf16 && layout ? 0 : 1;
}
