#pragma once

#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <vector>

/**
 * @brief Computes the CPU reference with an independent copy of the read operand.
 *
 * Insert DUP after the producer so every read sees the original values.
 * Compare the whole backing tensor, including gaps and untouched values.
 *
 * @param cpu Reference backend.
 * @param graph Device graph ending in an in-place view.
 * @param expected Storage for the complete root tensor.
 * @return True if CPU execution succeeded and the root size matched.
 */
template <typename T>
static bool cpu_snapshot_result(ggml_backend_t cpu, ggml_cgraph * graph, std::vector<T> & expected) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, false }));
    if (!ctx) return false;
    auto copy = ggml_backend_graph_copy(cpu, graph);
    if (!copy.buffer) return false;
    auto * out = ggml_graph_node(copy.graph, ggml_graph_n_nodes(copy.graph) - 1);
    const auto * root = out->view_src;
    auto & input = out->src[out->op == GGML_OP_CPY ? 0 : 1];
    input = ggml_dup(ctx.get(), input);
    auto * reference = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(reference, out);
    const bool ok = root && ggml_nbytes(root) == expected.size() * sizeof(T) &&
                    ggml_backend_graph_compute(cpu, reference) == GGML_STATUS_SUCCESS;
    if (ok) ggml_backend_tensor_get(root, expected.data(), 0, ggml_nbytes(root));
    ggml_backend_graph_copy_free(copy);
    return ok;
}
