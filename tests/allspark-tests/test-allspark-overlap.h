#pragma once

#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <vector>

/**
 * @brief Runs a copy of an allocated graph with the same view aliases on CPU.
 *
 * Use one thread so cross-row dependencies have a reproducible order.
 * Compare the whole backing tensor, including gaps and untouched values.
 *
 * @param cpu Reference backend.
 * @param graph Device graph ending in an in-place view.
 * @param expected Storage for the complete root tensor.
 * @return True if CPU execution succeeded and the root size matched.
 */
template <typename T>
static bool cpu_view_result(ggml_backend_t cpu, ggml_cgraph * graph, std::vector<T> & expected) {
    ggml_backend_cpu_set_n_threads(cpu, 1);
    auto copy = ggml_backend_graph_copy(cpu, graph);
    if (!copy.buffer) return false;
    const auto * out = ggml_graph_node(copy.graph, ggml_graph_n_nodes(copy.graph) - 1);
    const auto * root = out->view_src;
    const bool ok = root && ggml_nbytes(root) == expected.size() * sizeof(T) &&
                    ggml_backend_graph_compute(cpu, copy.graph) == GGML_STATUS_SUCCESS;
    if (ok) ggml_backend_tensor_get(root, expected.data(), 0, ggml_nbytes(root));
    ggml_backend_graph_copy_free(copy);
    return ok;
}
