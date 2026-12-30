#pragma once

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cmath>
#include <cstdio>
#include <vector>

enum class recurrent_layout { dense, token_view, state_view, head_view };

/**
 * @brief Creates contiguous F32 inputs with one optional noncanonical stride.
 *
 * @param ctx Test context.
 * @param count Number of vector inputs before the initial state.
 * @param width Channels per head.
 * @param tokens Total tokens across all sequences.
 * @param batch Number of sequences.
 * @param layout Singleton axis whose byte stride should be doubled.
 * @return Token vectors followed by the state matrix.
 */
static std::vector<ggml_tensor *> recurrent_inputs(ggml_context * ctx, int count, int64_t width,
        int64_t tokens, int64_t batch, recurrent_layout layout) {
    const int64_t heads = layout == recurrent_layout::head_view ? 1 : 2;
    std::vector<ggml_tensor *> inputs;
    for (int i = 0; i < count; ++i) {
        inputs.push_back(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, width, heads, tokens));
    }
    auto * x = inputs.front();
    auto * state = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width * width * heads, batch);
    if (layout == recurrent_layout::token_view) {
        GGML_ASSERT(tokens == 1);
        inputs.front() = ggml_view_3d(ctx, x, width, heads, tokens, x->nb[1], 2 * x->nb[2], 0);
    } else if (layout == recurrent_layout::head_view) {
        inputs.front() = ggml_view_3d(ctx, x, width, heads, tokens, 2 * x->nb[1], x->nb[2], 0);
    } else if (layout == recurrent_layout::state_view) {
        GGML_ASSERT(batch == 1);
        state = ggml_view_2d(ctx, state, state->ne[0], batch, 2 * state->nb[1], 0);
    }
    inputs.push_back(state);
    return inputs;
}

/**
 * @brief Compares one packed output region with the CPU reference.
 *
 * @param actual Device values.
 * @param expected CPU values.
 * @param count Elements in this region.
 * @return True if both the elementwise and normalized error checks pass.
 */
static bool check_recurrent_region(const float * actual, const float * expected, size_t count) {
    double squared_error = 0, squared_reference = 0;
    for (size_t i = 0; i < count; ++i) {
        const double delta = double(actual[i]) - expected[i];
        if (!std::isfinite(delta) || std::fabs(delta) > 0.00012 + 0.00012 * std::fabs(expected[i])) {
            return false;
        }
        squared_error += delta * delta;
        squared_reference += double(expected[i]) * expected[i];
    }
    return squared_error <= 1e-7 * squared_reference;
}

/**
 * @brief Runs the same graph on CPU and AllSpark and checks both output regions.
 *
 * @param device AllSpark backend.
 * @param cpu CPU reference backend.
 * @param ctx Context containing the graph operands.
 * @param inputs Vector inputs and initial state.
 * @param gate Input slot initialized to a constant decay.
 * @param output Graph result holding readouts followed by final states.
 * @return True if both regions match and the backend rejects a real stride gap.
 */
static bool check_recurrent_graph(ggml_backend_t device, ggml_backend_t cpu, ggml_context * ctx,
        const std::vector<ggml_tensor *> & inputs, size_t gate, ggml_tensor * output) {
    if (!ggml_backend_supports_op(device, output)) {
        return false;
    }
    ggml_tensor strided = *inputs.front();
    strided.nb[0] *= 2;
    ggml_tensor invalid = *output;
    invalid.src[0] = &strided;
    if (ggml_backend_supports_op(device, &invalid)) {
        return false;
    }

    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, output);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx, device));
    if (!buffer) {
        return false;
    }
    for (size_t index = 0; index < inputs.size(); ++index) {
        std::vector<float> values(ggml_nelements(inputs[index]));
        for (size_t element = 0; element < values.size(); ++element) {
            values[element] = index == gate ? 0.5f : float(int((element + index * 7) % 19) - 9) * 0.01f;
        }
        ggml_backend_tensor_set(inputs[index], values.data(), 0, values.size() * sizeof(float));
    }
    auto copy = ggml_backend_graph_copy(cpu, graph);
    if (!copy.buffer) {
        return false;
    }
    const bool ok = ggml_backend_graph_compute(cpu, copy.graph) == GGML_STATUS_SUCCESS;
    std::vector<float> expected(ggml_nelements(output)), actual(expected.size());
    if (ok) {
        auto * result = ggml_graph_node(copy.graph, ggml_graph_n_nodes(copy.graph) - 1);
        ggml_backend_tensor_get(result, expected.data(), 0, expected.size() * sizeof(float));
    }
    ggml_backend_graph_copy_free(copy);
    if (!ok || ggml_backend_graph_compute(device, graph) != GGML_STATUS_SUCCESS) {
        return false;
    }
    ggml_backend_tensor_get(output, actual.data(), 0, actual.size() * sizeof(float));
    const size_t split = ggml_nelements(inputs.front());
    const bool readout = check_recurrent_region(actual.data(), expected.data(), split);
    const bool state = check_recurrent_region(actual.data() + split, expected.data() + split, actual.size() - split);
    if (!readout || !state) {
        fprintf(stderr, "%s: readout=%d state=%d\n", ggml_op_name(output->op), readout, state);
    }
    return readout && state;
}
