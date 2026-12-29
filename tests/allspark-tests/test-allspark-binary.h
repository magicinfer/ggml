#pragma once

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "test-allspark-overlap.h"

#include <cmath>
#include <cstdio>
#include <initializer_list>
#include <vector>

/**
 * @brief Checks the supported input pairs for binary operations that preserve the left type.
 *
 * @param device The AllSpark device to query.
 * @param op The out-of-place ggml constructor.
 * @param inplace The corresponding in-place constructor.
 * @return True if both variants accept exactly the expected input pairs.
 */
static bool check_binary_types(ggml_backend_dev_t device, decltype(&ggml_add) op, decltype(&ggml_add) inplace) {
    bool ok = true;
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    const ggml_type types[] = { GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_F32,
                                GGML_TYPE_I32, GGML_TYPE_I64, GGML_TYPE_I8, GGML_TYPE_I16 };
    for (auto left : types) {
        auto * a = ggml_new_tensor_2d(ctx.get(), left, 4, 2);
        for (auto right : types) {
            auto * b = ggml_new_tensor_2d(ctx.get(), right, 4, 2);
            const bool expected = (left == GGML_TYPE_F32  && right == GGML_TYPE_F32) ||
                                  (left == GGML_TYPE_F16  && (right == GGML_TYPE_F16  || right == GGML_TYPE_F32)) ||
                                  (left == GGML_TYPE_BF16 && (right == GGML_TYPE_BF16 || right == GGML_TYPE_F32));
            for (auto * node : { op(ctx.get(), a, b), inplace(ctx.get(), a, b) }) {
                if (ggml_backend_dev_supports_op(device, node) != expected) {
                    fprintf(stderr, "%s%s(%s, %s): expected support=%d\n", ggml_op_name(node->op),
                            node->view_src ? "_inplace" : "", ggml_type_name(left), ggml_type_name(right), expected);
                    ok = false;
                }
            }
        }
    }
    return ok;
}

/**
 * @brief Checks partially overlapping 16-bit operands.
 *
 * @param device AllSpark backend.
 * @param cpu Reference backend.
 * @param inplace Binary in-place constructor.
 * @return True if the whole buffer matches CPU for exact power-of-two inputs.
 */
static bool check_half_overlap(ggml_backend_t device, ggml_backend_t cpu, decltype(&ggml_add) inplace) {
    for (auto type : { GGML_TYPE_F16, GGML_TYPE_BF16 }) {
        ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
        auto * x = ggml_new_tensor_2d(ctx.get(), type, 32, 2);
        auto * lhs = ggml_view_2d(ctx.get(), x, 13, 2, x->nb[1], 3 * ggml_type_size(type));
        auto * rhs = ggml_view_2d(ctx.get(), x, 13, 2, x->nb[1], 0);
        auto * graph = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(graph, inplace(ctx.get(), lhs, rhs));
        ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), device));
        if (!buffer) return false;
        std::vector<uint16_t> values(64), expected(64);
        for (size_t i = 0; i < values.size(); ++i) {
            const float value = float(1 << (i % 3));
            values[i] = type == GGML_TYPE_F16 ? ggml_fp32_to_fp16(value) : ggml_fp32_to_bf16(value).bits;
        }
        ggml_backend_tensor_set(x, values.data(), 0, ggml_nbytes(x));
        if (!cpu_snapshot_result(cpu, graph, expected) ||
            ggml_backend_graph_compute(device, graph) != GGML_STATUS_SUCCESS) return false;
        ggml_backend_tensor_get(x, values.data(), 0, ggml_nbytes(x));
        if (values != expected) return false;
    }
    return true;
}

/**
 * @brief Exercises in-place arithmetic on views of a device-produced tensor.
 *
 * Check disjoint interleaved rows, a repeated input with overlapping rows,
 * and a partially aliased right operand against the original input values.
 *
 * @param device AllSpark backend producing the base tensor.
 * @param cpu Fallback backend.
 * @param inplace Binary in-place constructor.
 * @return True if all valid views execute on device and preserve gaps.
 */
static bool check_binary_views(ggml_backend_t device, ggml_backend_t cpu, decltype(&ggml_add) inplace) {
    if (!check_half_overlap(device, cpu, inplace)) return false;
    enum class layout { INTERLEAVED, REPEATED, ALIASED, ALIASED_REPEAT, SHIFTED_ROW };
    for (auto kind : { layout::INTERLEAVED, layout::REPEATED, layout::ALIASED,
                       layout::ALIASED_REPEAT, layout::SHIFTED_ROW }) {
        ggml_context_ptr inputs(ggml_init({ 2 * ggml_tensor_overhead(), nullptr, true }));
        ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
        if (!inputs || !ctx) return false;
        auto * a = ggml_new_tensor_2d(inputs.get(), GGML_TYPE_F32, 64, 8);
        auto * b = ggml_dup_tensor(inputs.get(), a);
        ggml_set_input(a);
        ggml_set_input(b);
        auto * x = ggml_add(ctx.get(), a, b);
        const int plane = kind == layout::INTERLEAVED ? 96 : 192;
        const int offset = kind == layout::SHIFTED_ROW ? 64 : (kind == layout::ALIASED ? 16 : 0);
        const int width = kind == layout::REPEATED || kind == layout::ALIASED_REPEAT ? 16 : 32;
        const int stride = kind == layout::REPEATED ? 8 : 64;
        auto * lhs = ggml_view_3d(ctx.get(), x, 32, 3, 2, x->nb[1], plane * sizeof(float), offset * sizeof(float));
        auto * right = offset || kind == layout::ALIASED_REPEAT ? x : b;
        auto * rhs = ggml_view_3d(ctx.get(), right, width, 3, 2, stride * sizeof(float), x->nb[1] * 3, 0);
        auto * out = inplace(ctx.get(), lhs, rhs);
        auto * invalid = ggml_view_3d(ctx.get(), x, 32, 3, 2, x->nb[1], 80 * sizeof(float), 0);
        if (ggml_backend_supports_op(device, inplace(ctx.get(), invalid, rhs))) return false;
        ggml_set_output(out);
        auto * graph = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(graph, out);
        ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(inputs.get(), device));
        ggml_backend_t backends[] = { device, cpu };
        ggml_backend_sched_ptr sched(ggml_backend_sched_new(backends, nullptr, 2, GGML_DEFAULT_GRAPH_SIZE, false, true));
        if (!buffer || !sched || !ggml_backend_supports_op(device, out) ||
            !ggml_backend_sched_alloc_graph(sched.get(), graph) || !ggml_backend_supports_op(device, out) ||
            ggml_backend_sched_get_n_splits(sched.get()) != 1 ||
            ggml_backend_sched_get_tensor_backend(sched.get(), out) != device || out->data != lhs->data) {
            return false;
        }

        std::vector<float> av(512), bv(512), expected(512), actual(512);
        for (size_t i = 0; i < av.size(); ++i) {
            av[i] = 1.0f + float(i % 19) / 8;
            bv[i] = 1.0f + float(i % 13) / 4;
        }
        ggml_backend_tensor_set(a, av.data(), 0, ggml_nbytes(a));
        ggml_backend_tensor_set(b, bv.data(), 0, ggml_nbytes(b));
        if (!cpu_snapshot_result(cpu, graph, expected) ||
            ggml_backend_sched_graph_compute(sched.get(), graph) != GGML_STATUS_SUCCESS) return false;
        ggml_backend_tensor_get(x, actual.data(), 0, ggml_nbytes(x));
        for (size_t i = 0; i < actual.size(); ++i) {
            if (!std::isfinite(actual[i]) || !std::isfinite(expected[i]) ||
                std::fabs(actual[i] - expected[i]) > 1e-5f) {
                fprintf(stderr, "%s view %d at %zu: got %g, expected %g\n",
                        ggml_op_name(out->op), int(kind), i, actual[i], expected[i]);
                return false;
            }
        }
    }
    return true;
}
