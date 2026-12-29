#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "test-allspark-overlap.h"

#include <cmath>
#include <cstdio>
#include <vector>

static bool check_acc(ggml_backend_t device, ggml_backend_t cpu, bool inplace) {
    ggml_context_ptr ctx(ggml_init({1024 * 1024, nullptr, true}));
    if (!ctx) return false;
    auto * base = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 8, 4);
    auto * patch = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 3, 2);
    auto * output = inplace ? ggml_acc_inplace(ctx.get(), base, patch, base->nb[1], base->nb[2], base->nb[3], 4)
                            : ggml_acc(ctx.get(), base, patch, base->nb[1], base->nb[2], base->nb[3], 4);
    ggml_tensor invalid = *output;
    invalid.type = GGML_TYPE_I32;
    if (!ggml_backend_supports_op(device, output) || ggml_backend_supports_op(device, &invalid)) return false;
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, output);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), device));
    if (!buffer) return false;
    std::vector<float> base_values(ggml_nelements(base)), patch_values(ggml_nelements(patch));
    for (size_t index = 0; index < base_values.size(); ++index) base_values[index] = float(index) / 8;
    for (size_t index = 0; index < patch_values.size(); ++index) patch_values[index] = float(index + 1) / 4;
    ggml_backend_tensor_set(base, base_values.data(), 0, base_values.size() * sizeof(float));
    ggml_backend_tensor_set(patch, patch_values.data(), 0, patch_values.size() * sizeof(float));
    auto reference = ggml_backend_graph_copy(cpu, graph);
    if (!reference.buffer) return false;
    const bool computed = ggml_backend_graph_compute(cpu, reference.graph) == GGML_STATUS_SUCCESS;
    std::vector<float> expected(base_values.size()), actual(base_values.size());
    if (computed) {
        auto * result = ggml_graph_node(reference.graph, ggml_graph_n_nodes(reference.graph) - 1);
        ggml_backend_tensor_get(result, expected.data(), 0, expected.size() * sizeof(float));
    }
    ggml_backend_graph_copy_free(reference);
    if (!computed || ggml_backend_graph_compute(device, graph) != GGML_STATUS_SUCCESS) return false;
    ggml_backend_tensor_get(output, actual.data(), 0, actual.size() * sizeof(float));
    double error = 0, norm = 0;
    for (size_t index = 0; index < actual.size(); ++index) {
        const double diff = double(actual[index]) - expected[index];
        error += diff * diff;
        norm += double(expected[index]) * expected[index];
    }
    return std::isfinite(error) && error <= 1e-7 * norm;
}

static bool check_overlap(ggml_backend_t device, ggml_backend_t cpu) {
    ggml_context_ptr ctx(ggml_init({1024 * 1024, nullptr, true}));
    if (!ctx) return false;
    auto * base = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 8, 4);
    auto * same = ggml_view_4d(ctx.get(), base, 3, 2, 1, 1, base->nb[1], base->nb[2], base->nb[3], sizeof(float));
    auto * partial = ggml_view_4d(ctx.get(), base, 3, 2, 1, 1, base->nb[1], base->nb[2], base->nb[3], 2 * sizeof(float));
    auto * out = ggml_acc_inplace(ctx.get(), base, same, base->nb[1], base->nb[2], base->nb[3], sizeof(float));
    auto * partial_out = ggml_acc_inplace(ctx.get(), base, partial, base->nb[1], base->nb[2], base->nb[3], sizeof(float));
    auto * row_overlap = ggml_acc_inplace(ctx.get(), base, same, 2 * sizeof(float), base->nb[2], base->nb[3], 0);
    auto * overflow = ggml_acc_inplace(ctx.get(), base, same, base->nb[1], base->nb[2], base->nb[3], 24 * sizeof(float));
    if (!ggml_backend_supports_op(device, out) || !ggml_backend_supports_op(device, partial_out) ||
        ggml_backend_supports_op(device, row_overlap) || ggml_backend_supports_op(device, overflow)) return false;
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, out);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), device));
    if (!buffer) return false;
    std::vector<float> values(32);
    for (size_t index = 0; index < values.size(); ++index) values[index] = float(index) / 8;
    ggml_backend_tensor_set(base, values.data(), 0, values.size() * sizeof(float));
    auto * invalid = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(invalid, row_overlap);
    std::vector<float> expected(32), actual(32);
    if (!ggml_backend_supports_op(device, partial_out) ||
        ggml_backend_graph_compute(device, invalid) != GGML_STATUS_FAILED) return false;
    ggml_backend_tensor_get(base, actual.data(), 0, ggml_nbytes(base));
    if (values != actual) return false;

    auto reference = ggml_backend_graph_copy(cpu, graph);
    if (!reference.buffer) return false;
    const bool computed = ggml_backend_graph_compute(cpu, reference.graph) == GGML_STATUS_SUCCESS;
    if (computed) ggml_backend_tensor_get(ggml_graph_node(reference.graph, ggml_graph_n_nodes(reference.graph) - 1), expected.data(), 0, expected.size() * sizeof(float));
    ggml_backend_graph_copy_free(reference);
    if (!computed || ggml_backend_graph_compute(device, graph) != GGML_STATUS_SUCCESS) return false;
    ggml_backend_tensor_get(out, actual.data(), 0, actual.size() * sizeof(float));
    double error = 0, norm = 0;
    for (size_t index = 0; index < actual.size(); ++index) {
        const double diff = double(actual[index]) - expected[index];
        error += diff * diff;
        norm += double(expected[index]) * expected[index];
    }
    return std::isfinite(error) && error <= 1e-7 * norm;
}

/**
 * @brief Binds an independent patch at the output address before the base copy.
 *
 * @param device AllSpark backend.
 * @return True if ACC uses the original patch despite separate view roots.
 */
static bool check_bound_patch(ggml_backend_t device) {
    ggml_context_ptr ctx(ggml_init({1024 * 1024, nullptr, true}));
    if (!ctx) return false;
    auto * base = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 64);
    auto * patch = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 32);
    auto * out = ggml_acc(ctx.get(), base, patch, base->nb[1], base->nb[2], base->nb[3], 16 * sizeof(float));
    auto * inplace = ggml_acc_inplace(ctx.get(), out, patch, out->nb[1], out->nb[2], out->nb[3], 16 * sizeof(float));
    if (!ggml_backend_supports_op(device, inplace)) return false;

    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_buffer(device, 2 * ggml_nbytes(base)));
    if (!buffer) return false;
    auto * ptr = static_cast<char *>(ggml_backend_buffer_get_base(buffer.get()));
    if (ggml_backend_tensor_alloc(buffer.get(), base, ptr) != GGML_STATUS_SUCCESS ||
        ggml_backend_tensor_alloc(buffer.get(), out, ptr + ggml_nbytes(base)) != GGML_STATUS_SUCCESS ||
        ggml_backend_tensor_alloc(buffer.get(), patch, out->data) != GGML_STATUS_SUCCESS ||
        ggml_backend_view_init(inplace) != GGML_STATUS_SUCCESS ||
        !ggml_backend_supports_op(device, inplace)) return false;

    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, out);
    std::vector<float> values(64, 2.0f), delta(32, 3.0f), actual(64);
    ggml_backend_tensor_set(base, values.data(), 0, ggml_nbytes(base));
    ggml_backend_tensor_set(patch, delta.data(), 0, ggml_nbytes(patch));
    if (ggml_backend_graph_compute(device, graph) != GGML_STATUS_SUCCESS) return false;
    ggml_backend_tensor_get(out, actual.data(), 0, ggml_nbytes(out));
    for (size_t i = 0; i < delta.size(); ++i) values[16 + i] += delta[i];
    return actual == values;
}

/**
 * @brief Checks the mixed scheduler and all columns against the original patch.
 *
 * @param device AllSpark backend producing the base tensor.
 * @param cpu Fallback backend.
 * @param src_col Patch start in floats.
 * @param dst_col Destination start in floats.
 * @param stride Source row stride in floats.
 * @param width Number of columns, including odd widths.
 * @return True for a single device split with the expected in-place result.
 */
static bool check_scheduled_span(ggml_backend_t device, ggml_backend_t cpu, int src_col, int dst_col,
                                 int stride = 64, int width = 32) {
    ggml_context_ptr inputs(ggml_init({ ggml_tensor_overhead() * 2, nullptr, true }));
    ggml_context_ptr ctx(ggml_init({1024 * 1024, nullptr, true}));
    if (!inputs || !ctx) return false;
    auto * a = ggml_new_tensor_2d(inputs.get(), GGML_TYPE_F32, 64, 8);
    auto * b = ggml_dup_tensor(inputs.get(), a);
    ggml_set_input(a);
    ggml_set_input(b);
    auto * x = ggml_add(ctx.get(), a, b);
    auto * patch = ggml_view_2d(ctx.get(), x, width, 8, stride * sizeof(float), src_col * sizeof(float));
    auto * out = ggml_acc_inplace(ctx.get(), x, patch, x->nb[1], x->nb[2], x->nb[3], dst_col * sizeof(float));
    ggml_set_output(out);
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, out);

    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(inputs.get(), device));
    ggml_backend_t backends[] = { device, cpu };
    ggml_backend_sched_ptr sched(ggml_backend_sched_new(backends, nullptr, 2, GGML_DEFAULT_GRAPH_SIZE, false, true));
    if (!buffer || !sched || !ggml_backend_supports_op(device, out) ||
        !ggml_backend_sched_alloc_graph(sched.get(), graph) || !ggml_backend_supports_op(device, out) ||
        ggml_backend_sched_get_n_splits(sched.get()) != 1 ||
        ggml_backend_sched_get_tensor_backend(sched.get(), x) != device ||
        ggml_backend_sched_get_tensor_backend(sched.get(), out) != device ||
        out->view_src != x || out->src[0] != x || out->src[1] != patch || !x->data || out->data != x->data) {
        return false;
    }

    std::vector<float> values(64 * 8, 1.0f), actual(values.size());
    ggml_backend_tensor_set(b, values.data(), 0, ggml_nbytes(b));
    for (int run = 0; run < 2; ++run) {
        if (run) {
            for (size_t i = 0; i < values.size(); ++i) values[i] = float(i) / 8;
        }
        ggml_backend_tensor_set(a, values.data(), 0, ggml_nbytes(a));
        std::vector<float> expected(values.size());
        if (!cpu_snapshot_result(cpu, graph, expected) ||
            ggml_backend_sched_graph_compute(sched.get(), graph) != GGML_STATUS_SUCCESS) return false;
        ggml_backend_tensor_get(out, actual.data(), 0, ggml_nbytes(out));
        if (!run && src_col == 0 && dst_col == 16 && stride == 64 && actual[32] != 4.0f) return false;
        if (actual != expected) {
            std::fprintf(stderr, "ACC mismatch at src=%d dst=%d stride=%d width=%d run=%d\n",
                         src_col, dst_col, stride, width, run);
            return false;
        }
    }
    return true;
}

int main() {
    ggml_backend_load_all();
    ggml_backend_ptr device(ggml_backend_init_by_name("allspark:0", nullptr));
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    if (!device || !cpu) return 1;
    const bool out_of_place = check_acc(device.get(), cpu.get(), false);
    const bool in_place = check_acc(device.get(), cpu.get(), true);
    const bool overlap = check_overlap(device.get(), cpu.get());
    std::printf("ACC out-of-place: %s, in-place: %s, overlap: %s\n", out_of_place ? "PASS" : "FAIL", in_place ? "PASS" : "FAIL", overlap ? "PASS" : "FAIL");
    const bool spans = check_scheduled_span(device.get(), cpu.get(), 0, 32) &&
                       check_scheduled_span(device.get(), cpu.get(), 32, 0) &&
                       check_scheduled_span(device.get(), cpu.get(), 0, 16) &&
                       check_scheduled_span(device.get(), cpu.get(), 16, 0) &&
                       check_scheduled_span(device.get(), cpu.get(), 0, 16, 32) &&
                       check_scheduled_span(device.get(), cpu.get(), 0, 16, 16) &&
                       check_scheduled_span(device.get(), cpu.get(), 0, 1, 64, 19) &&
                       check_scheduled_span(device.get(), cpu.get(), 0, 9, 64, 31);
    std::printf("ACC scheduled overlapping views: %s\n", spans ? "PASS" : "FAIL");
    const bool bound = check_bound_patch(device.get());
    std::printf("ACC patch bound to output: %s\n", bound ? "PASS" : "FAIL");
    return out_of_place && in_place && overlap && spans && bound ? 0 : 1;
}
