#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cmath>
#include <cstdio>
#include <vector>

using make_op = ggml_tensor * (*)(ggml_context *, ggml_tensor *);

static bool check_values(ggml_tensor * result, const std::vector<float> & expected) {
    std::vector<float> actual(expected.size());
    ggml_backend_tensor_get(result, actual.data(), 0, actual.size() * sizeof(float));
    for (size_t i = 0; i < expected.size(); ++i) {
        if (!std::isfinite(actual[i]) || !std::isfinite(expected[i]) ||
             std::fabs(actual[i] - expected[i]) > 1e-4f * (1 + std::fabs(expected[i]))) {
            std::fprintf(stderr, "%s[%zu] got %g, expected %g\n", ggml_op_desc(result), i, actual[i], expected[i]);
            return false;
        }
    }
    return true;
}

// The same graph must compute the same values with or without gallocr reuse.
// A null factory selects the multi-input ADD_ID case.
static bool check_reuse(ggml_backend_t device, make_op make) {
    std::vector<float> reference(32 * 4 * 2);
    for (bool keep : {true, false}) {
        ggml_context_ptr ctx(ggml_init({2 * 1024 * 1024, nullptr, true}));
        auto * a = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, 32, 4, 2);
        auto * b = ggml_dup_tensor(ctx.get(), a);
        ggml_set_input(a);
        ggml_set_input(b);
        auto * x = ggml_add(ctx.get(), a, b);
        if (keep) ggml_set_output(x);
        auto * table = make ? nullptr : ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 32, 6);
        auto * ids = make ? nullptr : ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, 4, 2);
        auto * y = make ? make(ctx.get(), x) : ggml_add_id(ctx.get(), x, table, ids);
        ggml_set_output(y);
        auto * graph = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(graph, y);
        ggml_gallocr_ptr alloc(ggml_gallocr_new(ggml_backend_get_default_buffer_type(device)));
        if (!ggml_backend_supports_op(device, y) || !ggml_gallocr_alloc_graph(alloc.get(), graph) ||
            !ggml_backend_supports_op(device, y) || y->view_src || !y->data || (x->data == y->data) == keep) {
            std::fprintf(stderr, "%s unexpected support or allocation (keep=%d)\n", ggml_op_desc(y), keep);
            return false;
        }
        std::vector<float> data(reference.size());
        for (size_t i = 0; i < data.size(); ++i) data[i] = (int(i % 23) - 11) * 0.125f;
        ggml_backend_tensor_set(a, data.data(), 0, ggml_nbytes(a));
        std::vector<float> bias(data.size(), 0.0625f);
        ggml_backend_tensor_set(b, bias.data(), 0, ggml_nbytes(b));
        if (!make) {
            const int32_t indices[] = {0, 1, 2, 3, 4, 5, 1, 2};
            ggml_backend_tensor_set(table, data.data(), 0, ggml_nbytes(table));
            ggml_backend_tensor_set(ids, indices, 0, sizeof(indices));
        }
        if (ggml_backend_graph_compute(device, graph) != GGML_STATUS_SUCCESS) return false;
        if (keep) ggml_backend_tensor_get(y, reference.data(), 0, ggml_nbytes(y));
        else if (!check_values(y, reference)) return false;
        if (!keep) std::printf("implicit %s PASS\n", ggml_op_desc(y));
    }
    return true;
}

// Shift the output one element into a larger backing allocation. A forward
// elementwise write would corrupt the next input without a snapshot.
static bool check_shifted(ggml_backend_t device, make_op make, float (*reference)(float)) {
    ggml_context_ptr ctx(ggml_init({2 * 1024 * 1024, nullptr, true}));
    auto * storage = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 66);
    auto * x = ggml_view_1d(ctx.get(), storage, 64, 0);
    auto * y = make(ctx.get(), x);
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, y);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), device));
    if (!buffer) return false;
    std::vector<float> data(66);
    for (int i = 0; i < 66; ++i) data[i] = (i % 11 - 5) * 0.25f;
    ggml_backend_tensor_set(storage, data.data(), 0, ggml_nbytes(storage));
    auto expected = data;
    for (int i = 0; i < 64; ++i) expected[i + 1] = reference(data[i]);
    y->data = static_cast<char *>(storage->data) + sizeof(float);
    return ggml_backend_supports_op(device, y) &&
           ggml_backend_graph_compute(device, graph) == GGML_STATUS_SUCCESS && check_values(storage, expected);
}

static bool check_rows(ggml_backend_t device, bool duplicate) {
    ggml_context_ptr ctx(ggml_init({2 * 1024 * 1024, nullptr, true}));
    auto * target = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 17, 10);
    auto * ids = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I64, 4);
    auto * src = ggml_view_2d(ctx.get(), target, 17, 4, target->nb[1], 0);
    auto * y = ggml_set_rows(ctx.get(), target, src, ids);
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, y);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), device));
    if (!buf || !ggml_backend_supports_op(device, y)) return false;
    std::vector<float> data(170);
    for (size_t i = 0; i < data.size(); ++i) data[i] = float(i);
    const int64_t indices[] = {1, 2, 3, duplicate ? 2 : 4};
    ggml_backend_tensor_set(target, data.data(), 0, ggml_nbytes(target));
    ggml_backend_tensor_set(ids, indices, 0, sizeof(indices));
    auto expected = data;
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 17; ++j) expected[indices[i] * 17 + j] = data[i * 17 + j];
    }
    return ggml_backend_graph_compute(device, graph) == GGML_STATUS_SUCCESS && check_values(y, expected);
}

int main() {
    ggml_backend_load_all();
    ggml_backend_ptr device(ggml_backend_init_by_name("allspark:0", nullptr));
    if (!device) return 1;
    const make_op ops[] = {
        [](ggml_context * c, ggml_tensor * x) { return ggml_scale(c, x, 0.25f); },
        [](ggml_context * c, ggml_tensor * x) { return ggml_scale_bias(c, x, 0.25f, 0.5f); },
        ggml_step, ggml_tanh, ggml_floor, ggml_round, ggml_sqr, ggml_ceil, ggml_trunc,
        ggml_expm1, ggml_gelu_quick, ggml_relu, ggml_hardsigmoid, nullptr,
    };
    for (auto make : ops) if (!check_reuse(device.get(), make)) return 1;
    if (!check_shifted(device.get(), ops[0], [](float v) { return v * 0.25f; }) ||
        !check_shifted(device.get(), ggml_relu, [](float v) { return v > 0 ? v : 0.f; }) ||
        !check_shifted(device.get(), ggml_step, [](float v) { return v > 0 ? 1.f : 0.f; })) return 1;
    std::puts("shifted SCALE, RELU, STEP PASS");
    if (!check_rows(device.get(), false) || !check_rows(device.get(), true)) return 1;
    std::puts("SET_ROWS overlapping updates and duplicate indices PASS");
    return 0;
}
