#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "test-allspark-overlap.h"

#include <algorithm>
#include <cstdio>
#include <vector>

enum class set_api { GENERAL, SET_1D, SET_2D };

static bool check_set(ggml_backend_t device, ggml_backend_t cpu, ggml_type type, set_api api, bool inplace, bool padded) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    if (!ctx) return false;
    const bool one_dim = api == set_api::SET_1D;
    auto * input = one_dim ? ggml_new_tensor_1d(ctx.get(), type, 8) : ggml_new_tensor_2d(ctx.get(), type, 8, 4);
    auto * patch_storage = one_dim ? ggml_new_tensor_1d(ctx.get(), type, 3) :
                                    ggml_new_tensor_2d(ctx.get(), type, padded ? 6 : 3, 2);
    auto * patch = padded ? ggml_view_2d(ctx.get(), patch_storage, 3, 2, patch_storage->nb[1], 0) : patch_storage;
    const size_t offset = ggml_element_size(input);
    ggml_tensor * output = nullptr;
    if (one_dim) {
        output = inplace ? ggml_set_1d_inplace(ctx.get(), input, patch, offset) :
                           ggml_set_1d(ctx.get(), input, patch, offset);
    } else if (api == set_api::SET_2D) {
        const size_t nb1 = 2 * input->nb[1];
        output = inplace ? ggml_set_2d_inplace(ctx.get(), input, patch, nb1, offset) :
                           ggml_set_2d(ctx.get(), input, patch, nb1, offset);
    } else {
        output = inplace ? ggml_set_inplace(ctx.get(), input, patch, input->nb[1], input->nb[2], input->nb[3], offset) :
                           ggml_set(ctx.get(), input, patch, input->nb[1], input->nb[2], input->nb[3], offset);
    }
    if (!ggml_backend_supports_op(device, output)) return false;
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, output);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), device));
    if (!buffer) return false;
    std::vector<int32_t> input_data(ggml_nelements(input)), patch_data(ggml_nelements(patch_storage));
    for (size_t index = 0; index < input_data.size(); ++index) input_data[index] = int32_t(index);
    for (size_t index = 0; index < patch_data.size(); ++index) patch_data[index] = int32_t(index + 100);
    ggml_backend_tensor_set(input, input_data.data(), 0, input_data.size() * sizeof(int32_t));
    ggml_backend_tensor_set(patch_storage, patch_data.data(), 0, patch_data.size() * sizeof(int32_t));
    auto copy = ggml_backend_graph_copy(cpu, graph);
    if (!copy.buffer) return false;
    const bool cpu_ok = ggml_backend_graph_compute(cpu, copy.graph) == GGML_STATUS_SUCCESS;
    std::vector<int32_t> expected(input_data.size());
    if (cpu_ok) {
        auto * result = ggml_graph_node(copy.graph, ggml_graph_n_nodes(copy.graph) - 1);
        ggml_backend_tensor_get(result, expected.data(), 0, expected.size() * sizeof(int32_t));
    }
    ggml_backend_graph_copy_free(copy);
    if (!cpu_ok || ggml_backend_graph_compute(device, graph) != GGML_STATUS_SUCCESS) return false;
    std::vector<int32_t> actual(expected.size());
    ggml_backend_tensor_get(output, actual.data(), 0, actual.size() * sizeof(int32_t));
    if (actual != expected) return false;
    ggml_backend_tensor_get(input, actual.data(), 0, actual.size() * sizeof(int32_t));
    return actual == (inplace ? expected : input_data);
}

/**
 * @brief Exercises a shared view and independently bound output storage.
 *
 * @param device AllSpark backend.
 * @param cpu Reference backend.
 * @param inplace Select an aliased patch or a separate base copy.
 * @param type Storage type for the bitwise copy.
 * @return True if live reads match CPU and independent copies preserve the patch.
 */
static bool check_patch_overlap(ggml_backend_t device, ggml_backend_t cpu, bool inplace, ggml_type type) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    if (!ctx) return false;
    auto * base = ggml_new_tensor_1d(ctx.get(), type, 64);
    auto * patch = inplace ? ggml_view_1d(ctx.get(), base, 32, 0) : ggml_new_tensor_1d(ctx.get(), type, 32);
    auto * out = inplace ? ggml_set_1d_inplace(ctx.get(), base, patch, 16 * ggml_type_size(type))
                         : ggml_set_1d(ctx.get(), base, patch, 16 * ggml_type_size(type));
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_buffer(device, 2 * ggml_nbytes(base)));
    if (!buffer) return false;
    auto * ptr = static_cast<char *>(ggml_backend_buffer_get_base(buffer.get()));
    if (ggml_backend_tensor_alloc(buffer.get(), base, ptr) != GGML_STATUS_SUCCESS) return false;
    if (inplace) {
        if (ggml_backend_view_init(patch) != GGML_STATUS_SUCCESS ||
            ggml_backend_view_init(out) != GGML_STATUS_SUCCESS) return false;
    } else if (ggml_backend_tensor_alloc(buffer.get(), out, ptr + ggml_nbytes(base)) != GGML_STATUS_SUCCESS ||
               ggml_backend_tensor_alloc(buffer.get(), patch, out->data) != GGML_STATUS_SUCCESS) return false;
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, out);
    std::vector<float> expected(64), actual(64), values(32);
    for (size_t i = 0; i < expected.size(); ++i) expected[i] = float(i);
    for (size_t i = 0; i < values.size(); ++i) values[i] = float(i + 100);
    ggml_backend_tensor_set(base, expected.data(), 0, ggml_nbytes(base));
    ggml_backend_tensor_set(patch, values.data(), 0, ggml_nbytes(patch));
    if (inplace && !cpu_view_result(cpu, graph, expected)) return false;
    if (!ggml_backend_supports_op(device, out) || ggml_backend_graph_compute(device, graph) != GGML_STATUS_SUCCESS) return false;
    ggml_backend_tensor_get(out, actual.data(), 0, ggml_nbytes(out));
    if (!inplace) std::copy(values.begin(), values.end(), expected.begin() + 16);
    return actual == expected;
}

int main() {
    ggml_backend_load_all();
    ggml_backend_ptr device(ggml_backend_init_by_name("allspark:0", nullptr));
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    if (!device || !cpu) return 1;
    for (auto type : { GGML_TYPE_F32, GGML_TYPE_I32 }) {
        if (!check_patch_overlap(device.get(), cpu.get(), false, type) ||
            !check_patch_overlap(device.get(), cpu.get(), true, type)) return 1;
    }
    bool f32 = true, i32 = true;
    for (set_api api : { set_api::GENERAL, set_api::SET_1D, set_api::SET_2D }) {
        const char * name = api == set_api::GENERAL ? "ggml_set" : api == set_api::SET_1D ? "ggml_set_1d" : "ggml_set_2d";
        for (bool padded : { false, true }) {
            if (api == set_api::SET_1D && padded) continue;
            for (bool inplace : { false, true }) {
                const bool ok_f32 = check_set(device.get(), cpu.get(), GGML_TYPE_F32, api, inplace, padded);
                const bool ok_i32 = check_set(device.get(), cpu.get(), GGML_TYPE_I32, api, inplace, padded);
                std::printf("%s%s padded=%d F32: %s, I32: %s\n", name, inplace ? "_inplace" : "", padded,
                            ok_f32 ? "PASS" : "FAIL", ok_i32 ? "PASS" : "FAIL");
                f32 &= ok_f32;
                i32 &= ok_i32;
            }
        }
    }
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * left = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 8);
    auto * right = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 2);
    auto * invalid = ggml_set_1d(ctx.get(), left, right, 1);
    if (ggml_backend_supports_op(device.get(), invalid)) return 1;
    std::printf("SET F32: %s, I32: %s\n", f32 ? "PASS" : "FAIL", i32 ? "PASS" : "FAIL");
    return f32 && i32 ? 0 : 1;
}
