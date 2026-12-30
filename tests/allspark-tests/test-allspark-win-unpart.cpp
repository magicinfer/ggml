#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cinttypes>
#include <cstdio>
#include <vector>

struct win_unpart_case {
    int channels;
    int width;
    int height;
    int window;
    bool alias;
};

static bool check_rejections(ggml_backend_t device) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * input = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, 2, 2, 2, 4);
    auto * strided = ggml_transpose(ctx.get(), input);
    return !ggml_backend_supports_op(device, ggml_win_unpart(ctx.get(), input, 3, 3, 3)) &&
           !ggml_backend_supports_op(device, ggml_win_unpart(ctx.get(), input, 5, 3, 2)) &&
           !ggml_backend_supports_op(device, ggml_win_unpart(ctx.get(), input, 3, 3, 0)) &&
           !ggml_backend_supports_op(device, ggml_win_unpart(ctx.get(), strided, 3, 3, 2));
}

static bool check_case(ggml_backend_t device, ggml_backend_t cpu, const win_unpart_case & c) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    const int nx = (c.width + c.window - 1) / c.window;
    const int ny = (c.height + c.window - 1) / c.window;
    auto * input = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, c.channels, c.window, c.window, nx * ny);
    auto * output = ggml_win_unpart(ctx.get(), input, c.width, c.height, c.window);
    if (!ggml_backend_supports_op(device, output)) {
        return false;
    }
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, output);
    ggml_backend_buffer_ptr buffer;
    if (c.alias) {
        buffer.reset(ggml_backend_alloc_buffer(device, ggml_nbytes(input)));
        if (!buffer) {
            return false;
        }
        void * base = ggml_backend_buffer_get_base(buffer.get());
        if (ggml_backend_tensor_alloc(buffer.get(), input, base) != GGML_STATUS_SUCCESS ||
            ggml_backend_tensor_alloc(buffer.get(), output, base) != GGML_STATUS_SUCCESS) {
            return false;
        }
    } else {
        buffer.reset(ggml_backend_alloc_ctx_tensors(ctx.get(), device));
        if (!buffer) {
            return false;
        }
    }

    // Keep signed zeros, infinities, subnormals and distinct NaN payloads intact.
    const uint32_t special[] = {
        0x80000000u, 0x00000000u, 0x7f800000u, 0xff800000u,
        0x00000001u, 0x80000001u, 0x7fc01234u, 0xffc05678u,
    };
    std::vector<uint32_t> values(ggml_nelements(input));
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = i < sizeof(special) / sizeof(special[0]) ? special[i] : 0x3f800000u + uint32_t(i);
    }
    ggml_backend_tensor_set(input, values.data(), 0, ggml_nbytes(input));

    auto copy = ggml_backend_graph_copy(cpu, graph);
    if (!copy.buffer) {
        return false;
    }
    std::vector<uint32_t> expected(ggml_nelements(output)), actual(expected.size());
    const bool cpu_ok = ggml_backend_graph_compute(cpu, copy.graph) == GGML_STATUS_SUCCESS;
    if (cpu_ok) {
        auto * reference = ggml_graph_node(copy.graph, ggml_graph_n_nodes(copy.graph) - 1);
        ggml_backend_tensor_get(reference, expected.data(), 0, ggml_nbytes(reference));
    }
    ggml_backend_graph_copy_free(copy);
    if (!cpu_ok || ggml_backend_graph_compute(device, graph) != GGML_STATUS_SUCCESS) {
        return false;
    }
    ggml_backend_tensor_get(output, actual.data(), 0, ggml_nbytes(output));
    for (size_t i = 0; i < actual.size(); ++i) {
        if (actual[i] != expected[i]) {
            std::fprintf(stderr, "WIN_UNPART[%zu] CPU=0x%08" PRIx32 " AllSpark=0x%08" PRIx32 "\n",
                         i, expected[i], actual[i]);
            return false;
        }
    }
    return true;
}

int main() {
    ggml_backend_ptr device(ggml_backend_init_by_name("allspark:0", nullptr));
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    if (!device || !cpu) {
        return 1;
    }
    if (!check_rejections(device.get())) {
        std::fprintf(stderr, "WIN_UNPART accepted an invalid window grid or layout\n");
        return 1;
    }
    const win_unpart_case cases[] = {
        { 2, 3, 3, 2, false },
        { 3, 6, 4, 2, false },
        { 3, 5, 4, 2, false },
        { 1, 4, 3, 2, false },
        { 5, 2, 3, 4, false },
        { 2, 3, 2, 1, false },
        { 2, 3, 3, 2, true  },
    };
    for (const auto & c : cases) {
        if (!check_case(device.get(), cpu.get(), c)) {
            std::fprintf(stderr, "WIN_UNPART failed C=%d W=%d H=%d window=%d alias=%d\n",
                         c.channels, c.width, c.height, c.window, c.alias);
            return 1;
        }
    }
    return 0;
}
