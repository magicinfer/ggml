#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-allspark/common.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

constexpr size_t page = GGML_ALLSPARK_WORKSPACE_ALIGNMENT;
using workspace = ggml_allspark_vmm_workspace;

// Synthetic addresses are only used in the state machine tests.
struct fault_provider final : ggml_allspark_vmm_provider {
    uintptr_t address = page;
    size_t calls = 0;
    size_t fail_at = 0;
    result failure = VMM_UNCERTAIN;
    bool can_release = true;

    void * reserve(size_t, void *) override { return (void *) address; }
    result append() override { return ++calls == fail_at ? failure : VMM_APPENDED; }
    bool release() override { return can_release; }
};

/** @brief Checks mode selection and overflow before any Runtime calls. */
void test_config() {
    const auto configure = [](const char * mode, const char * mib) {
        setenv("GGML_ALLSPARK_VMM", mode, 1);
        setenv("GGML_ALLSPARK_VMM_RESERVE_MIB", mib, 1);
        workspace vmm;
        return vmm.init(1);
    };
    GGML_ASSERT(configure("off", "0") && configure("auto", "8"));
    GGML_ASSERT(!configure("on", "8") && !configure("invalid", "8"));
    for (const char * size : { "", "0", "-2", "3", "8MiB", "18446744073709551614" }) {
        GGML_ASSERT(!configure("auto", size));
    }
}

/** @brief Exercises page boundaries, partial growth and quarantine without device accesses. */
void test_failures() {
    for (uintptr_t address : { uintptr_t(0), page + 1, UINTPTR_MAX - page + 1 }) {
        workspace vmm;
        auto provider = std::make_unique<fault_provider>();
        provider->address = address;
        vmm.provider = std::move(provider);
        GGML_ASSERT(vmm.borrow(1, nullptr) == workspace::VMM_FALLBACK);
        GGML_ASSERT(!vmm.slot.data && !vmm.growths && vmm.release());
    }
    for (size_t fail_at : { 1, 3 }) {
        workspace vmm;
        auto provider = std::make_unique<fault_provider>();
        auto * faults = provider.get();
        faults->fail_at = fail_at;
        vmm.provider = std::move(provider);
        GGML_ASSERT(vmm.borrow(vmm.limit, nullptr) == workspace::VMM_FAILED);
        GGML_ASSERT(vmm.quarantined && vmm.slot.capacity == (fail_at - 1) * page);
        GGML_ASSERT(vmm.borrow(1, nullptr) == workspace::VMM_FAILED && faults->calls == fail_at);
        faults->can_release = false;
        GGML_ASSERT(!vmm.release() && vmm.slot.data);
        faults->can_release = true;
        GGML_ASSERT(vmm.release() && !vmm.slot.data && !vmm.provider);
    }
    workspace vmm;
    auto provider = std::make_unique<fault_provider>();
    auto * faults = provider.get();
    faults->fail_at = 2;
    faults->failure = fault_provider::VMM_UNAVAILABLE;
    vmm.provider = std::move(provider);
    GGML_ASSERT(vmm.borrow(0, nullptr) == workspace::VMM_FALLBACK);
    GGML_ASSERT(vmm.borrow(SIZE_MAX, nullptr) == workspace::VMM_FALLBACK);
    GGML_ASSERT(vmm.borrow(vmm.limit + 1, nullptr) == workspace::VMM_FALLBACK && !faults->calls);
    GGML_ASSERT(vmm.borrow(page + 1, nullptr) == workspace::VMM_FALLBACK && !vmm.quarantined);
    GGML_ASSERT(vmm.borrow(page, nullptr) == workspace::VMM_READY && vmm.slot.capacity == page);
    GGML_ASSERT(vmm.borrow(1, nullptr) == workspace::VMM_FALLBACK && !vmm.release());
    vmm.slot.used = false;
    vmm.required = true;
    faults->fail_at = 3;
    GGML_ASSERT(vmm.borrow(page + 1, nullptr) == workspace::VMM_FAILED);
    GGML_ASSERT(vmm.borrow(vmm.limit, nullptr) == workspace::VMM_READY && vmm.slot.capacity == vmm.limit);
    vmm.slot.used = false;
    GGML_ASSERT(vmm.release());
}

// The simulator lacks VA mappings. Use a real aligned device allocation for
// ACLIB execution and emulate only reservation and physical growth.
struct simulator_provider final : ggml_allspark_vmm_provider {
    void * raw = nullptr;
    bool fail_append = false;

    void * reserve(size_t bytes, void *) override {
        GGML_ASSERT(!raw && rtMalloc(&raw, bytes + page - 1) == rtSuccess);
        return (void *) (((uintptr_t) raw + page - 1) & ~(page - 1));
    }

    result append() override { return fail_append ? VMM_UNCERTAIN : VMM_APPENDED; }

    bool release() override {
        GGML_ASSERT(raw && rtFree(raw) == rtSuccess);
        raw = nullptr;
        return true;
    }
};

struct matrix_case {
    int64_t m;
    int64_t n;
    void * x = nullptr;
    void * w = nullptr;
    void * y = nullptr;

    matrix_case(int64_t m, int64_t n) : m(m), n(n) {
        GGML_ASSERT(rtMalloc(&x, m * 32 * sizeof(float)) == rtSuccess);
        GGML_ASSERT(rtMalloc(&w, 32 * n * sizeof(float)) == rtSuccess);
        GGML_ASSERT(rtMalloc(&y, m * (n + 8) * sizeof(float)) == rtSuccess);
        std::vector<float> ones(32 * n, 1.0f);
        GGML_ASSERT(rtMemcpy(w, ones.data(), ones.size() * sizeof(float), rtMemcpyHostToDevice) == rtSuccess);
    }

    ~matrix_case() {
        GGML_ASSERT(rtFree(y) == rtSuccess && rtFree(w) == rtSuccess && rtFree(x) == rtSuccess);
    }

    /** @brief Constructs the exact validated descriptors, including output padding. */
    std::unique_ptr<ggml_allspark_inflight_op> task(ggml_backend_allspark_context & ctx, bool transpose = false) const {
        using namespace allspark::aclib;
        const auto tensor = [](void * data, int64_t rows, int64_t cols, int64_t stride) {
            return std::make_shared<Tensor>(DataType::kFloat32, std::vector<int64_t>{rows, cols},
                    std::shared_ptr<void>(data, [](void *) {}), std::vector<int64_t>{stride, 1});
        };
        auto op = std::make_unique<ggml_allspark_inflight_op>();
        op->inputs = { tensor(x, m, 32, 32), tensor(w, 32, n, n) };
        op->outputs = { tensor(y, m, n, n + 8) };
        if (transpose) {
            op->inputs[1]->strides = { 1, 32 };
        }
        op->op = std::make_unique<MmOp>(op->inputs, op->outputs, MmAttrs{}, ctx.aclib);
        GGML_ASSERT(op->supports_vmm());
        return op;
    }

    void fill(float value) const {
        std::vector<float> input(m * 32, value);
        std::vector<float> output(m * (n + 8), -1.0f);
        GGML_ASSERT(rtMemcpy(x, input.data(), input.size() * sizeof(float), rtMemcpyHostToDevice) == rtSuccess);
        GGML_ASSERT(rtMemcpy(y, output.data(), output.size() * sizeof(float), rtMemcpyHostToDevice) == rtSuccess);
    }

    void check(float value) const {
        std::vector<float> output(m * (n + 8));
        GGML_ASSERT(rtMemcpy(output.data(), y, output.size() * sizeof(float), rtMemcpyDeviceToHost) == rtSuccess);
        for (int64_t i = 0; i < m; ++i) {
            for (int64_t j = 0; j < n + 8; ++j) {
                GGML_ASSERT(output[i * (n + 8) + j] == (j < n ? value * 32 : -1.0f));
            }
        }
    }
};

/** @brief Verifies fallback policy and deferred returns with a real backend stream. */
void test_policy(ggml_backend_allspark_context & ctx) {
    auto & pool = ctx.pool;
    auto & vmm = pool.vmm;
    const auto limit = pool.cache_limit;
    const auto legacy = [&](size_t size, bool eligible) {
        ggml_allspark_pool_alloc borrow(ctx);
        GGML_ASSERT(borrow.alloc_workspace(size, GGML_ALLSPARK_POOL_WORKSPACE, eligible));
        GGML_ASSERT(borrow.get() != &vmm.slot);
    };
    legacy(1, false);
    pool.cache_limit = 0;
    legacy(1, true);
    pool.cache_limit = limit;
    GGML_ASSERT(!vmm.growths && vmm.fallbacks == 2);
    {
        ggml_allspark_pool_alloc borrow(ctx);
        GGML_ASSERT(borrow.alloc_workspace(page, GGML_ALLSPARK_POOL_WORKSPACE, true));
        GGML_ASSERT(borrow.get() == &vmm.slot);
        borrow.defer_release();
    }
    GGML_ASSERT(vmm.slot.used);
    legacy(1, true);
    ggml_allspark_synchronize(ctx);
    GGML_ASSERT(!vmm.slot.used && vmm.idle);
    {
        workspace other;
        setenv("GGML_ALLSPARK_VMM", "off", 1);
        GGML_ASSERT(other.init(0));
        GGML_ASSERT(vmm.borrow(page + 1, ctx.stream) == workspace::VMM_FALLBACK && vmm.growths == 1);
    }
    const auto wait = ctx.synchronize_stream;
    ctx.synchronize_stream = [](rtStream_t) { return rtErrorInvalidValue; };
    GGML_ASSERT(!ggml_allspark_wait(ctx) && vmm.borrow(1, ctx.stream) == workspace::VMM_FAILED);
    ctx.synchronize_stream = wait;
    ggml_allspark_synchronize(ctx);
}

#ifdef GGML_ALLSPARK_USE_GRAPH
/** @brief Requires all nonzero users to accept the same workspace address. */
void test_mixed(ggml_backend_allspark_context & ctx, const matrix_case & mm) {
    auto & cache = *ctx.graph_cache;
    const auto query = cache.workspace_size;
    const auto bind = cache.set_workspace;
    cache.workspace_size = [](const ggml_allspark_inflight_op & task, int64_t & bytes) {
        bytes = task.host_data[0];
        return allspark::aclib::Status::kLibSuccess;
    };
    cache.set_workspace = [](const ggml_allspark_inflight_op &, void *) {
        return allspark::aclib::Status::kLibSuccess;
    };
    for (int size : { 0, 1, 2 }) {
        ggml_allspark_graph_resources resources(ctx.pool);
        resources.ops.push_back(mm.task(ctx));
        resources.ops.push_back(std::make_unique<ggml_allspark_inflight_op>());
        resources.ops[0]->host_data[0] = size;
        resources.ops[1]->host_data[0] = size == 2 ? 3 : 0;
        ggml_allspark_pool_alloc borrow(ctx);
        GGML_ASSERT(ggml_allspark_graph_bind_workspace(ctx, resources, borrow) == GGML_STATUS_SUCCESS);
        GGML_ASSERT(bool(resources.workspace) == (size != 0));
        GGML_ASSERT((resources.workspace == &ctx.pool.vmm.slot) == (size == 1));
        GGML_ASSERT(resources.workspace_peak == (size == 2 ? 3u : (size_t) size));
    }
    cache.workspace_size = query;
    cache.set_workspace = bind;
}

/** @brief Exercises the backend's binding, capture, event and launch paths. */
void test_graphs(ggml_backend_allspark_context & ctx, const matrix_case & a, const matrix_case & b,
        int alternating, simulator_provider * simulator) {
    auto & vmm = ctx.pool.vmm;
    const auto capture = [&](const matrix_case & mm, bool transpose = false) {
        ggml_allspark_graph entry;
        entry.resources = std::make_shared<ggml_allspark_graph_resources>(ctx.pool);
        auto & resources = *entry.resources;
        resources.ops.push_back(mm.task(ctx, transpose));
        ggml_allspark_pool_alloc borrow(ctx);
        GGML_ASSERT(ggml_allspark_graph_bind_workspace(ctx, resources, borrow) == GGML_STATUS_SUCCESS);
        GGML_ASSERT(resources.workspace == &vmm.slot && resources.workspace_peak > 0);
        GGML_ASSERT(ggml_allspark_graph_capture(ctx, resources));
        GGML_ASSERT(ggml_allspark_graph_launch(ctx, entry, borrow));
        return entry;
    };
    {
        matrix_case transposed(16, 24);
        transposed.fill(3);
        auto entry = capture(transposed, true);
        ggml_allspark_pool_alloc replay(ctx);
        for (int i = 0; i < 128; ++i) {
            GGML_ASSERT(ggml_allspark_graph_launch(ctx, entry, replay));
        }
        ggml_allspark_synchronize(ctx);
        transposed.check(3);
    }
    a.fill(2);
    auto first = capture(a);
    void * base = vmm.slot.data;
    GGML_ASSERT(vmm.graph_bytes() == page && !vmm.idle && !vmm.slot.used);
    {
        ggml_allspark_pool_alloc borrow(ctx);
        GGML_ASSERT(borrow.alloc_workspace(page + 1, GGML_ALLSPARK_POOL_GRAPH, true));
        GGML_ASSERT(borrow.get() != &vmm.slot && vmm.pending_peak == page + 1 && vmm.growths == 1);
    }
    ggml_allspark_synchronize(ctx);
    a.check(2);
    b.fill(3);
    auto second = capture(b);
    GGML_ASSERT(vmm.slot.data == base && vmm.graph_bytes() == 2 * page && !vmm.pending_peak);
    GGML_ASSERT(vmm.slot.graph_refs == 2 && vmm.growths == 2 && !vmm.release());
    ggml_allspark_synchronize(ctx);
    b.check(3);
    a.fill(4);
    b.fill(5);
    ggml_allspark_pool_alloc replay(ctx);
    std::fprintf(stderr, "AllSpark VMM: mapped %zu bytes, %d alternating and 128 consecutive launches\n",
                 vmm.slot.capacity, alternating);
    for (int i = 0; i < alternating; ++i) {
        GGML_ASSERT(ggml_allspark_graph_launch(ctx, i % 2 ? second : first, replay));
    }
    for (int i = 0; i < 128; ++i) {
        GGML_ASSERT(ggml_allspark_graph_launch(ctx, first, replay));
    }
    GGML_ASSERT(ctx.inflight_graphs.size() == 2 && vmm.growths == 2);
    auto & lru = ctx.graph_cache->lru;
    lru.push_back(std::move(first));
    lru.push_back(std::move(second));
    lru.pop_back(); // Eviction while the second launch is pending.
    lru.front().uid = 1;
    ctx.graph_cache->by_uid.emplace(1, lru.begin());
    ctx.pool.cache_limit = page;
    GGML_ASSERT(vmm.slot.graph_refs == 2);
    ggml_allspark_synchronize(ctx);
    GGML_ASSERT(vmm.slot.graph_refs == 1 && !vmm.release());
    a.check(4);
    b.check(5);
    if (simulator) {
        // An uncertain extension invalidates even a previously captured prefix.
        simulator->fail_append = true;
        GGML_ASSERT(vmm.borrow(3 * page, ctx.stream) == workspace::VMM_FAILED);
        GGML_ASSERT(vmm.quarantined && !vmm.release() && lru.size() == 1);
        ggml_allspark_synchronize(ctx);
        GGML_ASSERT(lru.empty() && ctx.graph_cache->by_uid.empty() && !vmm.provider && !vmm.slot.data);
    } else {
        ctx.graph_cache->erase(lru.begin());
    }
    GGML_ASSERT(!vmm.graph_bytes());
}
#endif

} // namespace

/** @brief Uses an emulated provider by default, or a mandatory device provider with --native. */
int main(int argc, char ** argv) {
    const bool native = argc == 2 && !std::strcmp(argv[1], "--native");
    const bool stress = argc == 2 && !std::strcmp(argv[1], "--stress");
    GGML_ASSERT(argc == 1 || native || stress);
    test_config();
    test_failures();
    setenv("GGML_ALLSPARK_VMM", native ? "on" : "off", 1);
    setenv("GGML_ALLSPARK_VMM_RESERVE_MIB", "8", 1);
#ifdef GGML_ALLSPARK_USE_GRAPH
    ggml_backend_ptr backend(ggml_backend_init_by_name("allspark:0", "graph=on"));
#else
    ggml_backend_ptr backend(ggml_backend_init_by_name("allspark:0", "graph=off"));
#endif
    GGML_ASSERT(backend);
    auto & ctx = *static_cast<ggml_backend_allspark_context *>(backend->context);
    auto & vmm = ctx.pool.vmm;
    auto simulator = native ? nullptr : std::make_unique<simulator_provider>();
    auto * emulated = simulator.get();
    if (emulated) {
        vmm.provider = std::move(simulator);
    }
    GGML_ASSERT(vmm.provider);
    test_policy(ctx);
    matrix_case a(128, 128);
    matrix_case b(1024, 768);
    float input = 1;
    GGML_ASSERT(ctx.copy_async(a.x, &input, sizeof(input), rtMemcpyHostToDevice, ctx.stream) == rtSuccess);
    GGML_ASSERT(!vmm.idle && vmm.borrow(page + 1, ctx.stream) == workspace::VMM_FALLBACK);
    ggml_allspark_synchronize(ctx);
    a.fill(1);
    ggml_tensor dst{};
    dst.op = GGML_OP_MUL_MAT;
    GGML_ASSERT(ggml_allspark_submit_aclib(ctx, &dst, a.task(ctx)));
    GGML_ASSERT(!vmm.idle && !vmm.slot.used && vmm.growths == 1 && vmm.fallbacks == 3);
    ggml_allspark_synchronize(ctx);
    a.check(1);
#ifdef GGML_ALLSPARK_USE_GRAPH
    test_mixed(ctx, a);
    test_graphs(ctx, a, b, native || stress ? 128 : 4, emulated);
#endif
    ctx.pool.cache_limit = 0;
    ggml_allspark_synchronize(ctx);
    GGML_ASSERT(!vmm.slot.data && !vmm.slot.capacity && !ctx.pool.stats.reserved_bytes);
    std::printf("AllSpark VMM (%s) passed, growths=%zu fallbacks=%zu\n",
                native ? "native" : "emulated mapping", vmm.growths, vmm.fallbacks);
    return 0;
}
