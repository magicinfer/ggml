#include "ggml-allspark.h"
#include "common.h"
#include "allspark_ops.h"
#include "op_tensor.h"

#ifdef GGML_ALLSPARK_USE_VMM
#include <internal/include/art/blockPool.h>

#include <list>
#endif

#include <algorithm>
#include <atomic>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <iterator>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

/**
 * @brief Checks a runtime status and reports an error on failure.
 *
 * Logs the failing runtime function, device and error code.
 *
 * @param status The runtime result code.
 * @param function The runtime function name.
 * @param device The associated device index, or -1 if not applicable.
 * @return True on success, false otherwise.
 */
bool ggml_allspark_check(rtError_t status, const char * function, int device) {
    if (status != rtSuccess) {
        GGML_LOG_ERROR("AllSpark: %s failed on device %d: error %d\n", function, device, (int) status);
        return false;
    }
    return true;
}

// VMM workspace

#ifdef GGML_ALLSPARK_USE_VMM
static_assert(BLOCK_SIZE == GGML_ALLSPARK_WORKSPACE_ALIGNMENT, "AllSpark VMM requires 2 MiB physical blocks");

namespace {

struct ggml_allspark_vmm_runtime final : ggml_allspark_vmm_provider {
    BlockPoolMngr * pool;
    rtVASegmentGroup_t group = nullptr;
    std::list<Block *> blocks;
    void * base = nullptr;

    explicit ggml_allspark_vmm_runtime(BlockPoolMngr * pool) : pool(pool) {}

    /** @brief Checks the exact segment extent before exposing its address. */
    void * reserve(size_t bytes, void * stream) override {
        rtVASegmentGroupInfo_t info{};
        if (rtAllocVASegmentGroup(&group, 1, bytes, stream) != rtSuccess || !group ||
            rtGetVASegmentGroupInfo(group, &info) != rtSuccess || info.num_segments != 1 ||
            info.segment_size != bytes || rtGetVASegmentGroupAddress(group, 0, &base) != rtSuccess) {
            return nullptr;
        }
        return base;
    }

    /** @brief Keeps even a partially mapped block until the group has been destroyed. */
    result append() override {
        auto fresh = pool->AllocBlocks(1, PhysicalMemory, Strict, 0);
        fresh.remove(nullptr);
        if (fresh.empty()) {
            return VMM_UNAVAILABLE;
        }
        Block * block = fresh.front();
        const bool valid = fresh.size() == 1;
        blocks.splice(blocks.end(), fresh);
        void * current = nullptr;
        if (!valid || rtRemapVASegmentGroup(group, &block, RT_VA_REMAP_APPEND) != rtSuccess ||
            rtGetVASegmentGroupAddress(group, 0, &current) != rtSuccess || current != base) {
            return VMM_UNCERTAIN;
        }
        return VMM_APPENDED;
    }

    /** @brief Releases the group as a unit, retaining ownership on failure. */
    bool release() override {
        if (group && rtFreeVASegmentGroup(&group) != rtSuccess) {
            return false;
        }
        group = nullptr;
        if (!blocks.empty() && !pool->FreeBlocks(blocks)) {
            return false;
        }
        blocks.clear();
        base = nullptr;
        return true;
    }
};

} // namespace
#endif // GGML_ALLSPARK_USE_VMM

/**
 * @brief Restricts physical allocation to the validated cluster group.
 * @return The Runtime adapter, or null if group zero cannot be confirmed.
 */
static std::unique_ptr<ggml_allspark_vmm_provider> ggml_allspark_vmm_create() {
#ifdef GGML_ALLSPARK_USE_VMM
    rtContext_t context = nullptr;
    int cluster = -1;
    if (rtCtxGetCurrent(&context) != rtSuccess || !context ||
        rtCtxGetClusterGroupId(context, &cluster) != rtSuccess || cluster != 0) {
        return nullptr;
    }
    auto * pool = GetBlockPoolMngr();
    return pool ? std::make_unique<ggml_allspark_vmm_runtime>(pool) : nullptr;
#else
    return nullptr;
#endif
}

// Serialize backend registration with growth. Replaying an existing mapping
// requires neither this lock nor any call into the physical allocator.
static std::mutex vmm_mutex;
static size_t backend_count = 0;

ggml_allspark_vmm_workspace::~ggml_allspark_vmm_workspace() {
    if (registered) {
        std::lock_guard<std::mutex> lock(vmm_mutex);
        --backend_count;
    }
}

/**
 * @brief Registers all backends, including those using only the ordinary pool.
 * @param device Selected Runtime device.
 * @return False for invalid settings or missing mandatory support.
 */
bool ggml_allspark_vmm_workspace::init(int device) {
    {
        std::lock_guard<std::mutex> lock(vmm_mutex);
        GGML_ASSERT(!registered);
        ++backend_count;
        registered = true;
    }
    const char * mode = std::getenv("GGML_ALLSPARK_VMM");
    if (!mode || !std::strcmp(mode, "off")) {
        return true;
    }
    required = !std::strcmp(mode, "on");
    if (!required && std::strcmp(mode, "auto")) {
        GGML_LOG_ERROR("AllSpark: GGML_ALLSPARK_VMM must be off, auto or on\n");
        return false;
    }
    if (const char * value = std::getenv("GGML_ALLSPARK_VMM_RESERVE_MIB")) {
        constexpr size_t mib = 1024 * 1024;
        size_t count = 0;
        const char * end = value + std::strlen(value);
        const auto parsed = std::from_chars(value, end, count);
        if (parsed.ec != std::errc() || parsed.ptr != end || !count || count > SIZE_MAX / mib ||
            count * mib % GGML_ALLSPARK_WORKSPACE_ALIGNMENT) {
            GGML_LOG_ERROR("AllSpark: invalid GGML_ALLSPARK_VMM_RESERVE_MIB\n");
            return false;
        }
        limit = count * mib;
    }
    if (device == 0) {
        provider = ggml_allspark_vmm_create();
    }
    if (!provider && required) {
        GGML_LOG_ERROR("AllSpark: VMM requires a compatible Runtime block provider and cluster group zero\n");
        return false;
    }
    return true;
}

/**
 * @brief Borrows the mapped prefix or appends whole physical blocks at idle.
 * @param bytes Nonzero workspace requirement before alignment.
 * @param stream Owning stream used for the initial reservation.
 * @return Whether to bind the slot, use ordinary storage or stop submission.
 */
ggml_allspark_vmm_workspace::result ggml_allspark_vmm_workspace::borrow(size_t bytes, rtStream_t stream) {
    constexpr size_t page = GGML_ALLSPARK_WORKSPACE_ALIGNMENT;
    if (!provider || !bytes || bytes > limit || bytes > SIZE_MAX - (page - 1) || slot.used) {
        return VMM_FALLBACK;
    }
    if (quarantined || wait_failed) {
        return VMM_FAILED;
    }
    if (bytes > slot.capacity) {
        std::lock_guard<std::mutex> lock(vmm_mutex);
        if (!idle || backend_count > 1) {
            pending_peak = std::max(pending_peak, bytes);
            return VMM_FALLBACK;
        }
        const size_t target = (bytes + page - 1) & ~(page - 1);
        if (!slot.data) {
            quarantined = true;
            void * base = provider->reserve(limit, stream);
            if (!base || (uintptr_t) base % page || limit > UINTPTR_MAX - (uintptr_t) base) {
                GGML_LOG_ERROR("AllSpark: invalid VMM reservation (%zu bytes)\n", limit);
                if (!release()) {
                    GGML_ABORT("AllSpark: cannot release invalid VMM reservation");
                }
                return required ? VMM_FAILED : VMM_FALLBACK;
            }
            quarantined = false;
            slot.data = base;
            slot.alignment = page;
        }
        while (slot.capacity < target) {
            // No host allocations after a successful remap. Retain the prefix
            // on physical exhaustion, but never assume a failed remap is atomic.
            quarantined = true;
            const auto status = provider->append();
            quarantined = status == ggml_allspark_vmm_provider::VMM_UNCERTAIN;
            if (status != ggml_allspark_vmm_provider::VMM_APPENDED) {
                GGML_LOG_ERROR("AllSpark: VMM %s failed at offset %zu\n",
                               quarantined ? "APPEND" : "block allocation", slot.capacity);
                return required || quarantined ? VMM_FAILED : VMM_FALLBACK;
            }
            slot.capacity += page;
            peak_mapped = std::max(peak_mapped, slot.capacity);
            ++growths;
        }
        if (slot.capacity >= pending_peak) {
            pending_peak = 0;
        }
    }
    slot.used = true;
    return VMM_READY;
}

/**
 * @brief Drops the mapping after all captured and queued consumers are gone.
 * @return False if a consumer remains or Runtime could not release the group.
 */
bool ggml_allspark_vmm_workspace::release() {
    if (!provider || (!slot.data && !quarantined)) {
        return true;
    }
    if (!idle || !slot.reclaimable() || !provider->release()) {
        return false;
    }
    slot = {};
    pending_peak = 0;
    if (quarantined && !required) {
        provider.reset();
    }
    quarantined = false;
    return true;
}

/**
 * @brief Shares one slot between ordinary execution and graph preparation.
 * @param size Required bytes, excluding alignment padding.
 * @param use Kind of workspace for the ordinary pool.
 * @param eligible Whether all consumers support VMM.
 * @return True if either pool supplied a binding.
 */
bool ggml_allspark_pool_alloc::alloc_workspace(size_t size, ggml_allspark_pool_use use, bool eligible) {
    GGML_ASSERT(!block && use != GGML_ALLSPARK_POOL_TEMPORARY);
    auto & vmm = ctx.pool.vmm;
    if (vmm.provider && size) {
        if (eligible && ctx.pool.cache_limit) {
            switch (vmm.borrow(size, ctx.stream)) {
                case ggml_allspark_vmm_workspace::VMM_READY:
                    block = &vmm.slot;
                    return true;
                case ggml_allspark_vmm_workspace::VMM_FAILED:
                    return false;
                case ggml_allspark_vmm_workspace::VMM_FALLBACK:
                    break;
            }
        }
        ++vmm.fallbacks;
    }
    return alloc(size, GGML_ALLSPARK_WORKSPACE_ALIGNMENT, use);
}

// pool

/**
 * @brief Borrows a suitably aligned block from the temporary pool.
 *
 * Searches for the smallest unused block satisfying capacity and alignment. If
 * none is suitable, allocates enough bytes to align the returned device
 * pointer. On an out-of-memory error, waits for the stream, releases cached
 * blocks while preserving outstanding borrows and retries once.
 *
 * @param size Minimum usable bytes; must be nonzero.
 * @param alignment The required power-of-two address alignment.
 * @param ctx The owning backend context, used to wait before an allocation
 * retry.
 * @param use Keep multi-task intermediates separate from operator workspaces.
 * @return A borrowed block, or nullptr on failure.
 */
ggml_allspark_allocation * ggml_allspark_pool::alloc(size_t size, size_t alignment,
        ggml_backend_allspark_context & ctx, ggml_allspark_pool_use use) {
    GGML_ASSERT(&ctx.pool == this && ctx.device == device && ctx.stream == stream);
    GGML_ASSERT(alignment && (alignment & (alignment - 1)) == 0);
    if (!size || size > SIZE_MAX - (alignment - 1)) {
        return nullptr;
    }
    ggml_allspark_allocation * best = nullptr;
    for (auto & block : blocks) {
        if (block->used || block->capacity < size || block->alignment < alignment) {
            continue;
        }
        if (block->graph_refs && block->graph_temporary != (use == GGML_ALLSPARK_POOL_TEMPORARY)) {
            continue;
        }
        // Prefer reusing a graph binding over pinning another pool block.
        if (use == GGML_ALLSPARK_POOL_GRAPH && best && bool(best->graph_refs) != bool(block->graph_refs)) {
            if (block->graph_refs) {
                best = block.get();
            }
            continue;
        }
        if (!best || block->capacity < best->capacity ||
            (block->capacity == best->capacity && block->alignment < best->alignment)) {
            best = block.get();
        }
    }
    if (best) {
        best->used = true;
        best->last_used = graph_id;
        stats.reuse_hits++;
        return best;
    }

    const size_t raw_bytes = size + alignment - 1;
    if (raw_bytes > SIZE_MAX - stats.reserved_bytes || !ggml_allspark_check(rtSetDevice(device), "rtSetDevice", device)) {
        return nullptr;
    }
    auto block = std::make_unique<ggml_allspark_allocation>();
    void * raw = nullptr;
    rtError_t status = malloc_device(&raw, raw_bytes);
    bool retried = false;
    if (status == rtErrorMemoryAllocation && std::any_of(blocks.begin(), blocks.end(),
            [](const auto & item) { return item->reclaimable(); })) {
        // Previously returned blocks may still be in use on the stream. Keep current borrows intact.
        GGML_LOG_DEBUG("AllSpark: pool[%d]: allocation of %zu bytes failed, trimming cached blocks and retrying\n", device, raw_bytes);
        if (!ggml_allspark_wait(ctx)) {
            return nullptr;
        }
        trim(0);
        stats.oom_retries++;
        retried = true;
        raw = nullptr;
        status = malloc_device(&raw, raw_bytes);
    }
    if (!ggml_allspark_check(status, "rtMalloc", device)) {
        return nullptr;
    }

    // Own the device allocation until the pool has successfully registered it.
    auto deleter = [this](void * ptr) { free_raw(ptr); };
    std::unique_ptr<void, decltype(deleter)> owner(raw, deleter);
    const uintptr_t addr = (uintptr_t) raw;
    if (!addr || raw_bytes > UINTPTR_MAX - addr) {
        GGML_LOG_ERROR("AllSpark: invalid pool allocation address on device %d\n", device);
        return nullptr;
    }
    const uintptr_t aligned = (addr + alignment - 1) & ~(uintptr_t) (alignment - 1);
    block->raw = raw;
    block->data = (void *) aligned;
    block->raw_bytes = raw_bytes;
    block->capacity = raw_bytes - (aligned - addr);
    block->alignment = alignment;
    block->last_used = graph_id;
    block->used = true;
    auto * result = block.get();
    blocks.push_back(std::move(block));
    owner.release();
    stats.new_allocations++;
    stats.reserved_bytes += raw_bytes;
    stats.peak_reserved_bytes = std::max(stats.peak_reserved_bytes, stats.reserved_bytes);
    stats.oom_retry_successes += retried;
    return result;
}

/**
 * @brief Returns a borrowed block for subsequent use on the same stream.
 *
 * Marks the block available without waiting or freeing its device allocation.
 * Stream ordering prevents later users from accessing the block before earlier
 * work is complete.
 *
 * @param block The borrowed block, or nullptr if no block was borrowed.
 * @param kernel_stream The stream on which the block was used.
 */
void ggml_allspark_pool::release_on_stream(ggml_allspark_allocation * block, rtStream_t kernel_stream) {
    GGML_ASSERT(kernel_stream == stream);
    if (block) {
        GGML_ASSERT(block->used);
        block->used = false;
    }
}

/**
 * @brief Returns all pool blocks after stream completion.
 *
 * Clears outstanding borrow flags after the stream has completed, including
 * deferred returns from failed submissions.
 *
 * @pre The stream is synchronized and no local borrowers remain.
 */
void ggml_allspark_pool::release_completed() {
    vmm.slot.used = false;
    for (auto & block : blocks) {
        block->used = false;
    }
}

/**
 * @brief Frees the original runtime allocation on its owning device.
 *
 * The adjusted aligned address must not be passed to the runtime. Failure to
 * free is fatal.
 *
 * @param raw The original address returned by the runtime.
 */
void ggml_allspark_pool::free_raw(void * raw) {
    if (!ggml_allspark_check(rtSetDevice(device), "rtSetDevice", device) ||
        !ggml_allspark_check(free_device(raw), "rtFree", device)) {
        GGML_ABORT("AllSpark: cannot free pool memory on device %d", device);
    }
}

/**
 * @brief Frees and removes the last cached block.
 *
 * Updates the reserved byte count before removing the allocation record.
 *
 * @pre The last block exists, is not borrowed and has no queued uses.
 */
void ggml_allspark_pool::free_last() {
    const auto & block = blocks.back();
    GGML_ASSERT(block->reclaimable());
    free_raw(block->raw);
    GGML_ASSERT(stats.reserved_bytes >= block->raw_bytes);
    stats.reserved_bytes -= block->raw_bytes;
    blocks.pop_back();
}

/**
 * @brief Releases cached blocks to meet a reserved memory budget.
 *
 * Keeps borrows and graph bindings first, followed by recently used and smaller
 * blocks. Releases cached blocks from the end until the budget is met or only
 * protected blocks remain.
 *
 * @param limit The target reserved memory size in bytes.
 *
 * @pre The stream has completed.
 */
void ggml_allspark_pool::trim(size_t limit) {
    if (stats.reserved_bytes <= limit) {
        return;
    }
    std::sort(blocks.begin(), blocks.end(), [](const auto & a, const auto & b) {
        if (a->reclaimable() != b->reclaimable()) {
            return !a->reclaimable();
        }
        if (a->last_used != b->last_used) {
            return a->last_used > b->last_used;
        }
        return a->raw_bytes < b->raw_bytes;
    });
    while (stats.reserved_bytes > limit && !blocks.empty() && blocks.back()->reclaimable()) {
        const size_t bytes = blocks.back()->raw_bytes;
        free_last();
        stats.trimmed_bytes += bytes;
    }
}

/**
 * @brief Frees all device allocations owned by the pool.
 *
 * Releases each allocation and removes its record.
 *
 * @pre The stream has completed and all blocks have been returned.
 */
void ggml_allspark_pool::clear() {
    if (!vmm.release()) {
        GGML_ABORT("AllSpark: cannot destroy VMM workspace on device %d", device);
    }
    while (!blocks.empty()) {
        free_last();
    }
}

// backend

/**
 * @brief Retrieves the name of the backend's registered device.
 *
 * @param backend The AllSpark backend instance.
 * @return The device name owned by the registry.
 */
static const char * ggml_backend_allspark_get_name(ggml_backend_t backend) {
    return ggml_backend_dev_name(backend->device);
}

/**
 * @brief Waits for the backend stream to complete.
 *
 * Selects the owning device before synchronization and destroys in-flight ACLIB
 * objects only after completion is confirmed. Outstanding pool borrows are
 * unchanged, which permits allocation retries to preserve current borrows.
 *
 * @param ctx The backend context.
 * @return True if completion was confirmed, false otherwise.
 */
bool ggml_allspark_wait(ggml_backend_allspark_context & ctx) {
    if (!ggml_allspark_check(rtSetDevice(ctx.device), "rtSetDevice", ctx.device) ||
        !ggml_allspark_check(ctx.synchronize_stream(ctx.stream), "rtStreamSynchronize", ctx.device)) {
        ctx.pool.vmm.wait_failed = true;
        ctx.pool.vmm.idle = false;
        return false;
    }
    ctx.pool.vmm.wait_failed = false;
    ctx.pool.vmm.idle = true;
    ctx.inflight.clear();
#ifdef GGML_ALLSPARK_USE_GRAPH
    if (ctx.graph_cache) {
        ctx.graph_cache->complete(ctx);
    }
#endif
    return true;
}

/**
 * @brief Synchronizes the backend and reclaims resources used on its stream.
 *
 * Waits for queued work, clears in-flight operators, returns all pool blocks
 * and trims the cache to its configured limit. Aborts if completion cannot be
 * confirmed.
 *
 * @param ctx The backend context.
 *
 * @pre No local borrowers remain.
 */
void ggml_allspark_synchronize(ggml_backend_allspark_context & ctx) {
    if (!ggml_allspark_wait(ctx)) {
        GGML_ABORT("AllSpark: cannot confirm completion on device %d, stream %p", ctx.device, ctx.stream);
    }
    ctx.pool.release_completed();
    auto & vmm = ctx.pool.vmm;
    const size_t limit = ctx.pool.cache_limit;
    ctx.pool.trim(limit - std::min(limit, vmm.slot.capacity));
#ifdef GGML_ALLSPARK_USE_GRAPH
    if (vmm.quarantined && ctx.graph_cache) {
        auto & cache = *ctx.graph_cache;
        for (auto it = cache.lru.begin(); it != cache.lru.end();) {
            it = it->resources->workspace == &vmm.slot ? cache.erase(it) : std::next(it);
        }
    }
#endif
    // Trim ordinary blocks first. Releasing a group can synchronize the device.
    if ((vmm.quarantined || vmm.slot.capacity > limit - std::min(limit, ctx.pool.stats.reserved_bytes)) &&
        vmm.slot.reclaimable() && !vmm.release()) {
        GGML_ABORT("AllSpark: cannot release VMM workspace on device %d", ctx.device);
    }
}

/**
 * @brief Synchronizes work submitted to the AllSpark backend.
 *
 * @param backend The backend instance whose stream and temporary pool are
 * synchronized.
 */
static void ggml_backend_allspark_synchronize(ggml_backend_t backend) {
    ggml_allspark_synchronize(*(ggml_backend_allspark_context *) backend->context);
}

/**
 * @brief Releases an AllSpark backend instance.
 *
 * Waits for queued work, reports pool statistics, frees device allocations and
 * destroys the owned stream before deleting the context and backend.
 *
 * @param backend The backend instance to destroy.
 */
static void ggml_backend_allspark_free(ggml_backend_t backend) {
    auto * ctx = (ggml_backend_allspark_context *) backend->context;
    ggml_backend_allspark_synchronize(backend);
    const auto & stats = ctx->pool.stats;
    const auto & vmm = ctx->pool.vmm;
    if (vmm.provider) {
        GGML_LOG_DEBUG("AllSpark: VMM[%d] va_bytes=%zu mapped_bytes=%zu peak_mapped=%zu graph_bytes=%zu growths=%zu fallbacks=%zu\n",
                       ctx->device, vmm.slot.data ? vmm.limit : 0, vmm.slot.capacity, vmm.peak_mapped,
                       vmm.graph_bytes(), vmm.growths, vmm.fallbacks);
    }
    GGML_LOG_DEBUG("AllSpark: pool[%d] stream %p: hits=%zu allocations=%zu reserved=%zu peak=%zu trimmed=%zu oom_retries=%zu oom_retry_successes=%zu\n",
                   ctx->device, ctx->stream, stats.reuse_hits, stats.new_allocations, stats.reserved_bytes,
                   stats.peak_reserved_bytes, stats.trimmed_bytes, stats.oom_retries, stats.oom_retry_successes);
#ifdef GGML_ALLSPARK_USE_GRAPH
    if (ctx->graph_cache) {
        const auto & cache = *ctx->graph_cache;
        GGML_LOG_DEBUG("AllSpark: graph[%d] hits=%zu captures=%zu launches=%zu bypasses=%zu evictions=%zu "
                       "graph_bytes=%zu peak_graph_bytes=%zu uid_hits=%zu preflights=%zu\n",
                       ctx->device, cache.hits, cache.captures, cache.launches, cache.bypasses, cache.evictions,
                       stats.graph_bytes, stats.peak_graph_bytes, cache.uid_hits, cache.preflights);
        ctx->graph_cache->by_uid.clear();
        ctx->graph_cache->lru.clear();
        ctx->graph_cache.reset();
    }
#endif
    ctx->pool.clear();
    if (ctx->iq4_nl_table && !ggml_allspark_check(rtFree(ctx->iq4_nl_table), "rtFree IQ4_NL table", ctx->device)) {
        GGML_ABORT("AllSpark: cannot free IQ4_NL table on device %d", ctx->device);
    }
    if (!ggml_allspark_check(rtStreamDestroy(ctx->stream), "rtStreamDestroy", ctx->device)) {
        GGML_ABORT("AllSpark: cannot destroy stream %p on device %d", ctx->stream, ctx->device);
    }
    delete ctx;
    delete backend;
}

/**
 * @brief Dispatches a ggml computation node to its AllSpark operator.
 *
 * The operator wrapper validates its operands and prepares the ACLIB layouts
 * before dispatching work to the backend stream.
 *
 * @param ctx The backend context owning the execution stream.
 * @param dst The destination tensor of the operation.
 * @param rope_inputs Host snapshot used to prepare a captured RoPE node.
 * @return True on successful submission, false otherwise.
 */
static bool ggml_allspark_compute_forward(ggml_backend_allspark_context & ctx, ggml_tensor * dst,
        const ggml_allspark_rope_inputs * rope_inputs = nullptr) {
    switch (dst->op) {
        case GGML_OP_WIN_UNPART:
            return ggml_allspark_win_unpart(ctx, dst);
        case GGML_OP_RWKV_WKV7:
            return ggml_allspark_rwkv_wkv7(ctx, dst);
        case GGML_OP_GATED_LINEAR_ATTN:
            return ggml_allspark_gated_linear_attn(ctx, dst);
        case GGML_OP_TIMESTEP_EMBEDDING:
            return ggml_allspark_timestep_embedding(ctx, dst);
        case GGML_OP_COUNT_EQUAL:
            return ggml_allspark_count_equal(ctx, dst);
        case GGML_OP_ADD_ID:
            return ggml_allspark_add_id(ctx, dst);
        case GGML_OP_IM2COL:
            return ggml_allspark_im2col(ctx, dst);
        case GGML_OP_IM2COL_3D:
            return ggml_allspark_im2col_3d(ctx, dst);
        case GGML_OP_DSV4_HC_PRE:
            return ggml_allspark_dsv4_hc_pre(ctx, dst);
        case GGML_OP_DSV4_HC_COMB:
            return ggml_allspark_dsv4_hc_comb(ctx, dst);
        case GGML_OP_RWKV_WKV6:
            return ggml_allspark_rwkv_wkv6(ctx, dst);
        case GGML_OP_TOP_K_MASK:
            return ggml_allspark_top_k_mask(ctx, dst);
        case GGML_OP_SSM_SCAN:
            return ggml_allspark_ssm_scan(ctx, dst);
        case GGML_OP_GET_REL_POS:
            return ggml_allspark_get_rel_pos(ctx, dst);
        case GGML_OP_DSV4_HC_POST:
            return ggml_allspark_dsv4_hc_post(ctx, dst);
        case GGML_OP_ACC:
            return ggml_allspark_acc(ctx, dst);
        case GGML_OP_OUT_PROD:
            return ggml_allspark_out_prod(ctx, dst);
        case GGML_OP_COS:
            return ggml_allspark_cos(ctx, dst);
        case GGML_OP_ROLL:
            return ggml_allspark_roll(ctx, dst);
        case GGML_OP_ROPE:
            return ggml_allspark_rope(ctx, dst, rope_inputs);
        case GGML_OP_WIN_PART:
            return ggml_allspark_win_part(ctx, dst);
        case GGML_OP_CUMSUM:
            return ggml_allspark_cumsum(ctx, dst);
        case GGML_OP_SOFT_MAX:
            return ggml_allspark_soft_max(ctx, dst);
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(dst)) {
                case GGML_GLU_OP_REGLU:
                    return ggml_allspark_reglu(ctx, dst);
                case GGML_GLU_OP_GEGLU:
                    return ggml_allspark_geglu(ctx, dst);
                case GGML_GLU_OP_GEGLU_ERF:
                    return ggml_allspark_geglu_erf(ctx, dst);
                case GGML_GLU_OP_GEGLU_QUICK:
                    return ggml_allspark_geglu_quick(ctx, dst);
                case GGML_GLU_OP_SWIGLU:
                    return ggml_allspark_swiglu(ctx, dst);
                case GGML_GLU_OP_SWIGLU_OAI:
                    return ggml_allspark_swiglu_oai(ctx, dst);
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    return ggml_allspark_swiglu_clamp(ctx, dst);
                default:
                    return false;
            }
        case GGML_OP_MEAN:
            return ggml_allspark_mean(ctx, dst);
        case GGML_OP_GET_ROWS:
            return ggml_allspark_get_rows(ctx, dst);
        case GGML_OP_SET_ROWS:
            return ggml_allspark_set_rows(ctx, dst);
        case GGML_OP_ARANGE:
            return ggml_allspark_arange(ctx, dst);
        case GGML_OP_FILL:
            return ggml_allspark_fill(ctx, dst);
        case GGML_OP_LIGHTNING_INDEXER:
            return ggml_allspark_lightning_indexer(ctx, dst);
        case GGML_OP_SSM_CONV:
            return ggml_allspark_ssm_conv(ctx, dst);
        case GGML_OP_SET:
            return ggml_allspark_set(ctx, dst);
        case GGML_OP_CONCAT:
            return ggml_allspark_concat(ctx, dst);
        case GGML_OP_CONT:
            return ggml_allspark_cont(ctx, dst);
        case GGML_OP_DIAG:
            return ggml_allspark_diag(ctx, dst);
        case GGML_OP_SOLVE_TRI:
            return ggml_allspark_solve_tri(ctx, dst);
        case GGML_OP_MUL_MAT:
            return ggml_allspark_mul_mat(ctx, dst);
        case GGML_OP_CPY:
            return ggml_allspark_cpy(ctx, dst);
        case GGML_OP_ADD:
            return ggml_allspark_binary_op<ggml_allspark_add>(ctx, dst);
        case GGML_OP_ADD_REL_POS:
            return ggml_allspark_add_rel_pos(ctx, dst);
        case GGML_OP_MUL:
            return ggml_allspark_binary_op<ggml_allspark_mul>(ctx, dst);
        case GGML_OP_SUB:
            return ggml_allspark_binary_op<ggml_allspark_sub>(ctx, dst);
        case GGML_OP_DIV:
            return ggml_allspark_binary_op<ggml_allspark_div>(ctx, dst);
        case GGML_OP_SCALE:
            return ggml_allspark_scale(ctx, dst);
        case GGML_OP_LOG:
            return ggml_allspark_log(ctx, dst);
        case GGML_OP_REPEAT:
            return ggml_allspark_repeat(ctx, dst);
        case GGML_OP_REPEAT_BACK:
            return ggml_allspark_repeat_back(ctx, dst);
        case GGML_OP_SUM:
            return ggml_allspark_sum(ctx, dst);
        case GGML_OP_PAD:
            return ggml_allspark_pad(ctx, dst);
        case GGML_OP_PAD_REFLECT_1D:
            return ggml_allspark_pad_reflect_1d(ctx, dst);
        case GGML_OP_ARGMAX:
            return ggml_allspark_argmax(ctx, dst);
        case GGML_OP_TOP_K:
            return ggml_allspark_top_k(ctx, dst);
        case GGML_OP_ARGSORT:
            return ggml_allspark_argsort(ctx, dst);
        case GGML_OP_POOL_1D:
            return ggml_allspark_pool_1d(ctx, dst);
        case GGML_OP_COL2IM_1D:
            return ggml_allspark_col2im_1d(ctx, dst);
        case GGML_OP_POOL_2D:
            return ggml_allspark_pool_2d(ctx, dst);
        case GGML_OP_UPSCALE:
            return ggml_allspark_upscale(ctx, dst);
        case GGML_OP_SUM_ROWS:
            return ggml_allspark_sum_rows(ctx, dst);
        case GGML_OP_DUP:
            return ggml_allspark_dup(ctx, dst);
        case GGML_OP_SQRT:
            return ggml_allspark_sqrt(ctx, dst);
        case GGML_OP_SQR:
            return ggml_allspark_sqr(ctx, dst);
        case GGML_OP_SIN:
            return ggml_allspark_sin(ctx, dst);
        case GGML_OP_LEAKY_RELU:
            return ggml_allspark_leaky_relu(ctx, dst);
        case GGML_OP_NORM:
            return ggml_allspark_norm(ctx, dst);
        case GGML_OP_RMS_NORM:
            return ggml_allspark_rms_norm(ctx, dst);
        case GGML_OP_L2_NORM:
            return ggml_allspark_l2_norm(ctx, dst);
        case GGML_OP_TRI:
            return ggml_allspark_tri(ctx, dst);
        case GGML_OP_GROUP_NORM:
            return ggml_allspark_group_norm(ctx, dst);
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(dst)) {
                case GGML_UNARY_OP_XIELU:
                    return ggml_allspark_xielu(ctx, dst);
                case GGML_UNARY_OP_GELU_QUICK:
                    return ggml_allspark_gelu_quick(ctx, dst);
                case GGML_UNARY_OP_STEP:
                    return ggml_allspark_step(ctx, dst);
                case GGML_UNARY_OP_ABS:
                    return ggml_allspark_abs(ctx, dst);
                case GGML_UNARY_OP_NEG:
                    return ggml_allspark_neg(ctx, dst);
                case GGML_UNARY_OP_SGN:
                    return ggml_allspark_sgn(ctx, dst);
                case GGML_UNARY_OP_SIGMOID:
                    return ggml_allspark_sigmoid(ctx, dst);
                case GGML_UNARY_OP_SILU:
                    return ggml_allspark_silu(ctx, dst);
                case GGML_UNARY_OP_SOFTPLUS:
                    return ggml_allspark_softplus(ctx, dst);
                case GGML_UNARY_OP_GELU:
                    return ggml_allspark_gelu(ctx, dst);
                case GGML_UNARY_OP_TANH:
                    return ggml_allspark_tanh(ctx, dst);
                case GGML_UNARY_OP_ELU:
                    return ggml_allspark_elu(ctx, dst);
                case GGML_UNARY_OP_HARDSWISH:
                    return ggml_allspark_hardswish(ctx, dst);
                case GGML_UNARY_OP_GELU_ERF:
                    return ggml_allspark_gelu_erf(ctx, dst);
                case GGML_UNARY_OP_FLOOR:
                    return ggml_allspark_floor(ctx, dst);
                case GGML_UNARY_OP_ROUND:
                    return ggml_allspark_round(ctx, dst);
                case GGML_UNARY_OP_EXP:
                    return ggml_allspark_exp(ctx, dst);
                case GGML_UNARY_OP_RELU:
                    return ggml_allspark_relu(ctx, dst);
                case GGML_UNARY_OP_HARDSIGMOID:
                    return ggml_allspark_hardsigmoid(ctx, dst);
                case GGML_UNARY_OP_CEIL:
                    return ggml_allspark_ceil(ctx, dst);
                case GGML_UNARY_OP_TRUNC:
                    return ggml_allspark_trunc(ctx, dst);
                case GGML_UNARY_OP_EXPM1:
                    return ggml_allspark_expm1(ctx, dst);
                default:
                    GGML_LOG_ERROR("AllSpark: unsupported unary operation %s\n", ggml_op_desc(dst));
                    return false;
            }
        case GGML_OP_CLAMP:
            return ggml_allspark_clamp(ctx, dst);
        default:
            GGML_LOG_ERROR("AllSpark: unsupported operation %s\n", ggml_op_name(dst->op));
            return false;
    }
}

/**
 * @brief Holds the owned runtime allocation and size of an AllSpark buffer.
 */
struct ggml_backend_allspark_buffer_context {
    int device;
    void * data = nullptr;
    size_t size = 0;
#ifdef GGML_ALLSPARK_USE_GRAPH
    std::shared_ptr<void> token = std::make_shared<char>();
#endif
};

#ifdef GGML_ALLSPARK_USE_GRAPH
/**
 * @brief Identifies the root buffer independently of its device address.
 *
 * @param tensor Tensor already checked by ggml_allspark_tensor_storage.
 * @return A non-owning reference to this allocation's unique token.
 */
static std::weak_ptr<void> ggml_allspark_buffer_token(const ggml_tensor * tensor) {
    return static_cast<ggml_backend_allspark_buffer_context *>(tensor->buffer->context)->token;
}

/**
 * @brief Pins a distinct address once even when multiple batches reuse it.
 *
 * @param block Borrowed temporary or workspace used by the graph.
 */
void ggml_allspark_graph_resources::pin(ggml_allspark_allocation * block) {
    if (std::find(blocks.begin(), blocks.end(), block) != blocks.end()) {
        return;
    }
    blocks.push_back(block);
    if (block->graph_refs++ == 0) {
        block->graph_temporary = block != workspace;
        auto & stats = pool.stats;
        stats.graph_bytes += block->raw_bytes;
        stats.peak_graph_bytes = std::max(stats.peak_graph_bytes, stats.graph_bytes);
    }
}

/**
 * @brief Pins one pool block for all serial tasks until the graph is released.
 *
 * @param peak Largest nonzero workspace request, in bytes.
 * @param borrow Temporary exclusive use during binding and submission.
 * @param eligible Whether the prepared tasks support virtual addresses.
 * @return True if the workspace was acquired.
 */
bool ggml_allspark_graph_resources::allocate_workspace(size_t peak, ggml_allspark_pool_alloc & borrow,
        bool eligible) {
    GGML_ASSERT(!borrow.get() && !workspace);
    if (!borrow.alloc_workspace(peak, GGML_ALLSPARK_POOL_GRAPH, eligible)) {
        return false;
    }
    workspace_peak = peak;
    workspace = borrow.get();
    pin(workspace);
    return true;
}

/**
 * @brief Releases Runtime handles before the operators and their workspace.
 *
 * @pre No launch is pending on the backend stream.
 */
ggml_allspark_graph_resources::~ggml_allspark_graph_resources() {
    const int device = pool.device;
    GGML_ASSERT(!pending);
    if ((replay_event && !ggml_allspark_check(rtEventDestroy(replay_event), "rtEventDestroy", device)) ||
        (exec && !ggml_allspark_check(rtGraphExecDestroy(exec), "rtGraphExecDestroy", device)) ||
        (graph && !ggml_allspark_check(rtGraphDestroy(graph), "rtGraphDestroy", device))) {
        GGML_ABORT("AllSpark: cannot destroy graph on device %d", device);
    }
    ops.clear();
    for (auto * block : blocks) {
        GGML_ASSERT(block->graph_refs > 0 && pool.stats.graph_bytes >= block->raw_bytes);
        if (--block->graph_refs == 0) {
            pool.stats.graph_bytes -= block->raw_bytes;
            block->graph_temporary = false;
        }
    }
}

/**
 * @brief Checks buffer identity even when the allocator recycles a device address.
 *
 * @param entry Captured operations and their non-owning buffer tokens.
 * @return True if any captured allocation has been released.
 */
static bool ggml_allspark_graph_expired(const ggml_allspark_graph & entry) {
    return std::any_of(entry.dependencies.begin(), entry.dependencies.end(),
        [](const auto & dependency) { return dependency.expired(); });
}

/**
 * @brief Resolves a nonzero split UID without inspecting every executable node.
 *
 * @param graph Current scheduler split or direct submission.
 * @return The live candidate, or the end iterator for full validation.
 */
ggml_allspark_graph_cache::iterator ggml_allspark_graph_cache::find_uid(const ggml_cgraph * graph) {
    if (!graph->uid || graph->n_nodes <= 0 || lru.empty()) {
        return lru.end();
    }
    auto it = lru.begin();
    if (it->uid != graph->uid) {
        const auto found = by_uid.find(graph->uid);
        if (found == by_uid.end()) {
            return lru.end();
        }
        it = found->second;
    }
    if (it->first_node != graph->nodes[0] || it->n_nodes != graph->n_nodes || ggml_allspark_graph_expired(*it)) {
        return lru.end();
    }
    return it;
}

/**
 * @brief Publishes one UID per executable after successful submission.
 *
 * @param graph Validated graph whose original node positions match inputs.
 */
void ggml_allspark_graph_cache::bind_uid(const ggml_cgraph * graph) {
    if (!graph->uid) {
        return;
    }
    auto & entry = lru.front();
    if (entry.uid) {
        by_uid.erase(entry.uid);
        entry.uid = 0;
    }
    // A new RoPE snapshot can select a different executable for the same UID.
    try {
        auto [pos, inserted] = by_uid.try_emplace(graph->uid, lru.begin());
        if (!inserted) {
            pos->second->uid = 0;
            pos->second = lru.begin();
        }
    } catch (const std::bad_alloc &) {
        // The launch is already queued. Exact lookup remains available.
        return;
    }
    entry.uid = graph->uid;
    entry.first_node = graph->nodes[0];
    entry.n_nodes = graph->n_nodes;
    entry.inputs.swap(inputs);
}

/**
 * @brief Removes entries referencing released buffers from lookup.
 *
 * @param cache Cache belonging to the current stream.
 */
static void ggml_allspark_graph_prune(ggml_allspark_graph_cache & cache) {
    for (auto it = cache.lru.begin(); it != cache.lru.end();) {
        it = ggml_allspark_graph_expired(*it) ? cache.erase(it) : std::next(it);
    }
}

/**
 * @brief Releases evicted resources and resets the per-executable marker.
 *
 * @param ctx Backend with a successfully synchronized stream.
 */
void ggml_allspark_graph_cache::complete(ggml_backend_allspark_context & ctx) {
    launch_failed = false;
    inputs_valid = false;
    for (auto & resources : ctx.inflight_graphs) {
        resources->pending = false;
    }
    ctx.inflight_graphs.clear();
    ggml_allspark_graph_prune(*this);
}

/**
 * @brief Checks whether a validated node can be recorded on the backend stream.
 *
 * Only compare the output with this node's live inputs. Other nodes may
 * reuse either address once the previous value is no longer needed.
 *
 * @param dst Computation node with validated device storage.
 * @param route Writeback path selected for ADD or MUL.
 * @return True if the selected implementation supports capture.
 */
static bool ggml_allspark_graph_compatible(const ggml_tensor * dst, ggml_allspark_binary_route route) {
    int sources = 2;
    switch (dst->op) {
        case GGML_OP_ADD_ID:
        case GGML_OP_ADD_REL_POS:
        case GGML_OP_DSV4_HC_COMB:
        case GGML_OP_ROPE:
        case GGML_OP_SET_ROWS:          sources = 3; break;
        case GGML_OP_DSV4_HC_POST:
        case GGML_OP_LIGHTNING_INDEXER: sources = 4; break;
        case GGML_OP_GATED_LINEAR_ATTN:
        case GGML_OP_TOP_K_MASK:        sources = 5; break;
        case GGML_OP_RWKV_WKV6:         sources = 6; break;
        case GGML_OP_SSM_SCAN:
        case GGML_OP_RWKV_WKV7:         sources = 7; break;
        default: break;
    }
    if (std::any_of(dst->src + sources, dst->src + GGML_MAX_SRC, [](const auto * src) { return src != nullptr; })) {
        return false;
    }
    switch (dst->op) {
        case GGML_OP_ADD:
        case GGML_OP_MUL:
            return route != GGML_ALLSPARK_BINARY_STAGED && route != GGML_ALLSPARK_BINARY_SNAPSHOT &&
                   ggml_allspark_dense_f32_binary(dst);
        case GGML_OP_GLU:
            if (!ggml_allspark_supports_glu(dst, true)) {
                return false;
            }
            break;
        case GGML_OP_SUB:
        case GGML_OP_DIV:
            if (route != GGML_ALLSPARK_BINARY_DIRECT) {
                return false;
            }
            break;
        case GGML_OP_TOP_K:
            // The ACLIB task flattens the input rows and needs a values buffer.
            if (!dst->ne[0] || !ggml_is_contiguous(dst->src[0])) {
                return false;
            }
            break;
        case GGML_OP_RMS_NORM:
        case GGML_OP_ROPE:
        case GGML_OP_SQRT:
        case GGML_OP_SUM_ROWS:
        case GGML_OP_GROUP_NORM:
        case GGML_OP_REPEAT_BACK:
        case GGML_OP_DUP:
        case GGML_OP_SCALE:
        case GGML_OP_SET:
        case GGML_OP_ACC:
        case GGML_OP_POOL_1D:
        case GGML_OP_POOL_2D:
        case GGML_OP_TIMESTEP_EMBEDDING:
        case GGML_OP_WIN_PART:
        case GGML_OP_WIN_UNPART:
        case GGML_OP_COUNT_EQUAL:
        case GGML_OP_GET_REL_POS:
        case GGML_OP_COL2IM_1D:
        case GGML_OP_IM2COL:
        case GGML_OP_IM2COL_3D:
        case GGML_OP_DSV4_HC_PRE:
        case GGML_OP_ADD_ID:
        case GGML_OP_ADD_REL_POS:
        case GGML_OP_DSV4_HC_COMB:
        case GGML_OP_DSV4_HC_POST:
        case GGML_OP_LIGHTNING_INDEXER:
        case GGML_OP_GATED_LINEAR_ATTN:
        case GGML_OP_TOP_K_MASK:
        case GGML_OP_RWKV_WKV6:
        case GGML_OP_SSM_SCAN:
        case GGML_OP_RWKV_WKV7:
        case GGML_OP_ARGMAX:
        case GGML_OP_ARANGE:
        case GGML_OP_DIAG:
        case GGML_OP_TRI:
        case GGML_OP_NORM:
        case GGML_OP_UNARY:
        case GGML_OP_SQR:
        case GGML_OP_SIN:
        case GGML_OP_COS:
        case GGML_OP_LOG:
        case GGML_OP_CLAMP:
        case GGML_OP_LEAKY_RELU:
        case GGML_OP_MEAN:
        case GGML_OP_SUM:
        case GGML_OP_ARGSORT:
        case GGML_OP_L2_NORM:
        case GGML_OP_SOFT_MAX:
        case GGML_OP_CONT:
        case GGML_OP_FILL:
        case GGML_OP_PAD:
        case GGML_OP_PAD_REFLECT_1D:
        case GGML_OP_REPEAT:
        case GGML_OP_SOLVE_TRI:
        case GGML_OP_SSM_CONV:
        case GGML_OP_CUMSUM:
        case GGML_OP_CONCAT:
        case GGML_OP_GET_ROWS:
            break;
        case GGML_OP_MUL_MAT:
            // IQ4_NL initializes a device lookup table outside capture.
            if (dst->src[0]->type == GGML_TYPE_IQ4_NL) {
                return false;
            }
            [[fallthrough]];
        case GGML_OP_OUT_PROD:
            // Empty contractions produce zeros without reading either operand.
            if (dst->src[0]->ne[dst->op == GGML_OP_MUL_MAT ? 0 : 1] == 0) {
                return !dst->view_src && ggml_is_contiguous(dst);
            }
            break;
        case GGML_OP_CPY:
            // Preflight validated src1 as the target. The copy plan snapshots overlapping reads.
            return true;
        case GGML_OP_SET_ROWS:
            // Quantized single-row writes use a host-resolved destination.
            if (ggml_is_quantized(dst->type)) {
                return false;
            }
            if (dst->data != dst->src[2]->data || !ggml_are_same_layout(dst, dst->src[2])) {
                return false;
            }
            break;
        case GGML_OP_UPSCALE:
            // Antialiasing requires incompatible GSM sizes during instantiation.
            if (ggml_get_op_params_i32(dst, 0) & GGML_SCALE_FLAG_ANTIALIAS) {
                return false;
            }
            break;
        case GGML_OP_ROLL: {
            // Keep identity and contiguous single-axis rolls on the direct path.
            int axes = 0;
            for (int i = 0; i < GGML_MAX_DIMS; ++i) {
                axes += ggml_get_op_params_i32(dst, i) % dst->ne[i] != 0;
            }
            if (!axes || (axes == 1 && ggml_is_contiguous(dst->src[0]))) {
                return false;
            }
            break;
        }
        default:
            return false;
    }
    if (dst->op != GGML_OP_SET_ROWS && (dst->view_src || !ggml_is_contiguous(dst))) {
        return false;
    }
    const size_t bytes = ggml_nbytes(dst);
    for (int i = 0; i < sources; ++i) {
        const auto * src = dst->src[i];
        if (dst->op == GGML_OP_SET_ROWS && i == 2) {
            continue; // The target alias was checked above.
        }
        if (src && (ggml_is_empty(src) || ggml_allspark_ranges_overlap(dst->data, bytes, src->data, ggml_nbytes(src)))) {
            return false;
        }
    }
    return true;
}

/**
 * @brief Records the first unsupported implementation or appends its key.
 *
 * @param dst Node with validated storage.
 * @param index Original graph index for preparation.
 * @param route Selected writeback path for binary operators.
 */
void ggml_allspark_graph_cache::inspect(const ggml_tensor * dst, int index, ggml_allspark_binary_route route) {
    if (incompatible_node >= 0) {
        return;
    }
    if (dst->op == GGML_OP_CPY && dst->src[0]->data == dst->data && ggml_are_same_layout(dst->src[0], dst)) {
        return;
    }
    if (!ggml_allspark_graph_compatible(dst, route)) {
        incompatible_node = index;
        return;
    }

    auto & request = scratch.emplace_back();
    request.index = index;
    if (dst->op == GGML_OP_ROPE || dst->op == GGML_OP_GET_ROWS || dst->op == GGML_OP_SET_ROWS) {
        inputs.push_back({ index, scratch.size() - 1, nullptr });
    }
    auto & node = request.key;
    node.op = dst->op;
    node.route = route;
    std::copy_n(dst->op_params, node.params.size(), node.params.begin());
    for (size_t j = 0; j < node.bindings.size(); ++j) {
        const auto * t = j == 0 ? dst : dst->src[j - 1];
        if (!t) {
            continue;
        }
        auto & binding = node.bindings[j];
        binding.type = t->type;
        binding.data = t->data;
        std::copy_n(t->ne, GGML_MAX_DIMS, binding.ne.begin());
        std::copy_n(t->nb, GGML_MAX_DIMS, binding.nb.begin());
    }
}

/**
 * @brief Prepares operators before entering capture on the backend stream.
 *
 * @param ctx Owning backend and stream.
 * @param graph Current validated nodes used to construct ACLIB descriptors.
 * @param entry Unpublished graph with stable task descriptors.
 * @param borrow Shared workspace returned after successful submission.
 * @return Preparation status before capture begins.
 */
static ggml_status ggml_allspark_graph_prepare(ggml_backend_allspark_context & ctx,
        ggml_cgraph * graph, ggml_allspark_graph & entry, ggml_allspark_pool_alloc & borrow) {
    auto & cache = *ctx.graph_cache;
    const auto & nodes = cache.scratch;
    std::unordered_set<ggml_backend_buffer_t> buffers;
    entry.nodes.reserve(nodes.size());
    auto & resources = *entry.resources;
    resources.ops.reserve(nodes.size());
    for (const auto & node : nodes) {
        auto * dst = graph->nodes[node.index];
        for (int i = -1; i < GGML_MAX_SRC; ++i) {
            const auto * t = i < 0 ? dst : dst->src[i];
            if (t && buffers.insert(t->buffer).second) {
                entry.dependencies.push_back(ggml_allspark_buffer_token(t));
            }
        }
        entry.nodes.push_back(node.key);
        // Row-wise operators may append several tasks for a single node.
        const size_t start = resources.ops.size();
        cache.preparing = &resources;
        struct reset_preparation {
            ggml_allspark_graph_cache & cache;
            ~reset_preparation() { cache.preparing = nullptr; }
        } reset{cache};
        if (!ggml_allspark_compute_forward(ctx, dst, node.key.rope_inputs.get()) || resources.ops.size() == start) {
            return GGML_STATUS_FAILED;
        }
    }

    return ggml_allspark_graph_bind_workspace(ctx, resources, borrow);
}

/**
 * @brief Binds one address to every nonzero consumer before capture starts.
 * @param ctx Backend owning the stream.
 * @param resources Prepared ACLIB tasks and their retained bindings.
 * @param borrow Temporary borrow through the first launch.
 * @return Status of workspace selection and binding.
 */
ggml_status ggml_allspark_graph_bind_workspace(ggml_backend_allspark_context & ctx,
        ggml_allspark_graph_resources & resources, ggml_allspark_pool_alloc & borrow) {
    auto & cache = *ctx.graph_cache;
    std::vector<size_t> sizes;
    sizes.reserve(resources.ops.size());
    size_t peak = 0;
    bool eligible = ctx.pool.vmm.provider != nullptr;
    for (const auto & task : resources.ops) {
        int64_t bytes = 0;
        const auto status = cache.workspace_size(*task, bytes);
        if (status != allspark::aclib::Status::kLibSuccess || bytes < 0 || (uint64_t) bytes > SIZE_MAX) {
            GGML_LOG_ERROR("AllSpark: invalid graph workspace at task %zu, status %d\n", sizes.size(), (int) status);
            return GGML_STATUS_FAILED;
        }
        eligible = eligible && (!bytes || task->supports_vmm());
        sizes.push_back((size_t) bytes);
        peak = std::max(peak, sizes.back());
    }

    if (!peak) {
        return GGML_STATUS_SUCCESS;
    }
    // Every task finishes using scratch before the next task on this stream.
    if (!resources.allocate_workspace(peak, borrow, eligible)) {
        return GGML_STATUS_ALLOC_FAILED;
    }
    for (size_t i = 0; i < sizes.size(); ++i) {
        if (!sizes[i]) {
            continue;
        }
        const auto status = cache.set_workspace(*resources.ops[i], borrow.data());
        if (status != allspark::aclib::Status::kLibSuccess) {
            GGML_LOG_ERROR("AllSpark: graph SetWorkspace failed at task %zu, status %d\n",
                           i, (int) status);
            return GGML_STATUS_FAILED;
        }
    }
    return GGML_STATUS_SUCCESS;
}

/**
 * @brief Records prepared operators and instantiates one executable.
 *
 * @param ctx Backend owning the active stream.
 * @param entry Candidate with stable descriptors and workspace.
 * @return True only after a successful end and instantiation.
 */
bool ggml_allspark_graph_capture(ggml_backend_allspark_context & ctx, ggml_allspark_graph_resources & entry) {
    if (!ggml_allspark_check(rtStreamBeginCapture(ctx.stream), "rtStreamBeginCapture", ctx.device)) {
        GGML_ABORT("AllSpark: unknown capture state on device %d", ctx.device);
    }
    bool recorded = true;
    try {
        auto copy = entry.copies.begin();
        for (size_t i = 0; i <= entry.ops.size(); ++i) {
            while (copy != entry.copies.end() && copy->before == i) {
                if (!ggml_allspark_check(ctx.copy_async(copy->dst, copy->src, copy->bytes,
                        rtMemcpyDeviceToDevice, ctx.stream), "graph device copy", ctx.device)) {
                    recorded = false;
                    break;
                }
                ++copy;
            }
            if (!recorded || i == entry.ops.size()) {
                break;
            }
            const auto & task = *entry.ops[i];
            if (!task.upload_constants(ctx)) {
                recorded = false;
                break;
            }
            const auto status = ctx.graph_cache->record(task);
            if (status != allspark::aclib::Status::kLibSuccess) {
                GGML_LOG_ERROR("AllSpark: capture failed at task %zu, status %d\n",
                               i, (int) status);
                recorded = false;
                break;
            }
        }
    } catch (...) {
        GGML_LOG_ERROR("AllSpark: exception recording graph on device %d\n", ctx.device);
        recorded = false;
    }
    if (!ggml_allspark_check(rtStreamEndCapture(ctx.stream, &entry.graph), "rtStreamEndCapture", ctx.device)) {
        GGML_ABORT("AllSpark: cannot confirm end of capture on device %d", ctx.device);
    }
    return recorded && entry.graph &&
        ggml_allspark_check(ctx.graph_cache->instantiate(&entry.exec, entry.graph), "rtGraphInstantiate", ctx.device) &&
        entry.exec;
}

/**
 * @brief Enqueues one executable and retains it until stream completion.
 *
 * On GX815P a same-stream event separates pending launches of the same
 * executable without a host wait. A failed submission may have queued work.
 *
 * @param ctx Owner of the stream and its in-flight references.
 * @param entry Detached candidate or cache hit, published only on success.
 * @param borrow First-launch workspace, empty for a cache hit.
 * @return True on successful asynchronous submission.
 */
bool ggml_allspark_graph_launch(ggml_backend_allspark_context & ctx, ggml_allspark_graph & entry,
        ggml_allspark_pool_alloc & borrow) {
    auto & cache = *ctx.graph_cache;
    auto & resources = *entry.resources;
    const bool replay = resources.pending;
    if (!replay) {
        ctx.inflight_graphs.push_back(entry.resources);
        resources.pending = true;
    }
    ctx.pool.vmm.idle = false;
    cache.launch_failed = true;
    if (replay) {
        if (!resources.replay_event &&
            !ggml_allspark_check(cache.create_event(&resources.replay_event), "rtEventCreate", ctx.device)) {
            return false;
        }
        if (!ggml_allspark_check(cache.record_event(resources.replay_event, ctx.stream), "rtEventRecord", ctx.device)) {
            return false;
        }
    }
    borrow.defer_release();
    if (!ggml_allspark_check(cache.launch(resources.exec, ctx.stream), "rtGraphLaunch", ctx.device)) {
        return false;
    }
    borrow.allow_release();
    cache.launch_failed = false;
    ++cache.launches;
    return true;
}

/**
 * @brief Shares workspace checks, launch and retirement across both lookup paths.
 *
 * @param ctx Backend owning the cache and stream.
 * @param graph Current split with validated inputs.
 * @param it Cached executable or the end iterator to request capture.
 * @param uid_hit True if the split already has a valid UID association.
 * @return Submission status or no value for eager execution.
 */
static std::optional<ggml_status> ggml_allspark_graph_submit(ggml_backend_allspark_context & ctx, ggml_cgraph * graph,
        ggml_allspark_graph_cache::iterator it, bool uid_hit) {
    auto & cache = *ctx.graph_cache;
    ggml_allspark_pool_alloc borrow(ctx);
    if (it != cache.lru.end()) {
        const auto * workspace = it->resources->workspace;
        if (workspace && (workspace->capacity < it->resources->workspace_peak ||
            (workspace == &ctx.pool.vmm.slot && (ctx.pool.vmm.quarantined || ctx.pool.vmm.wait_failed)))) {
            return std::nullopt;
        }
        const auto & blocks = it->resources->blocks;
        GGML_ASSERT(&it->resources->pool == &ctx.pool);
        if (std::any_of(blocks.begin(), blocks.end(), [](const auto * block) { return block->used; })) {
            return std::nullopt;
        }
        if (!ggml_allspark_graph_launch(ctx, *it, borrow)) {
            cache.erase(it);
            return GGML_STATUS_FAILED;
        }
        cache.lru.splice(cache.lru.begin(), cache.lru, it);
        ++cache.hits;
        cache.uid_hits += uid_hit;
    } else {
        // Count each live executable once, including evicted launches.
        const size_t remaining = 2 * cache.capacity - ctx.inflight_graphs.size();
        if (!remaining) {
            return std::nullopt;
        }
        if (cache.lru.size() >= remaining) {
            const auto idle = [](const auto & item) { return !item.resources->pending; };
            if ((size_t) std::count_if(cache.lru.begin(), cache.lru.end(), idle) >= remaining) {
                cache.erase(std::next(std::find_if(cache.lru.rbegin(), cache.lru.rend(), idle)).base());
                ++cache.evictions;
            }
        }
        std::list<ggml_allspark_graph> candidate;
        auto & entry = candidate.emplace_back();
        entry.resources = std::make_shared<ggml_allspark_graph_resources>(ctx.pool);
        auto status = ggml_allspark_graph_prepare(ctx, graph, entry, borrow);
        if (status != GGML_STATUS_SUCCESS) {
            return status;
        }
        if (!ggml_allspark_graph_capture(ctx, *entry.resources)) {
            return GGML_STATUS_FAILED;
        }
        ++cache.captures;
        if (!ggml_allspark_graph_launch(ctx, entry, borrow)) {
            return GGML_STATUS_FAILED;
        }
        cache.lru.splice(cache.lru.begin(), candidate);
        if (cache.lru.size() > cache.capacity) {
            cache.erase(std::prev(cache.lru.end()));
            ++cache.evictions;
        }
    }
    if (!uid_hit) {
        cache.bind_uid(graph);
    }
    cache.inputs_valid = true;
    return GGML_STATUS_SUCCESS;
}
#endif

/**
 * @brief Validates each executable node before the first device write.
 *
 * An eager-only node stops key collection, but the rest of the submission
 * still needs valid bindings. Metadata nodes have no device work.
 *
 * @param backend Backend selected by the scheduler or direct caller.
 * @param graph Graph or scheduler view with allocated tensors.
 * @return True if every operation has a valid execution path.
 */
static bool ggml_allspark_preflight(ggml_backend_t backend, ggml_cgraph * graph) {
    auto & ctx = *(ggml_backend_allspark_context *) backend->context;
#ifdef GGML_ALLSPARK_USE_GRAPH
    auto * cache = ctx.graph_cache.get();
    if (cache) {
        ++cache->preflights;
        cache->scratch.clear();
        cache->inputs.clear();
        cache->incompatible_node = -1;
    }
#endif
    const auto valid = [&](const ggml_tensor * tensor) {
        size_t bytes;
        return ggml_allspark_nbytes(tensor, bytes) && ggml_allspark_tensor_storage(tensor, ctx.device, bytes) &&
            (ggml_blck_size(tensor->type) != 1 || (uintptr_t) tensor->data % ggml_type_size(tensor->type) == 0);
    };
    for (int i = 0; i < graph->n_nodes; ++i) {
        const auto * node = graph->nodes[i];
        if (!ggml_allspark_should_compute(node)) {
            continue;
        }
        ggml_allspark_binary_route route = GGML_ALLSPARK_BINARY_DIRECT;
        const bool binary = node->op == GGML_OP_ADD || node->op == GGML_OP_MUL ||
                            node->op == GGML_OP_SUB || node->op == GGML_OP_DIV;
        if (binary) {
            if (!ggml_allspark_validate_binary_binding(node, ctx.device, route)) {
                return false;
            }
        } else {
            if (!valid(node)) {
                return false;
            }
            for (const auto * src : node->src) {
                // An empty reduction writes zeros without reading its source.
                if (node->op == GGML_OP_REPEAT_BACK && src && src == node->src[0] && ggml_is_empty(src)) {
                    continue;
                }
                if (src && !valid(src)) {
                    return false;
                }
            }
        }
        if ((!binary || !ggml_allspark_dense_f32_binary(node)) && !ggml_backend_dev_supports_op(backend->device, node)) {
            GGML_LOG_ERROR("AllSpark: unsupported operation %s at node %d on device %d\n",
                           ggml_op_name(node->op), i, ctx.device);
            return false;
        }
#ifdef GGML_ALLSPARK_USE_GRAPH
        if (cache) {
            cache->inspect(node, i, route);
        }
#endif
    }
    return true;
}

#ifdef GGML_ALLSPARK_USE_GRAPH
/**
 * @brief Reads only the inputs that affect capture or ordered row writes.
 *
 * @param ctx Owner of the stream and temporary input snapshots.
 * @param graph Split with validated static bindings.
 * @param uid_hit Whether the layout already passed the overlap check.
 * @return Success, failure, or no value when eager execution is required.
 */
static std::optional<ggml_status> ggml_allspark_graph_check_inputs(ggml_backend_allspark_context & ctx,
        const ggml_cgraph * graph, bool uid_hit) {
    auto & cache = *ctx.graph_cache;
    for (auto & input : cache.inputs) {
        const auto * node = graph->nodes[input.index];
        const bool rope = node->op == GGML_OP_ROPE;
        if (!uid_hit) {
            // Only a fresh layout needs the graph-wide alias check.
            for (int i = 1; i <= (rope && node->src[2] ? 2 : 1); ++i) {
                const auto * src = node->src[i];
                for (const auto & writer : cache.scratch) {
                    const auto * out = graph->nodes[writer.index];
                    if (ggml_allspark_ranges_overlap(src->data, ggml_nbytes(src), out->data, ggml_nbytes(out))) {
                        return std::nullopt;
                    }
                }
            }
        }
        if (rope) {
            ggml_allspark_rope_plan plan;
            if (!ggml_allspark_prepare_rope(node, plan)) {
                return std::nullopt;
            }
            input.rope_inputs = ggml_allspark_read_rope_inputs(ctx, node, plan);
            if (!input.rope_inputs) {
                return GGML_STATUS_FAILED;
            }
            continue;
        }
        bool ordered;
        if (!ggml_allspark_validate_rows(ctx, node, &ordered)) {
            return GGML_STATUS_FAILED;
        }
        if (ordered) {
            return std::nullopt;
        }
    }
    return GGML_STATUS_SUCCESS;
}

/**
 * @brief Replays a validated split or falls back to exact matching and capture.
 *
 * @param backend Backend with a private cache on its selected device and stream.
 * @param graph Submitted graph, borrowed only until this function returns.
 * @return No value permits eager dispatch. A failed launch is never retried.
 */
static std::optional<ggml_status> ggml_allspark_try_graph(ggml_backend_t backend, ggml_cgraph * graph) {
    auto & ctx = *(ggml_backend_allspark_context *) backend->context;
    auto & cache = *ctx.graph_cache;
    GGML_ASSERT(ctx.stream == ctx.aclib.stream && ctx.stream == ctx.pool.stream && ctx.device == ctx.pool.device);
    if (cache.launch_failed) {
        return GGML_STATUS_FAILED;
    }
    const bool uninterrupted = cache.inputs_valid && !cache.lru.empty() && cache.lru.front().resources->pending;
    cache.inputs_valid = false;
    auto it = cache.find_uid(graph);
    const bool uid_hit = it != cache.lru.end();
    if (!uid_hit) {
        if (!ggml_allspark_preflight(backend, graph)) {
            return GGML_STATUS_FAILED;
        }
        if (cache.incompatible_node >= 0) {
            return std::nullopt;
        }
        if (cache.scratch.empty()) {
            return GGML_STATUS_SUCCESS;
        }
        const bool repeat = uninterrupted && !ggml_allspark_graph_expired(cache.lru.front()) &&
            cache.lru.front().matches(cache.scratch);
        ggml_allspark_graph_prune(cache);
        if (repeat) {
            return ggml_allspark_graph_submit(ctx, graph, cache.lru.begin(), false);
        }
    } else {
        if (it->inputs.empty() || (uninterrupted && it == cache.lru.begin())) {
            return ggml_allspark_graph_submit(ctx, graph, it, true);
        }
        // Input reads can wait on the stream and prune the LRU.
        cache.inputs = it->inputs;
    }
    if (auto status = ggml_allspark_graph_check_inputs(ctx, graph, uid_hit); status != GGML_STATUS_SUCCESS) {
        return status;
    }
    if (uid_hit) {
        it = cache.find_uid(graph);
        const auto matches = [&](const auto & input) {
            const auto & saved = it->nodes[input.slot].rope_inputs;
            return !input.rope_inputs || (saved && saved->matches(*input.rope_inputs));
        };
        if (it != cache.lru.end() && std::all_of(cache.inputs.begin(), cache.inputs.end(), matches)) {
            return ggml_allspark_graph_submit(ctx, graph, it, true);
        }
        // Reuse the fresh RoPE snapshots for exact lookup without another device read.
        auto inputs = std::move(cache.inputs);
        if (!ggml_allspark_preflight(backend, graph)) {
            return GGML_STATUS_FAILED;
        }
        if (cache.incompatible_node >= 0) {
            return std::nullopt;
        }
        cache.inputs = std::move(inputs);
    }
    for (auto & input : cache.inputs) {
        cache.scratch[input.slot].key.rope_inputs = std::move(input.rope_inputs);
    }
    it = std::find_if(cache.lru.begin(), cache.lru.end(), [&](const auto & entry) {
        return entry.matches(cache.scratch);
    });
    return ggml_allspark_graph_submit(ctx, graph, it, false);
}
#endif

/**
 * @brief Submits a ggml computation graph to the AllSpark backend stream.
 *
 * Tries replay or capture for eligible graphs. The eager path skips
 * non-computing nodes and submits the rest in graph order.
 *
 * @param backend The backend instance owning the execution stream.
 * @param graph The computation graph to submit.
 * @return Submission status. Completion still requires synchronization.
 */
static enum ggml_status ggml_backend_allspark_graph_compute(ggml_backend_t backend, ggml_cgraph * graph) {
    auto & ctx = *(ggml_backend_allspark_context *) backend->context;
    if (!ggml_allspark_check(rtSetDevice(ctx.device), "rtSetDevice", ctx.device)) {
        GGML_ABORT("AllSpark: cannot select device %d for stream %p", ctx.device, ctx.stream);
    }
    ++ctx.pool.graph_id;
    try {
#ifdef GGML_ALLSPARK_USE_GRAPH
        if (ctx.graph_cache) {
            if (auto status = ggml_allspark_try_graph(backend, graph)) {
                return *status;
            }
            ++ctx.graph_cache->bypasses;
        }
#endif
        if (!ctx.graph_cache && !ggml_allspark_preflight(backend, graph)) {
            return GGML_STATUS_FAILED;
        }
    } catch (const std::bad_alloc &) {
        return GGML_STATUS_ALLOC_FAILED;
    } catch (const std::exception & e) {
        GGML_LOG_ERROR("AllSpark: graph execution failed on device %d: %s\n", ctx.device, e.what());
        return GGML_STATUS_FAILED;
    } catch (...) {
        GGML_LOG_ERROR("AllSpark: graph execution failed on device %d\n", ctx.device);
        return GGML_STATUS_FAILED;
    }
    for (int i = 0; i < graph->n_nodes; i++) {
        ggml_tensor * node = graph->nodes[i];
        if (!ggml_allspark_should_compute(node)) {
            continue;
        }
        const bool recoverable = node->op == GGML_OP_ACC || node->op == GGML_OP_SOFT_MAX ||
            node->op == GGML_OP_ADD || node->op == GGML_OP_SUB || node->op == GGML_OP_MUL ||
            node->op == GGML_OP_DIV || node->op == GGML_OP_SET || node->op == GGML_OP_CPY ||
            node->op == GGML_OP_COL2IM_1D || node->op == GGML_OP_REPEAT_BACK ||
            node->op == GGML_OP_ADD_REL_POS || node->op == GGML_OP_IM2COL_3D || node->op == GGML_OP_WIN_PART;
        try {
            const bool ok = ggml_allspark_compute_forward(ctx, node);
            if (!ok) {
                GGML_LOG_ERROR("AllSpark: compute failed for %s (%s) on device %d, stream %p\n",
                               node->name, ggml_op_name(node->op), ctx.device, ctx.stream);
                if (recoverable || node->op == GGML_OP_GET_ROWS || node->op == GGML_OP_SET_ROWS) {
                    return GGML_STATUS_FAILED;
                }
            }
            GGML_ASSERT(ok);
        } catch (const std::exception & e) {
            if (recoverable) {
                GGML_LOG_ERROR("AllSpark: exception computing %s (%s) on device %d, stream %p: %s\n",
                               node->name, ggml_op_name(node->op), ctx.device, ctx.stream, e.what());
                return GGML_STATUS_FAILED;
            }
            GGML_ABORT("AllSpark: exception computing %s (%s) on device %d, stream %p: %s",
                       node->name, ggml_op_name(node->op), ctx.device, ctx.stream, e.what());
        } catch (...) {
            if (recoverable) {
                GGML_LOG_ERROR("AllSpark: exception computing %s (%s) on device %d, stream %p\n",
                               node->name, ggml_op_name(node->op), ctx.device, ctx.stream);
                return GGML_STATUS_FAILED;
            }
            GGML_ABORT("AllSpark: exception computing %s (%s) on device %d, stream %p",
                       node->name, ggml_op_name(node->op), ctx.device, ctx.stream);
        }
    }
    return GGML_STATUS_SUCCESS;
}

/**
 * @brief Retrieves the identifier shared by AllSpark backend instances.
 *
 * @return The AllSpark backend GUID.
 */
static ggml_guid_t ggml_backend_allspark_guid() {
    static ggml_guid guid = { 0x87, 0x8c, 0x42, 0x31, 0xba, 0x6d, 0x44, 0xc9,
                              0xb7, 0x0f, 0x2e, 0x91, 0x5c, 0xa3, 0x68, 0xf2 };
    return &guid;
}

/**
 * @brief Checks whether a backend belongs to AllSpark.
 *
 * Compares its GUID with the identifier shared by AllSpark backend instances.
 *
 * @param backend The backend instance, which may be nullptr.
 * @return True for an AllSpark backend, false otherwise.
 */
bool ggml_backend_is_allspark(ggml_backend_t backend) {
    return backend != nullptr && ggml_guid_matches(backend->guid, ggml_backend_allspark_guid());
}

// buffer

/**
 * @brief Holds the stable metadata and buffer type of a registered AllSpark
 * device.
 */
struct ggml_backend_allspark_device_context {
    int device;
    std::string name;
    std::string description;
    ggml_backend_buffer_type buffer_type;
    std::atomic<size_t> buffer_bytes{0};
};

/**
 * @brief Retrieves the base address of an AllSpark buffer.
 *
 * @param buffer The AllSpark device buffer.
 * @return The device address owned by the buffer.
 */
static void * ggml_backend_allspark_buffer_get_base(ggml_backend_buffer_t buffer) {
    auto * ctx = (ggml_backend_allspark_buffer_context *) buffer->context;
    return ctx->data;
}

/**
 * @brief Finds the buffer that owns a tensor's storage.
 *
 * A view uses the buffer of its root tensor.
 *
 * @param tensor The tensor whose buffer is requested.
 * @return The owning buffer, or nullptr if none has been assigned.
 */
static ggml_backend_buffer_t ggml_allspark_tensor_buffer(const ggml_tensor * tensor) {
    return tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
}

/**
 * @brief Checks whether a tensor access fits within its owning buffer.
 *
 * Validates the requested byte range, complete storage span and buffer
 * identity. For a nonempty view, also verifies that its address and span agree
 * with the root tensor and accumulated view offset.
 *
 * @param buffer The expected owning buffer.
 * @param tensor The tensor to validate.
 * @param nbytes The previously validated complete tensor span in bytes.
 * @param offset The requested byte offset within the tensor.
 * @param size The requested access size in bytes.
 * @return True if the range and storage are valid, false otherwise.
 */
static bool ggml_allspark_buffer_range(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, size_t nbytes, size_t offset, size_t size) {
    if (!tensor || offset > nbytes || size > nbytes - offset ||
        !buffer || buffer->iface.get_base != ggml_backend_allspark_buffer_get_base ||
        ggml_allspark_tensor_buffer(tensor) != buffer || tensor->buffer != buffer) {
        return false;
    }
    auto * ctx = (ggml_backend_allspark_buffer_context *) buffer->context;
    if (nbytes == 0) {
        return size == 0;
    }
    const uintptr_t base = (uintptr_t) ctx->data;
    const uintptr_t addr = (uintptr_t) tensor->data;
    if (!base || !addr || ctx->size > UINTPTR_MAX - base || addr < base ||
        addr - base > ctx->size || nbytes > ctx->size - (addr - base)) {
        return false;
    }
    if (tensor->view_src) {
        const ggml_tensor * root = tensor->view_src;
        size_t root_size;
        const uintptr_t root_addr = (uintptr_t) root->data;
        if (root == tensor || root->view_src || root->type != tensor->type ||
            !ggml_allspark_nbytes(root, root_size) || tensor->view_offs > root_size ||
            nbytes > root_size - tensor->view_offs || root_addr < base || root_addr - base > ctx->size ||
            root_size > ctx->size - (root_addr - base) || addr != root_addr + tensor->view_offs) {
            return false;
        }
    }
    return true;
}

/**
 * @brief Validates tensor storage on the expected device.
 *
 * Reuses the previously validated byte span, avoiding a second span
 * calculation.
 *
 * @param tensor The tensor to validate.
 * @param device The expected device index.
 * @param nbytes The previously validated tensor storage span in bytes.
 * @return True if the complete storage belongs to the device, false otherwise.
 */
bool ggml_allspark_tensor_storage(const ggml_tensor * tensor, int device, size_t nbytes) {
    if (!tensor) {
        return false;
    }
    ggml_backend_buffer_t buffer = ggml_allspark_tensor_buffer(tensor);
    if (!ggml_allspark_buffer_range(buffer, tensor, nbytes, 0, nbytes)) {
        return false;
    }
    auto * ctx = (ggml_backend_allspark_buffer_context *) buffer->context;
    return ctx->device == device;
}

/**
 * @brief Releases the device allocation owned by an AllSpark buffer.
 *
 * Selects the owning device, frees the allocation if present and destroys the
 * buffer context. Failure to release the allocation is fatal.
 *
 * @param buffer The AllSpark buffer whose resources are to be released.
 */
static void ggml_backend_allspark_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    auto * ctx = (ggml_backend_allspark_buffer_context *) buffer->context;
    if (ctx->data && (!ggml_allspark_check(rtSetDevice(ctx->device), "rtSetDevice", ctx->device) ||
        !ggml_allspark_check(rtFree(ctx->data), "rtFree", ctx->device))) {
        GGML_ABORT("AllSpark: cannot free buffer on device %d", ctx->device);
    }
    auto * dev_ctx = (ggml_backend_allspark_device_context *) buffer->buft->context;
    dev_ctx->buffer_bytes.fetch_sub(ctx->size, std::memory_order_relaxed);
    delete ctx;
}

/**
 * @brief Initializes a tensor in an existing AllSpark buffer.
 *
 * Tensor addresses have already been assigned by ggml. This callback validates
 * the tensor span and its relationship to the owning buffer without allocating
 * storage.
 *
 * @param buffer The owning device buffer.
 * @param tensor The tensor whose storage has been assigned.
 * @return GGML_STATUS_SUCCESS for valid storage, or GGML_STATUS_FAILED
 * otherwise.
 */
static enum ggml_status ggml_backend_allspark_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    size_t size;
    return ggml_allspark_nbytes(tensor, size) && ggml_allspark_buffer_range(buffer, tensor, size, 0, size) ?
        GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
}

/**
 * @brief Checks a byte range before accessing an AllSpark buffer.
 *
 * Validates the complete tensor span and selects the owning device for the
 * synchronous access. Aborts on invalid storage, range or device selection.
 *
 * @param buffer The owning device buffer.
 * @param tensor The tensor to access.
 * @param offset The byte offset within the tensor.
 * @param size The access size in bytes.
 */
static void ggml_allspark_buffer_check(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, size_t offset, size_t size) {
    auto * ctx = (ggml_backend_allspark_buffer_context *) buffer->context;
    size_t nbytes;
    if (!ggml_allspark_nbytes(tensor, nbytes) || !ggml_allspark_buffer_range(buffer, tensor, nbytes, offset, size) ||
        !ggml_allspark_check(rtSetDevice(ctx->device), "rtSetDevice", ctx->device)) {
        GGML_ABORT("AllSpark: invalid buffer access on device %d, offset %zu, size %zu", ctx->device, offset, size);
    }
}

/**
 * @brief Copies a byte range from host memory to an AllSpark tensor.
 *
 * Uses synchronous runtime transfer after validating storage and range. Aborts
 * on a reported transfer failure.
 *
 * @param buffer The device buffer containing the tensor.
 * @param tensor The destination tensor.
 * @param data The host source data.
 * @param offset The byte offset within the tensor.
 * @param size The number of bytes to copy.
 */
static void ggml_backend_allspark_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_allspark_buffer_check(buffer, tensor, offset, size);
    if (size == 0) {
        return;
    }
    auto * ctx = (ggml_backend_allspark_buffer_context *) buffer->context;
    if (!data || !ggml_allspark_check(rtMemcpy((char *) tensor->data + offset, data, size, rtMemcpyHostToDevice), "rtMemcpy H2D", ctx->device)) {
        GGML_ABORT("AllSpark: upload failed on device %d, offset %zu, size %zu", ctx->device, offset, size);
    }
}

/**
 * @brief Copies a byte range from an AllSpark tensor to host memory.
 *
 * Uses synchronous runtime transfer after validating storage and range. Aborts
 * on a reported transfer failure.
 *
 * @param buffer The device buffer containing the tensor.
 * @param tensor The source tensor.
 * @param data The destination host buffer.
 * @param offset The byte offset within the tensor.
 * @param size The number of bytes to copy.
 */
static void ggml_backend_allspark_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_allspark_buffer_check(buffer, tensor, offset, size);
    if (size == 0) {
        return;
    }
    auto * ctx = (ggml_backend_allspark_buffer_context *) buffer->context;
    if (!data || !ggml_allspark_check(rtMemcpy(data, (char *) tensor->data + offset, size, rtMemcpyDeviceToHost), "rtMemcpy D2H", ctx->device)) {
        GGML_ABORT("AllSpark: download failed on device %d, offset %zu, size %zu", ctx->device, offset, size);
    }
}

/**
 * @brief Sets a byte range of an AllSpark tensor to a specified value.
 *
 * Validates the range and selects the owning device before calling the
 * synchronous runtime memory set.
 *
 * @param buffer The device buffer containing the tensor.
 * @param tensor The tensor to modify.
 * @param value The byte value to write.
 * @param offset The byte offset within the tensor.
 * @param size The number of bytes to set.
 */
static void ggml_backend_allspark_buffer_memset_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    ggml_allspark_buffer_check(buffer, tensor, offset, size);
    auto * ctx = (ggml_backend_allspark_buffer_context *) buffer->context;
    if (size && !ggml_allspark_check(rtMemset((char *) tensor->data + offset, value, size), "rtMemset", ctx->device)) {
        GGML_ABORT("AllSpark: memset failed on device %d, offset %zu, size %zu", ctx->device, offset, size);
    }
}

/**
 * @brief Fills an entire AllSpark buffer with a specified byte value.
 *
 * Selects the owning device before clearing nonempty storage.
 *
 * @param buffer The device buffer to clear.
 * @param value The byte value to write.
 */
static void ggml_backend_allspark_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    auto * ctx = (ggml_backend_allspark_buffer_context *) buffer->context;
    if (ctx->size && (!ggml_allspark_check(rtSetDevice(ctx->device), "rtSetDevice", ctx->device) ||
        !ggml_allspark_check(rtMemset(ctx->data, value, ctx->size), "rtMemset", ctx->device))) {
        GGML_ABORT("AllSpark: clear failed on device %d, size %zu", ctx->device, ctx->size);
    }
}

/**
 * @brief Copies tensors with identical layouts on the same AllSpark device.
 *
 * Copies their full byte span, including gaps between strided elements. Empty
 * or exactly aliased tensors need no transfer. Partially overlapping ranges are
 * rejected so the generic ggml entry point can perform a staged copy.
 *
 * @param buffer The destination device buffer.
 * @param src The source tensor.
 * @param dst The destination tensor.
 * @return True if the copy succeeded or was unnecessary, false for unsupported
 * storage, layout or overlap.
 *
 * @note A reported runtime copy failure is fatal.
 */
static bool ggml_backend_allspark_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * src, ggml_tensor * dst) {
    auto * ctx = (ggml_backend_allspark_buffer_context *) buffer->context;
    size_t size;
    if (!ggml_are_same_layout(src, dst) || !ggml_allspark_nbytes(src, size) ||
        !ggml_allspark_tensor_storage(src, ctx->device, size) ||
        !ggml_allspark_buffer_range(buffer, dst, size, 0, size)) {
        return false;
    }
    if (!size || src->data == dst->data) {
        return true;
    }
    if (ggml_allspark_ranges_overlap(src->data, size, dst->data, size)) {
        return false;
    }
    if (!ggml_allspark_check(rtSetDevice(ctx->device), "rtSetDevice", ctx->device) ||
        !ggml_allspark_check(rtMemcpy(dst->data, src->data, size, rtMemcpyDeviceToDevice), "rtMemcpy D2D", ctx->device)) {
        GGML_ABORT("AllSpark: copy failed on device %d, size %zu", ctx->device, size);
    }
    return true;
}

static const ggml_backend_buffer_i ggml_backend_allspark_buffer_interface = {
    /* .free_buffer   = */ ggml_backend_allspark_buffer_free_buffer,
    /* .get_base      = */ ggml_backend_allspark_buffer_get_base,
    /* .init_tensor   = */ ggml_backend_allspark_buffer_init_tensor,
    /* .memset_tensor = */ ggml_backend_allspark_buffer_memset_tensor,
    /* .set_tensor    = */ ggml_backend_allspark_buffer_set_tensor,
    /* .get_tensor    = */ ggml_backend_allspark_buffer_get_tensor,
    /* .set_tensor_2d = */ nullptr,
    /* .get_tensor_2d = */ nullptr,
    /* .cpy_tensor    = */ ggml_backend_allspark_buffer_cpy_tensor,
    /* .clear         = */ ggml_backend_allspark_buffer_clear,
    /* .reset         = */ nullptr,
    /* .set_tensor_n  = */ nullptr,
    /* .get_tensor_n  = */ nullptr,
    /* .cpy_tensor_n  = */ nullptr,
};

// buffer type

/**
 * @brief Retrieves the name of an AllSpark buffer type.
 *
 * @param buft The buffer type associated with a registered device.
 * @return The name of the registered device.
 */
static const char * ggml_backend_allspark_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    return ggml_backend_dev_name(buft->device);
}

/**
 * @brief Allocates an AllSpark device buffer for tensor storage.
 *
 * Allocates memory directly from the runtime, independently of the temporary
 * pool. Checks address alignment and releases the allocation if buffer
 * initialization fails.
 *
 * @param buft The buffer type identifying the owning device.
 * @param size The requested buffer size in bytes.
 * @return The allocated buffer, or nullptr on failure.
 */
static ggml_backend_buffer_t ggml_backend_allspark_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    auto * dev_ctx = (ggml_backend_allspark_device_context *) buft->context;
    const int device = dev_ctx->device;
    std::unique_ptr<ggml_backend_allspark_buffer_context> ctx;
    try {
        ctx = std::make_unique<ggml_backend_allspark_buffer_context>();
        ctx->device = device;
        ctx->size = size;
        if (size > 0) {
            if (!ggml_allspark_check(rtSetDevice(device), "rtSetDevice", device)) {
                return nullptr;
            }
            const bool allocated = ggml_allspark_check(rtMalloc(&ctx->data, size), "rtMalloc", device);
            if (!allocated || !ctx->data || (uintptr_t) ctx->data % GGML_ALLSPARK_ALIGNMENT != 0 ||
                size > UINTPTR_MAX - (uintptr_t) ctx->data) {
                if (ctx->data && !ggml_allspark_check(rtFree(ctx->data), "rtFree", device)) {
                    GGML_ABORT("AllSpark: cannot release failed allocation on device %d", device);
                }
                GGML_LOG_ERROR("AllSpark: invalid allocation on device %d, size %zu\n", device, size);
                return nullptr;
            }
        }
        ggml_backend_buffer_t buffer = ggml_backend_buffer_init(buft, ggml_backend_allspark_buffer_interface, ctx.get(), size);
        dev_ctx->buffer_bytes.fetch_add(size, std::memory_order_relaxed);
        ctx.release();
        return buffer;
    } catch (const std::exception & e) {
        GGML_LOG_ERROR("AllSpark: buffer allocation failed on device %d: %s\n", device, e.what());
        if (ctx && ctx->data && !ggml_allspark_check(rtFree(ctx->data), "rtFree", device)) {
            GGML_ABORT("AllSpark: cannot release buffer after initialization failure");
        }
        return nullptr;
    }
}

/**
 * @brief Retrieves the alignment required by AllSpark tensor buffers.
 *
 * @param buft The AllSpark buffer type.
 * @return The required alignment in bytes.
 */
static size_t ggml_backend_allspark_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    return GGML_ALLSPARK_ALIGNMENT;
}

/**
 * @brief Computes the storage required for a tensor in an AllSpark buffer.
 *
 * Uses the full byte span, including gaps in strided layouts. Invalid metadata
 * or size arithmetic is fatal.
 *
 * @param buft The AllSpark buffer type.
 * @param tensor The tensor whose storage size is requested.
 * @return The required storage size in bytes.
 */
static size_t ggml_backend_allspark_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    GGML_UNUSED(buft);
    size_t size;
    if (!ggml_allspark_nbytes(tensor, size)) {
        GGML_ABORT("AllSpark: invalid tensor allocation size");
    }
    return size;
}

static const ggml_backend_buffer_type_i ggml_backend_allspark_buffer_type_interface = {
    /* .get_name         = */ ggml_backend_allspark_buffer_type_get_name,
    /* .alloc_buffer     = */ ggml_backend_allspark_buffer_type_alloc_buffer,
    /* .alloc_buffer_n   = */ nullptr,
    /* .get_alignment    = */ ggml_backend_allspark_buffer_type_get_alignment,
    /* .get_max_size     = */ nullptr,
    /* .get_alloc_size   = */ ggml_backend_allspark_buffer_type_get_alloc_size,
    /* .get_alloc_size_n = */ nullptr,
    /* .is_host          = */ nullptr,
};

// asynchronous transfers

/**
 * @brief Validates a tensor byte range for transfer on the backend stream.
 *
 * Validates the view and owning allocation before examining the private buffer
 * context, then checks that the allocation is on the stream's device.
 *
 * @param ctx The backend context owning the stream.
 * @param tensor The allocated tensor to access.
 * @param offset The byte offset within the tensor.
 * @param size The number of bytes to access.
 */
static void ggml_allspark_check_async_access(const ggml_backend_allspark_context & ctx, const ggml_tensor * tensor, size_t offset, size_t size) {
    const auto buffer = ggml_allspark_tensor_buffer(tensor);
    size_t nbytes;
    if (!ggml_allspark_nbytes(tensor, nbytes) || !ggml_allspark_buffer_range(buffer, tensor, nbytes, offset, size) ||
        static_cast<const ggml_backend_allspark_buffer_context *>(buffer->context)->device != ctx.device) {
        GGML_ABORT("AllSpark: invalid async buffer access on device %d, offset %zu, size %zu", ctx.device, offset, size);
    }
}

/**
 * @brief Submits a nonempty transfer to the backend stream.
 *
 * Selects the stream's device and treats runtime failures as fatal. A failed
 * submission can have queued work, so callers cannot retry with a sync copy.
 *
 * @param ctx The backend context owning the stream.
 * @param dst The validated destination address.
 * @param src The validated source address.
 * @param size The number of bytes to transfer.
 * @param kind The runtime transfer direction.
 * @param operation The runtime operation and direction for diagnostics.
 */
static void ggml_allspark_submit_copy(ggml_backend_allspark_context & ctx, void * dst, const void * src,
        size_t size, rtMemcpyKind kind, const char * operation) {
#ifdef GGML_ALLSPARK_USE_GRAPH
    if (ctx.graph_cache && kind != rtMemcpyDeviceToHost) {
        ctx.graph_cache->inputs_valid = false;
    }
#endif
    if (!ggml_allspark_check(rtSetDevice(ctx.device), "rtSetDevice", ctx.device) ||
        !ggml_allspark_check(ctx.copy_async(dst, src, size, kind, ctx.stream), operation, ctx.device)) {
        GGML_ABORT("AllSpark: %s submission failed on device %d, size %zu", operation, ctx.device, size);
    }
}

/**
 * @brief Queues a host-to-device transfer of a tensor byte range.
 *
 * The source data must remain valid and unchanged, and the device allocation
 * must remain valid, until the transfer completes on the backend stream.
 *
 * @param backend The AllSpark backend instance.
 * @param tensor The destination tensor on the backend device.
 * @param data The host source address, which may be null for an empty copy.
 * @param offset The byte offset within the tensor.
 * @param size The number of bytes to copy.
 */
static void ggml_backend_allspark_set_tensor_async(ggml_backend_t backend, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    auto & ctx = *static_cast<ggml_backend_allspark_context *>(backend->context);
    ggml_allspark_check_async_access(ctx, tensor, offset, size);
    if (size == 0) {
        return;
    }
    if (!data) {
        GGML_ABORT("AllSpark: null async upload source");
    }
    ggml_allspark_submit_copy(ctx, (char *) tensor->data + offset, data, size, rtMemcpyHostToDevice, "rtMemcpyAsync H2D");
}

/**
 * @brief Queues a device-to-host transfer of a tensor byte range.
 *
 * Both allocations must remain valid until the transfer completes. The caller
 * must wait for completion before reading or modifying the host destination.
 *
 * @param backend The AllSpark backend instance.
 * @param tensor The source tensor on the backend device.
 * @param data The host destination, which may be null for an empty copy.
 * @param offset The byte offset within the tensor.
 * @param size The number of bytes to copy.
 */
static void ggml_backend_allspark_get_tensor_async(ggml_backend_t backend, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    auto & ctx = *static_cast<ggml_backend_allspark_context *>(backend->context);
    ggml_allspark_check_async_access(ctx, tensor, offset, size);
    if (size == 0) {
        return;
    }
    if (!data) {
        GGML_ABORT("AllSpark: null async download destination");
    }
    ggml_allspark_submit_copy(ctx, data, (const char *) tensor->data + offset, size, rtMemcpyDeviceToHost, "rtMemcpyAsync D2H");
}

/**
 * @brief Queues a copy of identical tensor layouts on one backend stream.
 *
 * Copies the full storage span, including stride gaps. Both allocations must
 * stay valid until completion. Empty and exactly aliased spans need no work.
 *
 * @param backend_src The backend that owns the source work.
 * @param backend_dst The backend that owns the destination work.
 * @param src The source tensor.
 * @param dst The destination tensor.
 * @return True if the copy was queued or unnecessary. False leaves both
 * streams untouched for the synchronous fallback.
 */
static bool ggml_backend_allspark_cpy_tensor_async(ggml_backend_t backend_src, ggml_backend_t backend_dst,
        const ggml_tensor * src, ggml_tensor * dst) {
    if (backend_src != backend_dst || !ggml_backend_is_allspark(backend_dst)) {
        return false;
    }
    auto & ctx = *static_cast<ggml_backend_allspark_context *>(backend_dst->context);
    size_t size;
    if (!ggml_are_same_layout(src, dst) || !ggml_allspark_nbytes(src, size) ||
        !ggml_allspark_tensor_storage(src, ctx.device, size) || !ggml_allspark_tensor_storage(dst, ctx.device, size)) {
        return false;
    }
    if (!size || src->data == dst->data) {
        return true;
    }
    if (ggml_allspark_ranges_overlap(src->data, size, dst->data, size)) {
        return false;
    }
    ggml_allspark_submit_copy(ctx, dst->data, src->data, size, rtMemcpyDeviceToDevice, "rtMemcpyAsync D2D");
    return true;
}

static const ggml_backend_i ggml_backend_allspark_interface = {
    /* .get_name                = */ ggml_backend_allspark_get_name,
    /* .free                    = */ ggml_backend_allspark_free,
    /* .set_tensor_async        = */ ggml_backend_allspark_set_tensor_async,
    /* .get_tensor_async        = */ ggml_backend_allspark_get_tensor_async,
    /* .set_tensor_2d_async     = */ nullptr,
    /* .get_tensor_2d_async     = */ nullptr,
    /* .cpy_tensor_async        = */ ggml_backend_allspark_cpy_tensor_async,
    /* .synchronize             = */ ggml_backend_allspark_synchronize,
    /* .graph_plan_create       = */ nullptr,
    /* .graph_plan_free         = */ nullptr,
    /* .graph_plan_update       = */ nullptr,
    /* .graph_plan_compute      = */ nullptr,
    /* .graph_compute           = */ ggml_backend_allspark_graph_compute,
    /* .event_record            = */ nullptr,
    /* .event_wait              = */ nullptr,
    /* .graph_optimize          = */ nullptr,
};

// device

/**
 * @brief Retrieves an AllSpark device's registered name.
 *
 * @param dev The registered device.
 * @return The device name owned by the registry.
 */
static const char * ggml_backend_allspark_device_get_name(ggml_backend_dev_t dev) {
    auto * ctx = (ggml_backend_allspark_device_context *) dev->context;
    return ctx->name.c_str();
}

/**
 * @brief Retrieves an AllSpark device's registered description.
 *
 * @param dev The registered device.
 * @return The device description owned by the registry.
 */
static const char * ggml_backend_allspark_device_get_description(ggml_backend_dev_t dev) {
    auto * ctx = (ggml_backend_allspark_device_context *) dev->context;
    return ctx->description.c_str();
}

namespace ggml_allspark {

void memory_info::constrain(size_t limit, size_t used) {
    total = std::min(total, limit);
    free = std::min(free, used < limit ? limit - used : 0);
}

memory_info host_memory(std::istream & input) {
    memory_info info;
    bool available = false;
    std::string line;
    while (std::getline(input, line)) {
        std::istringstream row(line);
        std::string key, unit;
        size_t kb;
        if (!(row >> key >> kb >> unit) || unit != "kB" || kb > SIZE_MAX / 1024) {
            continue;
        }
        if (key == "MemTotal:") {
            info.total = kb * 1024;
        } else if (key == "MemAvailable:") {
            info.free = kb * 1024;
            available = true;
        }
        if (info.total && available) {
            info.free = std::min(info.free, info.total);
            return info;
        }
    }
    return {};
}

// A container may mount its own cgroup at the root. Also check visible ancestors
// of nested process cgroups, since the tightest headroom can be at any level.
static void constrain_cgroup(memory_info & info, const std::string & root, std::string path, bool v2) {
    const char * max_file = v2 ? "/memory.max" : "/memory.limit_in_bytes";
    const char * use_file = v2 ? "/memory.current" : "/memory.usage_in_bytes";
    if (path.find("/..") != std::string::npos) {
        path.clear();
    }
    for (;;) {
        size_t limit, used;
        // The v2 value "max" is not numeric. The v1 unlimited sentinel is very large.
        if (std::ifstream(root + path + max_file) >> limit) {
            if (!(std::ifstream(root + path + use_file) >> used)) {
                info = {};
                return;
            }
            info.constrain(limit, used);
        }
        if (path.empty() || path == "/") {
            break;
        }
        path.erase(path.rfind('/'));
    }
}

memory_info sim_memory(size_t allocated, size_t device_limit, const char * limit_mib) {
    // ESL's MapCudaSpace uses a 32 GiB range even on hosts with much more RAM.
    constexpr size_t mib = 1024 * 1024;
    size_t capacity = 32768 * mib;
    if (device_limit) {
        capacity = std::min(capacity, device_limit);
    }
    if (limit_mib && *limit_mib) {
        size_t value;
        const char * end = limit_mib + std::char_traits<char>::length(limit_mib);
        const auto parsed = std::from_chars(limit_mib, end, value);
        if (parsed.ec != std::errc{} || parsed.ptr != end || !value || value > SIZE_MAX / mib) {
            return {};
        }
        capacity = std::min(capacity, value * mib);
    }

    std::ifstream meminfo("/proc/meminfo");
    memory_info info = host_memory(meminfo);
    info.constrain(capacity, allocated);

    std::ifstream groups("/proc/self/cgroup");
    std::string line;
    while (std::getline(groups, line)) {
        const auto first = line.find(':');
        const auto last = line.find(":/");
        if (first == std::string::npos || last == std::string::npos || last <= first) {
            continue;
        }
        const auto controllers = line.substr(first + 1, last - first - 1);
        if (controllers.empty()) {
            constrain_cgroup(info, "/sys/fs/cgroup", line.substr(last + 1), true);
        } else if (("," + controllers + ",").find(",memory,") != std::string::npos) {
            constrain_cgroup(info, "/sys/fs/cgroup/memory", line.substr(last + 1), false);
        }
    }
    return info;
}

} // namespace ggml_allspark

/**
 * @brief Queries the free and total memory of an AllSpark device.
 *
 * Selects the device before querying the runtime. Sets both output values to
 * zero if the query fails.
 *
 * @param dev The registered device.
 * @param free Pointer to the free device memory size in bytes.
 * @param total Pointer to the total device memory size in bytes.
 */
static void ggml_backend_allspark_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    auto * ctx = (ggml_backend_allspark_device_context *) dev->context;
    *free = *total = 0;
    if (!ggml_allspark_check(rtSetDevice(ctx->device), "rtSetDevice", ctx->device)) {
        return;
    }
    rtNpuMemInfo info{};
    const auto status = rtNpuMemGetInfo(&info);
    if (status == rtSuccess) {
        if (info.npuTotal && info.npuFree <= info.npuTotal) {
            *free = info.npuFree;
            *total = info.npuTotal;
        } else {
            GGML_LOG_ERROR("AllSpark: invalid NPU memory on device %d: %zu free of %zu\n",
                           ctx->device, info.npuFree, info.npuTotal);
        }
        return;
    }

    // Only the simulator can use host RAM. Never substitute it for a failed hardware query.
    const char * sim = std::getenv("ALLSPARK_SIM_HOME");
    if (!sim || !*sim) {
        sim = std::getenv("SIM_V212_HOME");
    }
    if (status != rtErrorNotYetImplemented || !sim || !*sim) {
        ggml_allspark_check(status, "rtNpuMemGetInfo", ctx->device);
        return;
    }
    try {
        rtDeviceProp props{};
        const size_t limit = rtGetDeviceProperties(&props, ctx->device) == rtSuccess ? props.totalGlobalMem : 0;
        const auto estimate = ggml_allspark::sim_memory(ctx->buffer_bytes.load(std::memory_order_relaxed),
                                                       limit, std::getenv("GGML_ALLSPARK_SIM_MEMORY_MIB"));
        *free = estimate.free;
        *total = estimate.total;
        if (!*total) {
            GGML_LOG_ERROR("AllSpark: cannot estimate SIM memory, check /proc and GGML_ALLSPARK_SIM_MEMORY_MIB\n");
        }
    } catch (const std::exception & e) {
        GGML_LOG_ERROR("AllSpark: cannot estimate SIM memory: %s\n", e.what());
    }
}

/**
 * @brief Retrieves the ggml device classification for AllSpark.
 *
 * @param dev The registered device.
 * @return GGML_BACKEND_DEVICE_TYPE_GPU.
 */
static enum ggml_backend_dev_type ggml_backend_allspark_device_get_type(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return GGML_BACKEND_DEVICE_TYPE_GPU;
}

/**
 * @brief Retrieves the properties of an AllSpark device.
 *
 * Populates the device properties and advertises asynchronous transfers on
 * the backend stream.
 *
 * @param dev The registered device.
 * @param props The output device properties.
 */
static void ggml_backend_allspark_device_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    *props = {};
    props->name        = ggml_backend_allspark_device_get_name(dev);
    props->description = ggml_backend_allspark_device_get_description(dev);
    props->type        = ggml_backend_allspark_device_get_type(dev);
    ggml_backend_allspark_device_get_memory(dev, &props->memory_free, &props->memory_total);
    props->caps.async  = true;
}

struct ggml_allspark_params {
    size_t pool_limit = SIZE_MAX;
    bool graph = false;
    size_t graph_capacity = 4;
};

/**
 * @brief Parses comma-separated options once per backend instance.
 *
 * @param params Optional backend parameters, with explicit graph mode taking
 * precedence over the environment.
 * @param config Defaults updated with validated parameter values.
 * @return False on unknown keys, duplicate keys or invalid values.
 */
static bool ggml_allspark_parse_params(const char * params, ggml_allspark_params & config) {
    constexpr size_t mib = 1024 * 1024;
    bool has_target = false;
    bool has_pool_limit = false;
    bool has_graph = false;
    bool has_capacity = false;
    std::string_view remaining(params ? params : "");
    while (!remaining.empty()) {
        const size_t comma = remaining.find(',');
        const auto param = remaining.substr(0, comma);
        const size_t eq = param.find('=');
        if (eq == std::string_view::npos) {
            return false;
        }
        const auto key = param.substr(0, eq);
        const auto value = param.substr(eq + 1);
        auto parse_size = [&](size_t & dst, bool & seen, size_t unit) {
            size_t number = 0;
            const auto result = std::from_chars(value.data(), value.data() + value.size(), number);
            if (seen || result.ec != std::errc{} || result.ptr != value.data() + value.size() || number > SIZE_MAX / unit) {
                return false;
            }
            dst = number * unit;
            seen = true;
            return true;
        };
        if (key == "target" && value == "GX815P" && !has_target) {
            has_target = true;
        } else if (key == "graph" && (value == "on" || value == "off") && !has_graph) {
            config.graph = value == "on";
            has_graph = true;
        } else if (key == "pool_cache_limit_mib") {
            if (!parse_size(config.pool_limit, has_pool_limit, mib)) {
                return false;
            }
        } else if (key == "graph_cache_capacity") {
            if (!parse_size(config.graph_capacity, has_capacity, 1) || config.graph_capacity > SIZE_MAX / 2) {
                return false;
            }
        } else {
            return false;
        }
        if (comma == std::string_view::npos) {
            break;
        }
        remaining.remove_prefix(comma + 1);
        if (remaining.empty()) {
            return false;
        }
    }
    if (!has_graph) {
        const char * mode = std::getenv("GGML_ALLSPARK_GRAPH");
        config.graph = mode && std::string_view(mode) == "on";
    }
    return true;
}

/**
 * @brief Initializes an AllSpark backend for the registered device.
 *
 * Validates optional parameters, selects the device and creates a backend
 * context with one stream shared by ACLIB and the temporary memory pool. Cleans
 * up a stream created during failed initialization.
 *
 * @param dev The registered device.
 * @param params The optional backend parameters, or nullptr for defaults.
 * @return The initialized backend, or nullptr on failure.
 */
static ggml_backend_t ggml_backend_allspark_device_init(ggml_backend_dev_t dev, const char * params) {
    auto * dev_ctx = (ggml_backend_allspark_device_context *) dev->context;
    ggml_allspark_params config;
    if (!ggml_allspark_parse_params(params, config)) {
        GGML_LOG_ERROR("AllSpark: invalid target, pool_cache_limit_mib, graph or graph_cache_capacity\n");
        return nullptr;
    }
#ifndef GGML_ALLSPARK_USE_GRAPH
    if (config.graph) {
        GGML_LOG_ERROR("AllSpark: graph=on requires a build with GGML_ALLSPARK_USE_GRAPH=ON\n");
        return nullptr;
    }
#endif
    if (!ggml_allspark_check(rtSetDevice(dev_ctx->device), "rtSetDevice", dev_ctx->device)) {
        return nullptr;
    }

    try {
        auto ctx = std::make_unique<ggml_backend_allspark_context>();
        ctx->device          = dev_ctx->device;
        ctx->pool.cache_limit = config.pool_limit;
        if (!ctx->pool.vmm.init(ctx->device)) {
            return nullptr;
        }
#ifdef GGML_ALLSPARK_USE_GRAPH
        if (config.graph && config.graph_capacity) {
            ctx->graph_cache = std::make_shared<ggml_allspark_graph_cache>();
            ctx->graph_cache->capacity = config.graph_capacity;
        }
#endif
        ctx->aclib.target      = "GX815P";
        ctx->aclib.cluster_num = 1;
        auto backend = std::make_unique<ggml_backend>(ggml_backend{
            /* .guid    = */ ggml_backend_allspark_guid(),
            /* .iface   = */ ggml_backend_allspark_interface,
            /* .device  = */ dev,
            /* .context = */ ctx.get(),
        });
        if (!ggml_allspark_check(rtStreamCreate(&ctx->stream), "rtStreamCreate", ctx->device)) {
            if (ctx->stream && !ggml_allspark_check(rtStreamDestroy(ctx->stream), "rtStreamDestroy", ctx->device)) {
                GGML_ABORT("AllSpark: cannot release stream after initialization failure");
            }
            return nullptr;
        }
        if (!ctx->stream) {
            GGML_LOG_ERROR("AllSpark: rtStreamCreate returned a null stream on device %d\n", ctx->device);
            return nullptr;
        }
        ctx->aclib.stream = ctx->stream;
        ctx->pool.device = ctx->device;
        ctx->pool.stream = ctx->stream;
        ctx.release();
        return backend.release();
    } catch (const std::exception & e) {
        GGML_LOG_ERROR("AllSpark: failed to initialize device %d: %s\n", dev_ctx->device, e.what());
        return nullptr;
    }
}

/**
 * @brief Retrieves the buffer type for an AllSpark device.
 *
 * @param dev The registered device.
 * @return The buffer type owned by the device context.
 */
static ggml_backend_buffer_type_t ggml_backend_allspark_device_get_buffer_type(ggml_backend_dev_t dev) {
    auto * ctx = (ggml_backend_allspark_device_context *) dev->context;
    return &ctx->buffer_type;
}

/**
 * @brief Checks whether an AllSpark device supports a ggml operation.
 *
 * Checks operand descriptors and operation-specific layout restrictions.
 * The ADD execution path retains its existing storage checks.
 *
 * @param dev The registered device.
 * @param op The operation to query.
 * @return True if the operation is supported, false otherwise.
 */
static bool ggml_backend_allspark_device_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    GGML_UNUSED(dev);

    if (!op) {
        return false;
    }

    switch (op->op) {
        case GGML_OP_WIN_UNPART:
            return ggml_allspark_supports_win_unpart(op);
        case GGML_OP_RWKV_WKV7:
            return ggml_allspark_supports_rwkv_wkv7(op);
        case GGML_OP_GATED_LINEAR_ATTN:
            return ggml_allspark_supports_gated_linear_attn(op);
        case GGML_OP_TIMESTEP_EMBEDDING:
            return ggml_allspark_supports_timestep_embedding(op);
        case GGML_OP_COUNT_EQUAL:
            return ggml_allspark_supports_count_equal(op);
        case GGML_OP_ADD_ID:
            return ggml_allspark_supports_add_id(op);
        case GGML_OP_IM2COL:
            return ggml_allspark_supports_im2col(op);
        case GGML_OP_IM2COL_3D:
            return ggml_allspark_supports_im2col_3d(op);
        case GGML_OP_DSV4_HC_PRE:
            return ggml_allspark_supports_dsv4_hc_pre(op);
        case GGML_OP_DSV4_HC_COMB:
            return ggml_allspark_supports_dsv4_hc_comb(op);
        case GGML_OP_RWKV_WKV6:
            return ggml_allspark_supports_rwkv_wkv6(op);
        case GGML_OP_TOP_K_MASK:
            return ggml_allspark_supports_top_k_mask(op);
        case GGML_OP_SSM_SCAN:
            return ggml_allspark_supports_ssm_scan(op);
        case GGML_OP_GET_REL_POS:
            return ggml_allspark_supports_get_rel_pos(op);
        case GGML_OP_DSV4_HC_POST:
            return ggml_allspark_supports_dsv4_hc_post(op);
        case GGML_OP_ACC:
            return ggml_allspark_supports_acc(op);
        case GGML_OP_OUT_PROD:
            return ggml_allspark_supports_out_prod(op);
        case GGML_OP_COS:
            return ggml_allspark_supports_cos(op);
        case GGML_OP_ROLL:
            return ggml_allspark_supports_roll(op);
        case GGML_OP_MEAN:
            return ggml_allspark_supports_mean(op);
        case GGML_OP_ROPE:
            return ggml_allspark_supports_rope(op);
        case GGML_OP_WIN_PART:
            return ggml_allspark_supports_win_part(op);
        case GGML_OP_CUMSUM:
            return ggml_allspark_supports_cumsum(op);
        case GGML_OP_SOFT_MAX:
            return ggml_allspark_supports_soft_max(op);
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(op)) {
                case GGML_GLU_OP_REGLU:
                case GGML_GLU_OP_GEGLU:
                case GGML_GLU_OP_GEGLU_ERF:
                case GGML_GLU_OP_GEGLU_QUICK:
                    return (!op->src[1] || ggml_get_op_params_i32(op, 1) == 0) &&
                        ggml_allspark_supports_elementwise_rows(op, op->src[1] ? 1 : 2);
                case GGML_GLU_OP_SWIGLU:
                    return ggml_allspark_supports_swiglu(op);
                case GGML_GLU_OP_SWIGLU_OAI:
                    return ggml_allspark_supports_glu(op, true);
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    return ggml_allspark_supports_glu(op, false);
                default:
                    return false;
            }
        case GGML_OP_GET_ROWS:
            return ggml_allspark_supports_get_rows(op);
        case GGML_OP_SET_ROWS:
            return ggml_allspark_supports_set_rows(op);
        case GGML_OP_ARANGE:
            return ggml_allspark_supports_arange(op);
        case GGML_OP_FILL:
            return ggml_allspark_supports_fill(op);
        case GGML_OP_LIGHTNING_INDEXER:
            return ggml_allspark_supports_lightning_indexer(op);
        case GGML_OP_SSM_CONV:
            return ggml_allspark_supports_ssm_conv(op);
        case GGML_OP_SET:
            return ggml_allspark_supports_set(op);
        case GGML_OP_CONCAT:
            return ggml_allspark_supports_concat(op);
        case GGML_OP_NONE:
        case GGML_OP_VIEW:
        case GGML_OP_RESHAPE:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_PERMUTE:
            return true;

        case GGML_OP_MUL_MAT:
            return ggml_allspark_supports_mul_mat(op);
        case GGML_OP_CPY:
            return ggml_allspark_supports_cpy(op);
        case GGML_OP_SCALE:
            return ggml_allspark_supports_scale(op);
        case GGML_OP_CONT:
            return ggml_allspark_supports_cont(op);
        case GGML_OP_DIAG:
            return ggml_allspark_supports_diag(op);
        case GGML_OP_SOLVE_TRI:
            return ggml_allspark_supports_solve_tri(op);

        case GGML_OP_REPEAT:
            return ggml_allspark_supports_repeat(op);
        case GGML_OP_REPEAT_BACK:
            return ggml_allspark_supports_repeat_back(op);
        case GGML_OP_SUM:
            return ggml_allspark_supports_sum(op);
        case GGML_OP_PAD:
            return ggml_allspark_supports_pad(op);
        case GGML_OP_PAD_REFLECT_1D:
            return ggml_allspark_supports_pad_reflect_1d(op);
        case GGML_OP_ARGMAX:
            return ggml_allspark_supports_argmax(op);
        case GGML_OP_TOP_K:
            return ggml_allspark_supports_top_k(op);
        case GGML_OP_ARGSORT:
            return ggml_allspark_supports_argsort(op);
        case GGML_OP_POOL_1D:
            return ggml_allspark_supports_pool_1d(op);
        case GGML_OP_COL2IM_1D:
            return ggml_allspark_supports_col2im_1d(op);
        case GGML_OP_POOL_2D:
            return ggml_allspark_supports_pool_2d(op);
        case GGML_OP_UPSCALE:
            return ggml_allspark_supports_upscale(op);
        case GGML_OP_SUM_ROWS:
        case GGML_OP_DUP:
        case GGML_OP_SQRT:
        case GGML_OP_SQR:
        case GGML_OP_SIN:
        case GGML_OP_LEAKY_RELU:
        case GGML_OP_NORM:
        case GGML_OP_RMS_NORM:
        case GGML_OP_L2_NORM:
        case GGML_OP_TRI:
        case GGML_OP_GROUP_NORM:
            return ggml_allspark_supports_single(op);

        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(op)) {
                case GGML_UNARY_OP_XIELU:
                    return ggml_allspark_supports_xielu(op);
                case GGML_UNARY_OP_GELU_QUICK:
                    return ggml_allspark_supports_gelu_quick(op);
                case GGML_UNARY_OP_SIGMOID:
                case GGML_UNARY_OP_SILU:
                case GGML_UNARY_OP_SOFTPLUS:
                case GGML_UNARY_OP_GELU: {
                    if (op->view_src) return ggml_allspark_supports_unary_inplace(op);
                    ggml_allspark_unary_plan plan;
                    return ggml_allspark_prepare_unary(op, plan);
                }
                case GGML_UNARY_OP_STEP:
                    return ggml_allspark_supports_step(op);
                case GGML_UNARY_OP_EXP:
                case GGML_UNARY_OP_ABS:
                case GGML_UNARY_OP_SGN:
                case GGML_UNARY_OP_NEG: {
                    if (!op->view_src) {
                        ggml_allspark_unary_plan plan;
                        return ggml_allspark_prepare_unary(op, plan);
                    }
                    const ggml_tensor * src = op->src[0];
                    if (!src || op->src[1] || op->type != src->type ||
                        (op->type != GGML_TYPE_F32 && op->type != GGML_TYPE_F16 && op->type != GGML_TYPE_BF16) ||
                        !ggml_are_same_shape(op, src) || !ggml_are_same_stride(op, src)) {
                        return false;
                    }
                    const size_t unit = ggml_type_size(op->type);
                    for (int axis = 0; axis < GGML_MAX_DIMS; ++axis) {
                        if (op->ne[axis] <= 0 || op->nb[axis] % unit || op->nb[axis] / unit > INT64_MAX) {
                            return false;
                        }
                    }
                    return true;
                }
                case GGML_UNARY_OP_TANH:
                case GGML_UNARY_OP_ELU:
                case GGML_UNARY_OP_GELU_ERF:
                case GGML_UNARY_OP_FLOOR:
                case GGML_UNARY_OP_HARDSWISH:
                    return ggml_allspark_supports_cos(op);
                case GGML_UNARY_OP_ROUND: {
                    size_t span;
                    return ggml_allspark_supports_cos(op) && op->src[0]->nb[0] == ggml_type_size(op->type) &&
                           (!op->view_src || ggml_are_same_stride(op, op->src[0])) &&
                           ggml_allspark_storage_layout(op->src[0], op->view_src != nullptr, span);
                }
                case GGML_UNARY_OP_RELU:
                case GGML_UNARY_OP_HARDSIGMOID:
                case GGML_UNARY_OP_CEIL:
                case GGML_UNARY_OP_TRUNC:
                case GGML_UNARY_OP_EXPM1:
                    return ggml_allspark_supports_single(op);
                default:
                    break;
            }
            {
                ggml_allspark_unary_plan plan;
                return ggml_allspark_prepare_unary(op, plan);
            }
        case GGML_OP_LOG:
        case GGML_OP_CLAMP: {
            ggml_allspark_unary_plan plan;
            return ggml_allspark_prepare_unary(op, plan);
        }
        case GGML_OP_ADD_REL_POS:
            return ggml_allspark_supports_add_rel_pos(op);
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV: {
            ggml_allspark_binary_plan plan;
            return ggml_allspark_prepare_binary(op, plan);
        }

        default:
            return false;
    }
}

/**
 * @brief Checks whether a buffer type is supported by an AllSpark device.
 *
 * @param dev The registered device.
 * @param buft The buffer type to query.
 * @return True if the buffer type belongs to this device, false otherwise.
 */
static bool ggml_backend_allspark_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    return buft == ggml_backend_allspark_device_get_buffer_type(dev);
}

static const ggml_backend_device_i ggml_backend_allspark_device_interface = {
    /* .get_name             = */ ggml_backend_allspark_device_get_name,
    /* .get_description      = */ ggml_backend_allspark_device_get_description,
    /* .get_memory           = */ ggml_backend_allspark_device_get_memory,
    /* .get_type             = */ ggml_backend_allspark_device_get_type,
    /* .get_props            = */ ggml_backend_allspark_device_get_props,
    /* .init_backend         = */ ggml_backend_allspark_device_init,
    /* .get_buffer_type      = */ ggml_backend_allspark_device_get_buffer_type,
    /* .get_host_buffer_type = */ nullptr,
    /* .buffer_from_host_ptr = */ nullptr,
    /* .supports_op          = */ ggml_backend_allspark_device_supports_op,
    /* .supports_buft        = */ ggml_backend_allspark_device_supports_buft,
    /* .offload_op           = */ nullptr,
    /* .event_new            = */ nullptr,
    /* .event_free           = */ nullptr,
    /* .event_synchronize    = */ nullptr,
};

// backend registry

/**
 * @brief Owns the device contexts and devices exposed by the AllSpark registry.
 */
struct ggml_backend_allspark_reg_context {
    std::vector<std::unique_ptr<ggml_backend_allspark_device_context>> device_contexts;
    std::vector<std::unique_ptr<ggml_backend_device>> devices;
};

/**
 * @brief Retrieves the name of the AllSpark backend registry.
 *
 * @param reg The AllSpark registry.
 * @return The registry name.
 */
static const char * ggml_backend_allspark_reg_get_name(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    return "AllSpark";
}

/**
 * @brief Retrieves the number of devices registered by AllSpark.
 *
 * @param reg The AllSpark registry.
 * @return The number of registered devices.
 */
static size_t ggml_backend_allspark_reg_get_device_count(ggml_backend_reg_t reg) {
    auto * ctx = (ggml_backend_allspark_reg_context *) reg->context;
    return ctx->devices.size();
}

/**
 * @brief Retrieves a registered AllSpark device by index.
 *
 * @param reg The AllSpark registry.
 * @param index The zero-based device index, which must be in range.
 * @return The registered device.
 */
static ggml_backend_dev_t ggml_backend_allspark_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    auto * ctx = (ggml_backend_allspark_reg_context *) reg->context;
    GGML_ASSERT(index < ctx->devices.size());
    return ctx->devices[index].get();
}

static const ggml_backend_reg_i ggml_backend_allspark_reg_interface = {
    /* .get_name         = */ ggml_backend_allspark_reg_get_name,
    /* .get_device_count = */ ggml_backend_allspark_reg_get_device_count,
    /* .get_device       = */ ggml_backend_allspark_reg_get_device,
    /* .get_proc_address = */ nullptr,
};

/**
 * @brief Initializes and retrieves the shared AllSpark backend registry.
 *
 * Enumerates runtime devices only once and creates stable device and
 * buffer-type objects owned by the registry. Both the public and generic
 * backend entry points use these same objects.
 *
 * @return The shared registry, or nullptr if registry initialization fails.
 */
ggml_backend_reg_t ggml_backend_allspark_reg(void) {
    static ggml_backend_reg_t reg = []() -> ggml_backend_reg_t {
        try {
            auto ctx = std::make_unique<ggml_backend_allspark_reg_context>();
            auto reg = std::make_unique<ggml_backend_reg>(ggml_backend_reg{
                /* .api_version = */ GGML_BACKEND_API_VERSION,
                /* .iface       = */ ggml_backend_allspark_reg_interface,
                /* .context     = */ ctx.get(),
            });
            int count = 0;
            const rtError_t status = rtGetDeviceCount(&count);
            if (ggml_allspark_check(status, "rtGetDeviceCount", -1) && count >= 0) {
                for (int i = 0; i < count; i++) {
                    auto dev_ctx = std::make_unique<ggml_backend_allspark_device_context>();
                    dev_ctx->device      = i;
                    dev_ctx->name        = "allspark:" + std::to_string(i);
                    dev_ctx->description = "AllSpark GX815P device " + std::to_string(i);
                    auto dev = std::make_unique<ggml_backend_device>(ggml_backend_device{
                        /* .iface   = */ ggml_backend_allspark_device_interface,
                        /* .reg     = */ reg.get(),
                        /* .context = */ dev_ctx.get(),
                    });
                    dev_ctx->buffer_type = ggml_backend_buffer_type{
                        /* .iface   = */ ggml_backend_allspark_buffer_type_interface,
                        /* .device  = */ dev.get(),
                        /* .context = */ dev_ctx.get(),
                    };
                    ctx->device_contexts.push_back(std::move(dev_ctx));
                    ctx->devices.push_back(std::move(dev));
                }
            } else if (status == rtSuccess) {
                GGML_LOG_ERROR("AllSpark: invalid device count %d\n", count);
            }
            ctx.release();
            return reg.release();
        } catch (const std::exception & e) {
            GGML_LOG_ERROR("AllSpark: failed to create registry: %s\n", e.what());
            return nullptr;
        }
    }();
    return reg;
}

// public backend API

/**
 * @brief Resolves a device index through the shared AllSpark registry.
 *
 * Checks the registry and index before calling the generic device accessor.
 *
 * @param device The zero-based device index.
 * @return The registered device, or nullptr for an invalid or unavailable
 * index.
 */
static ggml_backend_dev_t ggml_backend_allspark_get_device(int device) {
    ggml_backend_reg_t reg = ggml_backend_allspark_reg();
    if (!reg || device < 0 || (size_t) device >= ggml_backend_reg_dev_count(reg)) {
        return nullptr;
    }
    return ggml_backend_reg_dev_get(reg, device);
}

/**
 * @brief Initializes an AllSpark backend with default parameters.
 *
 * Resolves the registered device and delegates to the generic device
 * initialization callback, which owns the stream and context creation path.
 *
 * @param device The zero-based device index.
 * @return The initialized backend, or nullptr on failure.
 */
ggml_backend_t ggml_backend_allspark_init(int device) {
    ggml_backend_dev_t dev = ggml_backend_allspark_get_device(device);
    if (!dev) {
        GGML_LOG_ERROR("%s: invalid or unavailable device %d\n", __func__, device);
        return nullptr;
    }
    return ggml_backend_dev_init(dev, nullptr);
}

/**
 * @brief Retrieves a device buffer type from the shared registry.
 *
 * @param device The zero-based device index.
 * @return The device buffer type, or nullptr for an invalid or unavailable
 * device.
 */
ggml_backend_buffer_type_t ggml_backend_allspark_buffer_type(int device) {
    ggml_backend_dev_t dev = ggml_backend_allspark_get_device(device);
    return dev ? ggml_backend_dev_buffer_type(dev) : nullptr;
}

/**
 * @brief Retrieves the number of available AllSpark devices.
 *
 * @return The registered device count, or zero if the registry is unavailable.
 */
int ggml_backend_allspark_get_device_count(void) {
    ggml_backend_reg_t reg = ggml_backend_allspark_reg();
    return reg ? (int) ggml_backend_reg_dev_count(reg) : 0;
}

/**
 * @brief Copies the device description into a caller-owned buffer.
 *
 * A nonzero capacity guarantees a null-terminated string. An invalid device
 * returns an empty string. A zero capacity performs no write.
 *
 * @param device The zero-based device index.
 * @param description The destination buffer, required if description_size is
 * nonzero.
 * @param description_size The buffer capacity in bytes.
 */
void ggml_backend_allspark_get_device_description(int device, char * description, size_t description_size) {
    if (description_size == 0) {
        return;
    }
    GGML_ASSERT(description);
    ggml_backend_dev_t dev = ggml_backend_allspark_get_device(device);
    snprintf(description, description_size, "%s", dev ? ggml_backend_dev_description(dev) : "");
}

/**
 * @brief Queries the free and total device memory in bytes.
 *
 * Resolves the registered device and delegates to its memory callback. Both
 * output sizes are zero if the device is unavailable or the query fails.
 *
 * @param device The zero-based device index.
 * @param free Pointer to the free memory size.
 * @param total Pointer to the total memory size.
 *
 * @pre Both output pointers are valid.
 */
void ggml_backend_allspark_get_device_memory(int device, size_t * free, size_t * total) {
    GGML_ASSERT(free && total);
    ggml_backend_dev_t dev = ggml_backend_allspark_get_device(device);
    if (!dev) {
        *free = *total = 0;
        return;
    }
    ggml_backend_dev_memory(dev, free, total);
}
