#include "vmm.h"

#include <internal/include/art/blockPool.h>

static_assert(BLOCK_SIZE == 2 * 1024 * 1024, "AllSpark VMM requires 2 MiB physical blocks");

namespace {

struct runtime_provider final : ggml_allspark_vmm_provider {
    BlockPoolMngr * pool;
    rtVASegmentGroup_t group = nullptr;
    std::list<Block *> blocks;
    void * base = nullptr;

    explicit runtime_provider(BlockPoolMngr * pool) : pool(pool) {}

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

/**
 * @brief Restricts physical allocation to the validated cluster group.
 * @return The Runtime adapter, or null if group zero cannot be confirmed.
 */
std::unique_ptr<ggml_allspark_vmm_provider> ggml_allspark_vmm_create() {
    rtContext_t context = nullptr;
    int cluster = -1;
    if (rtCtxGetCurrent(&context) != rtSuccess || !context ||
        rtCtxGetClusterGroupId(context, &cluster) != rtSuccess || cluster != 0) {
        return nullptr;
    }
    auto * pool = GetBlockPoolMngr();
    return pool ? std::make_unique<runtime_provider>(pool) : nullptr;
}
