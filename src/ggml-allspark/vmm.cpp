#include "common.h"

#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <cstring>
#include <mutex>

#ifndef GGML_ALLSPARK_USE_VMM
std::unique_ptr<ggml_allspark_vmm_provider> ggml_allspark_vmm_create() {
    return nullptr;
}
#endif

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
 * @brief Matches only F32 MmOp layouts validated with strided output.
 * @return True when this task can consume VA-backed workspace.
 */
bool ggml_allspark_inflight_op::supports_vmm() const {
    using namespace allspark::aclib;
    if (!std::holds_alternative<std::unique_ptr<MmOp>>(op) || inputs.size() != 2 || outputs.size() != 1) {
        return false;
    }
    const auto matrix = [](const std::shared_ptr<Tensor> & t, int64_t rows, int64_t cols, int64_t stride) {
        return t && t->dtype == DataType::kFloat32 && !t->offset && t->shape.size() == 2 &&
               t->shape[0] == rows && t->shape[1] == cols && t->strides.size() == 2 &&
               t->strides[0] == stride && t->strides[1] == 1;
    };
    const auto matches = [&](int64_t m, int64_t n) {
        return matrix(inputs[0], m, 32, 32) && matrix(inputs[1], 32, n, n) && matrix(outputs[0], m, n, n + 8);
    };
    return matches(128, 128) || matches(1024, 768);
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
