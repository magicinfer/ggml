#pragma once

#include <cstddef>
#include <memory>

// Keep the Runtime block provider and its headers private to one translation unit.
struct ggml_allspark_vmm_provider {
    enum result {
        VMM_APPENDED,
        VMM_UNAVAILABLE,
        VMM_UNCERTAIN,
    };

    virtual ~ggml_allspark_vmm_provider() = default;

    /** @brief Reserves and verifies a single segment on the owning stream. */
    virtual void * reserve(size_t bytes, void * stream) = 0;

    /** @brief Retains one physical block before attempting to append it. */
    virtual result append() = 0;

    /** @brief Destroys the segment group before returning any physical blocks. */
    virtual bool release() = 0;
};

/**
 * @brief Creates the optional Runtime provider for the current device.
 * @return Null when the build or cluster configuration is unsupported.
 */
std::unique_ptr<ggml_allspark_vmm_provider> ggml_allspark_vmm_create();
