#pragma once

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <fstream>
#include <sstream>
#include <string>

namespace ggml_allspark {

struct memory_info {
    size_t free = 0;
    size_t total = 0;

    void constrain(size_t limit, size_t used) {
        total = std::min(total, limit);
        free = std::min(free, used < limit ? limit - used : 0);
    }
};

inline memory_info host_memory(std::istream & input) {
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
inline void constrain_cgroup(memory_info & info, const std::string & root, std::string path, bool v2) {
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

inline memory_info sim_memory(size_t allocated, size_t device_limit, const char * limit_mib) {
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
