#pragma once

#include "basalt/core/conversation_store.hpp"
#include "basalt/core/model_format.hpp"
#include "basalt/platform/file.hpp"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace basalt::models::qwen4exp {

// The pack header includes the section digests. Adapters are hashed in full.
inline bool profile_digest(const std::string& path, bool pack, uint64_t& digest) {
    uint64_t size = 0;
    if (!platform::file_size(path, size) || size == 0 || (pack && size < core::kHeaderBytes)) return false;
    const uint64_t bytes = pack ? core::kHeaderBytes : size;
    std::vector<uint8_t> buf((size_t) std::min<uint64_t>(bytes, 1u << 20));
    const int fd = platform::open_fd_utf8(path);
    if (fd < 0) return false;
    digest = size;
    uint64_t off = 0;
    while (off < bytes) {
        const size_t n = (size_t) std::min<uint64_t>(bytes - off, buf.size());
        if (!platform::pread_all(fd, buf.data(), n, off)) break;
        digest = core::conversation_store_hash(buf.data(), n, digest);
        off += n;
    }
    platform::close_fd(fd);
    return off == bytes;
}

inline std::string profile_suffix(uint64_t pack, uint64_t adapter, float scale, bool merged, uint64_t budget) {
    const uint64_t key[] = {pack, adapter, std::bit_cast<uint32_t>(scale), merged, budget};
    return "." + std::to_string(core::conversation_store_hash(key, sizeof key, 1)) + ".prof";
}

}  // namespace basalt::models::qwen4exp
