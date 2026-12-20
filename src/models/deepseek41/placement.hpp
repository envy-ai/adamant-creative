// Host-side routing history and file-backed expert placement.
#pragma once

#include "basalt/platform/mapped_file.hpp"

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace basalt::models::deepseek41 {

// The mapped ranges outlive this worker. A busy worker drops new predictions.
class ExpertReadAhead {
public:
    ExpertReadAhead();
    ~ExpertReadAhead();
    bool submit(const uint8_t* data, uint64_t bytes);

private:
    std::mutex mutex_;
    std::condition_variable ready_;
    const uint8_t* data_ = nullptr;
    uint64_t bytes_ = 0;
    bool stop_ = false;
    std::thread worker_;
};

// Indexed by layer and expert, independent of the slots occupied during generation.
class SpillCache {
public:
    struct Blob {
        uint64_t offset, bytes;  ///< relative to the pack's expert section
        bool spilled;
    };
    void open(const std::string& root, const std::string& digest, int source, uint64_t base,
              const std::vector<Blob>& blobs);
    bool read(size_t i, uint64_t offset, uint8_t* dst) const;
    const platform::MappedFile* get(size_t i) const {
        return i < files_.size() && files_[i] ? &files_[i] : nullptr;
    }

private:
    std::string path(uint64_t offset, uint64_t bytes) const;
    std::string dir_;
    std::vector<platform::MappedFile> files_;
};

class RoutingHistory {
public:
    // Adjust each layer's initial order only at load. Count selections before grouping token rows.
    void open(const std::string& path, const std::string& digest, int layers, int experts, int used,
              std::vector<int32_t>& rank);
    void count(int layer, const int32_t* ids, int n) {
        if (counts_.empty()) return;
        auto* row = counts_.data() + (size_t) layer * experts_;
        for (int i = 0; i < n; ++i) ++row[ids[i]];
        dirty_ = true;
    }
    void save(bool final);

private:
    int experts_ = 0;
    bool dirty_ = false;
    std::string path_, header_;
    std::vector<uint64_t> counts_;
    std::chrono::steady_clock::time_point saved_;
};

}  // namespace basalt::models::deepseek41
