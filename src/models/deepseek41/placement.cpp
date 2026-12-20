#include "models/deepseek41/placement.hpp"

#include "basalt/core/conversation_store.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/platform/system.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <numeric>
#include <thread>

namespace basalt::models::deepseek41 {
namespace {

// Publish a complete file so an interrupted write never replaces usable data.
bool publish(const std::string& path, const void* data, size_t bytes) {
    const std::string tmp = path + ".tmp." + std::to_string(platform::process_id());
    const int fd = platform::open_write_utf8(tmp);
    if (fd < 0) return false;
    const bool ok = platform::pwrite_all(fd, data, bytes, 0) && platform::sync_fd(fd);
    platform::close_fd(fd);
    if (ok && platform::rename_replace(tmp, path)) return true;
    platform::remove_file(tmp);
    return false;
}

}  // namespace

ExpertReadAhead::ExpertReadAhead() : worker_([this] {
    std::unique_lock<std::mutex> lock(mutex_);
    for (;;) {
        ready_.wait(lock, [&] { return stop_ || data_; });
        if (stop_) return;
        const uint8_t* data = data_;
        const uint64_t bytes = bytes_;
        lock.unlock();
        platform::advise_willneed(data, bytes);
        lock.lock();
        data_ = nullptr;
    }
}) {}

ExpertReadAhead::~ExpertReadAhead() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_ = true;
    }
    ready_.notify_one();
    worker_.join();
}

bool ExpertReadAhead::submit(const uint8_t* data, uint64_t bytes) {
    std::unique_lock<std::mutex> lock(mutex_, std::try_to_lock);
    if (!lock || data_ || !data || !bytes) return false;
    data_ = data;
    bytes_ = bytes;
    ready_.notify_one();
    return true;
}

std::string SpillCache::path(uint64_t offset, uint64_t bytes) const {
    return dir_ + "/" + std::to_string(offset) + "-" + std::to_string(bytes) + ".expert";
}

bool SpillCache::read(size_t i, uint64_t offset, uint8_t* dst) const {
    const auto* file = get(i);
    if (!file) return false;
    // Stream whole blobs into staging without displacing the pages used for decode.
    const int fd = platform::open_unbuffered(path(offset, file->size()));
    if (fd >= 0) {
        const bool ok = platform::pread_all(fd, dst, file->size(), 0);
        platform::close_fd(fd);
        if (ok) return true;
    }
    std::memcpy(dst, file->data(), file->size());
    return true;
}

void SpillCache::open(const std::string& root, const std::string& digest, int source, uint64_t base,
                      const std::vector<Blob>& blobs) {
    files_.clear();
    if (root.empty() || digest.empty() || digest.find_first_not_of('0') == std::string::npos) return;
    dir_ = root + "/ds41-" + digest;
    if (!platform::make_dirs(dir_)) {
        log::warn("basalt deepseek41", "cannot create spill cache %s", dir_.c_str());
        return;
    }
    files_.resize(blobs.size());
    auto attach = [&](size_t i) {
        auto mf = platform::MappedFile::open_ro(path(blobs[i].offset, blobs[i].bytes), nullptr);
        if (!mf || mf->size() != blobs[i].bytes) return false;
        files_[i] = std::move(*mf);
        return true;
    };
    // A new ranking changes only the files crossing the residency boundary.
    std::vector<size_t> missing;
    size_t reused = 0;
    for (size_t i = 0; i < blobs.size(); ++i) {
        const Blob& b = blobs[i];
        if (!b.spilled) {
            uint64_t size;
            const auto name = path(b.offset, b.bytes);
            if (platform::file_size(name, size) && size == b.bytes) platform::remove_file(name);
        } else if (attach(i)) {
            ++reused;
        } else {
            missing.push_back(i);
        }
    }
    // Keep a little free space for temporary files. Uncached experts still read from the pack.
    const uint64_t free = platform::disk_free_bytes(dir_);
    uint64_t budget = source < 0 ? 0 : free - std::min<uint64_t>(free, 1ull << 30);
    size_t fit = 0;
    for (size_t i : missing) {
        if (blobs[i].bytes > budget) break;
        budget -= blobs[i].bytes;
        ++fit;
    }
    if (fit) log::info("basalt deepseek41", "building spill cache for %zu experts", fit);
    std::atomic<size_t> next{0}, written{0};
    auto worker = [&] {
        std::vector<uint8_t> buffer;
        for (size_t j; (j = next.fetch_add(1)) < fit;) {
            const size_t i = missing[j];
            const Blob& b = blobs[i];
            buffer.resize(b.bytes);
            if (platform::pread_all(source, buffer.data(), b.bytes, base + b.offset) &&
                publish(path(b.offset, b.bytes), buffer.data(), buffer.size()) && attach(i)) ++written;
        }
    };
    {
        std::vector<std::jthread> writers;
        for (size_t i = 0; i < std::min<size_t>(4, fit); ++i) writers.emplace_back(worker);
    }
    log::info("basalt deepseek41", "spill cache: %zu reused, %zu added, %zu from pack",
              reused, written.load(), missing.size() - written.load());
}

void RoutingHistory::open(const std::string& path, const std::string& digest, int layers, int experts,
                          int used, std::vector<int32_t>& rank) {
    path_ = path;
    experts_ = experts;
    counts_.assign((size_t) layers * experts, 0);
    header_ = "DS41HEAT1 " + digest + " " + std::to_string(layers) + " " + std::to_string(experts) + "\n";
    saved_ = std::chrono::steady_clock::now();
    uint64_t bytes = 0;
    const size_t n = counts_.size() * sizeof(uint64_t);
    if (!platform::file_size(path_, bytes) || bytes != header_.size() + n + sizeof(uint64_t)) return;
    auto file = platform::MappedFile::open_ro(path_, nullptr);
    if (!file || file->size() != bytes ||
        std::memcmp(file->data(), header_.data(), header_.size()) != 0) return;
    const uint8_t* payload = file->data() + header_.size();
    const uint64_t hash = core::conversation_store_hash(payload, n, 0);
    if (std::memcmp(payload + n, &hash, sizeof(hash)) != 0) return;
    std::memcpy(counts_.data(), payload, n);

    // Keep the shipped order for small samples, and as the tie breaker thereafter.
    if (rank.empty()) {
        rank.resize(counts_.size());
        for (int l = 0; l < layers; ++l) std::iota(rank.begin() + l * experts, rank.begin() + (l + 1) * experts, 0);
    }
    int changed = 0;
    for (int l = 0; l < layers; ++l) {
        const auto* row = counts_.data() + (size_t) l * experts;
        if (std::accumulate(row, row + experts, uint64_t{0}) < 1024ull * used) continue;
        auto first = rank.begin() + l * experts;
        std::stable_sort(first, first + experts, [row](int a, int b) { return row[a] > row[b]; });
        ++changed;
    }
    if (changed) log::info("basalt deepseek41", "learned expert order for %d layers", changed);
}

void RoutingHistory::save(bool final) {
    if (!dirty_ || (!final && std::chrono::steady_clock::now() - saved_ < std::chrono::minutes(10))) return;
    const size_t n = counts_.size() * sizeof(uint64_t);
    const uint64_t hash = core::conversation_store_hash(counts_.data(), n, 0);
    std::vector<uint8_t> data(header_.size() + n + sizeof(hash));
    std::memcpy(data.data(), header_.data(), header_.size());
    std::memcpy(data.data() + header_.size(), counts_.data(), n);
    std::memcpy(data.data() + header_.size() + n, &hash, sizeof(hash));
    if (!publish(path_, data.data(), data.size()))
        log::warn("basalt deepseek41", "cannot save expert counts to %s", path_.c_str());
    dirty_ = false;
    saved_ = std::chrono::steady_clock::now();
}

}  // namespace basalt::models::deepseek41
