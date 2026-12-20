#include "models/deepseek41/placement.hpp"

#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/system.hpp"

#include <algorithm>
#include <cstring>
#include <numeric>
#include <random>

using namespace basalt;
using namespace basalt::models::deepseek41;

#define CHECK(c) do { if (!(c)) { log::error("placement", "failed line %d: %s", __LINE__, #c); return 1; } } while (0)

int main() {
    const std::string root = platform::temp_dir() + "/ds41-placement-" + std::to_string(platform::process_id());
    CHECK(platform::make_dirs(root));
    const std::string digest(64, 'a'), other(64, 'b');
    const std::string heat = root + "/model.heat";
    platform::remove_file(heat);
    constexpr int layers = 40, experts = 384, used = 6;
    std::vector<int32_t> order(layers * experts);
    std::mt19937 rng(41);
    for (int l = 0; l < layers; ++l) {
        auto begin = order.begin() + l * experts;
        std::iota(begin, begin + experts, 0);
        std::shuffle(begin, begin + experts, rng);
    }
    const auto prior = order;
    // Small samples accumulate across restarts. Ties retain the previous order within the layer.
    const int32_t ids[] = {4, 17, 22, 80, 128, 383};
    for (int i = 0; i < 2; ++i) {
        RoutingHistory a;
        a.open(heat, digest, layers, experts, used, order);
        CHECK(order == prior);
        for (int t = 0; t < 512; ++t) a.count(17, ids, used);
        a.save(true);
    }
    auto expected = prior;
    auto first = expected.begin() + 17 * experts;
    std::stable_partition(first, first + experts, [&](int e) {
        return std::find(ids, ids + used, e) != ids + used;
    });
    RoutingHistory b, c;
    b.open(heat, other, layers, experts, used, order);
    CHECK(order == prior);
    c.open(heat, digest, layers, experts, used, order);
    CHECK(order == expected);
    // A corrupted snapshot cannot move an expert.
    const int bad = platform::open_write_utf8(heat);
    CHECK(bad >= 0 && platform::pwrite_all(bad, ids, sizeof(ids), 0));
    platform::close_fd(bad);
    order = prior;
    RoutingHistory missing;
    missing.open(heat, digest, layers, experts, used, order);
    CHECK(order == prior);
    CHECK(platform::remove_file(heat));

    const std::string source = root + "/source";
    std::vector<uint8_t> bytes(131072);
    for (auto& x : bytes) x = (uint8_t) rng();
    const int out = platform::open_write_utf8(source);
    CHECK(out >= 0 && platform::pwrite_all(out, bytes.data(), bytes.size(), 0));
    platform::close_fd(out);
    const int fd = platform::open_fd_utf8(source);
    CHECK(fd >= 0);
    constexpr size_t base = 781;
    std::vector<SpillCache::Blob> blobs = {{0, 128, false}, {128, 30000, true}, {30128, 32768, true}};
    const std::string dir = root + "/ds41-" + digest;
    SpillCache cache;
    cache.open(root, digest, fd, base, blobs);
    CHECK(!cache.get(0));
    alignas(4096) uint8_t copy[32768];
    CHECK(!cache.read(0, 0, copy));
    for (int i : {1, 2}) {
        CHECK(cache.get(i) && cache.get(i)->size() == blobs[i].bytes);
        CHECK(!std::memcmp(cache.get(i)->data(), bytes.data() + base + blobs[i].offset, blobs[i].bytes));
        CHECK(cache.read(i, blobs[i].offset, copy));
        CHECK(!std::memcmp(copy, bytes.data() + base + blobs[i].offset, blobs[i].bytes));
    }
    // Reopen without a source descriptor. Only the matching model's completed files can satisfy reads.
    cache.open(root, digest, -1, base, blobs);
    CHECK(cache.get(1) && cache.get(2));
    {
        ExpertReadAhead reader;
        CHECK(!reader.submit(nullptr, 0));
        const auto* file = cache.get(2);
        reader.submit(file->data(), file->size());
    }
    CHECK(!std::memcmp(cache.get(2)->data(), bytes.data() + base + blobs[2].offset, blobs[2].bytes));
    cache.open(root, other, -1, base, blobs);
    CHECK(!cache.get(1) && !cache.get(2));
    const int short_fd = platform::open_write_utf8(dir + "/128-30000.expert");
    CHECK(short_fd >= 0);
    platform::close_fd(short_fd);
    cache.open(root, digest, -1, base, blobs);
    CHECK(!cache.get(1) && cache.get(2));
    blobs[0].spilled = true;
    blobs[2].spilled = false;
    cache.open(root, digest, fd, base, blobs);
    CHECK(cache.get(0) && cache.get(1) && !cache.get(2));
    CHECK(!std::memcmp(cache.get(1)->data(), bytes.data() + base + 128, 30000));
    platform::close_fd(fd);
    CHECK(platform::remove_file(source));
    for (auto& blob : blobs) blob.spilled = false;
    cache.open(root, digest, -1, base, blobs);
    CHECK(platform::remove_file(dir));
    CHECK(platform::remove_file(root + "/ds41-" + other));
    CHECK(platform::remove_file(root));
    return 0;
}
