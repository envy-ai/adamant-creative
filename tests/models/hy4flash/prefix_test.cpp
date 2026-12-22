#include "basalt/core/conversation_cache.hpp"

#include <cstdint>
#include <cstdio>
#include <vector>

using basalt::core::ConversationImageKey;
using basalt::core::conversation_live_prefix;

int main() {
    int failures = 0;
    auto check = [&](const char* name, const std::vector<int32_t>& live,
                     const std::vector<ConversationImageKey>& live_images,
                     const std::vector<int32_t>& prompt,
                     const std::vector<ConversationImageKey>& prompt_images, int64_t expected) {
        const int64_t got = conversation_live_prefix(live, live_images, prompt, prompt_images);
        if (got != expected) {
            std::printf("%s: got %lld, expected %lld\n", name, (long long)got, (long long)expected);
            ++failures;
        }
    };
    const std::vector<int32_t> ids = {1, 2, 9, 9, 3, 4, 9, 9, 5, 6};
    const std::vector<ConversationImageKey> both = {{2, 101}, {6, 202}};
    check("empty", {}, {}, {}, {}, 0);
    check("single token", {1}, {}, {1}, {}, 0);
    check("identical text leaves final token", {1, 2, 3}, {}, {1, 2, 3}, {}, 2);
    check("live shorter", {1, 2}, {}, {1, 2, 3, 4}, {}, 2);
    check("token divergence", {1, 2, 3, 4}, {}, {1, 2, 5, 4}, {}, 2);
    check("identical images", ids, both, ids, both, 9);
    check("first image changed", ids, both, ids, {{2, 999}, {6, 202}}, 2);
    check("second image changed", ids, both, ids, {{2, 101}, {6, 999}}, 6);
    check("image removed", ids, both, ids, {{2, 101}}, 6);
    check("image added", ids, {{2, 101}}, ids, both, 6);
    check("image moved", ids, both, ids, {{3, 101}, {6, 202}}, 2);
    check("divergence before image", {1, 7, 9, 9, 3, 4, 9, 9, 5, 6}, both, ids, both, 1);
    check("prompt ends before later image", ids, both, {1, 2, 9, 9, 3, 4}, {{2, 101}}, 5);
    std::printf(failures ? "FAILED\n" : "all ok\n");
    return failures ? 1 : 0;
}
