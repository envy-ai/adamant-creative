#include "models/mistral5/placement.hpp"

int main() {
    using namespace basalt::models::mistral5;
    if (!fits_larger_chunk(100, 20, 30, 10, 8) || fits_larger_chunk(100, 20, 31, 10, 8) ||
        !fits_larger_chunk(100, 20, 50, 10, 4) || fits_larger_chunk(10, 20, 30, 10, 4)) return 1;
    LayerUsage layer;
    const int32_t ids[]{0, 1, 2, 1, 3, 2, 2, 1};
    if (!layer.observe(ids, 8, 4, 2) || layer.hottest(4) != std::vector<int>({1, 2, 0, 3})) return 2;
    auto held = [](int e) { return e == 0 || e == 1; };
    if (layer.promotion(4, held).in != -1) return 3;
    const int32_t window[]{2, 0};
    if (!layer.observe(window, 2, 4, 2) || layer.promotion(4, held).in != -1) return 4;
    for (int t = 0; t < 8; ++t)
        if (!layer.observe(window, 2, 4, 2)) return 5;
    const auto move = layer.promotion(4, held);
    if (move.in != 2 || move.out != 1) return 6;
    if (layer.observe(ids, 8, 3, 2) || layer.observe(ids, 7, 4, 2)) return 7;
    return 0;
}
