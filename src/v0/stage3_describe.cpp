/**
 * @file v0/stage3_describe.cpp
 * @brief V0 Stage 3 (CPU): 256-bit rotated BRIEF binary descriptor extraction [R7, R8].
 */

#include "internal.h"

#include <cmath>

namespace v0 {

void compute_descriptors(
    const std::vector<PyramidLevel>& pyr,
    const std::vector<Keypoint>& kps,
    const int8_t pattern[256][4],
    std::vector<Descriptor256>& out_desc) {
    out_desc.resize(kps.size());
    for (size_t i = 0; i < kps.size(); ++i) {
        const Keypoint& kp = kps[i];
        const PyramidLevel& lvl = pyr[kp.level];
        const uint8_t* img = lvl.smooth.data();
        const int w = lvl.w;
        const int h = lvl.h;

        const float ca = static_cast<float>(std::cos(static_cast<double>(kp.angle)));
        const float sa = static_cast<float>(std::sin(static_cast<double>(kp.angle)));
        const float cx = kp.lx;
        const float cy = kp.ly;

        Descriptor256& d = out_desc[i];
        for (int word = 0; word < 8; ++word) {
            uint32_t bits = 0u;
            const int base = word * 32;
            for (int bit = 0; bit < 32; ++bit) {
                const int8_t* p = pattern[base + bit];
                int rx1 = static_cast<int>(std::lround(cx + ca * p[0] - sa * p[1]));
                int ry1 = static_cast<int>(std::lround(cy + sa * p[0] + ca * p[1]));
                int rx2 = static_cast<int>(std::lround(cx + ca * p[2] - sa * p[3]));
                int ry2 = static_cast<int>(std::lround(cy + sa * p[2] + ca * p[3]));

                rx1 = clamp_val(rx1, 0, w - 1);
                ry1 = clamp_val(ry1, 0, h - 1);
                rx2 = clamp_val(rx2, 0, w - 1);
                ry2 = clamp_val(ry2, 0, h - 1);

                const uint8_t v1 = img[ry1 * w + rx1];
                const uint8_t v2 = img[ry2 * w + rx2];
                if (v1 < v2) {
                    bits |= (1u << bit);
                }
            }
            d.words[word] = bits;
        }
    }
}

}  // namespace v0
