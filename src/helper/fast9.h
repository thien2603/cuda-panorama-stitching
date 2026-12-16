#pragma once
#include <cstdint>

namespace helper {

#ifdef __CUDACC__
__host__ __device__
#endif
inline bool fast9(const uint8_t* p, int w, int threshold) {
    // Caller guarantees a 3-pixel margin. Any arc of nine contains at
    // least two cardinal samples of the same polarity, sometimes only two.
    const int high = *p + threshold, low = *p - threshold;
    const int a = p[-3*w], b = p[3], c = p[3*w], d = p[-3];
    if ((a > high) + (b > high) + (c > high) + (d > high) < 2 &&
        (a < low)  + (b < low)  + (c < low)  + (d < low)  < 2) return false;

    const int dx[] = {0,1,2,3,3,3,2,1,0,-1,-2,-3,-3,-3,-2,-1};
    const int dy[] = {-3,-3,-2,-1,0,1,2,3,3,3,2,1,0,-1,-2,-3};
    unsigned bright = 0, dark = 0;
#ifdef __CUDACC__
    #pragma unroll
#endif
    for (int i = 0; i < 16; ++i) {
        const int v = p[dy[i]*w + dx[i]];
        if (v > high) bright |= 1u << i;
        if (v < low) dark |= 1u << i;
    }
    // Duplicate the circle to include arcs crossing sample 15 -> 0.
    // Successive intersections find runs of length 2, 4, 8 and 9.
    bright |= bright << 16;
    dark |= dark << 16;
    bright &= bright >> 1; dark &= dark >> 1;
    bright &= bright >> 2; dark &= dark >> 2;
    bright &= bright >> 4; dark &= dark >> 4;
    return ((bright & (bright >> 1)) | (dark & (dark >> 1))) != 0;
}

}  // namespace helper
