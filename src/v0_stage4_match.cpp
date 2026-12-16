/**
 * @file v0_stage4_match.cpp
 * @brief V0 Stage 4 (CPU): Brute-force 256-bit Hamming matching [R7] + Lowe's ratio test [R9].
 */

#include "v0_internal.h"

namespace v0 {
namespace {

inline int popcount32(uint32_t v) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_popcount(v);
#else
    // Brian Kernighan's bit-clearing loop (clears lowest set bit per iteration)
    int count = 0;
    while (v != 0u) {
        v &= (v - 1u);
        ++count;
    }
    return count;
#endif
}

inline int hamming_256(const Descriptor256& a, const Descriptor256& b) {
    int dist = 0;
    for (int w = 0; w < 8; ++w) {
        dist += popcount32(a.words[w] ^ b.words[w]);
    }
    return dist;
}

}  // namespace

void match_descriptors(
    const std::vector<Descriptor256>& desc_a,
    const std::vector<Descriptor256>& desc_b,
    const StitchConfig& cfg,
    std::vector<Match>& out_matches) {
    out_matches.clear();
    if (desc_a.empty() || desc_b.size() < 2) return;

    out_matches.reserve(desc_a.size() / 4);
    const int nb = static_cast<int>(desc_b.size());

    for (size_t i = 0; i < desc_a.size(); ++i) {
        int best_d = 257;
        int second_d = 257;
        int best_j = -1;

        for (int j = 0; j < nb; ++j) {
            const int d = hamming_256(desc_a[i], desc_b[j]);
            if (d < best_d) {
                second_d = best_d;
                best_d = d;
                best_j = j;
            } else if (d < second_d) {
                second_d = d;
            }
        }

        if (best_j >= 0 &&
            best_d <= cfg.max_hamming_dist &&
            static_cast<float>(best_d) < cfg.ratio_threshold * static_cast<float>(second_d)) {
            Match m;
            m.idx_a = static_cast<int>(i);
            m.idx_b = best_j;
            m.dist = best_d;
            out_matches.push_back(m);
        }
    }
}

}  // namespace v0
