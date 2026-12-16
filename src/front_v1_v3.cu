// Group 12, Thien's S1-S3. CUDA port of v0_orb_stitch.cpp (ORB, FAST-9).
// Compile with --fmad=false to preserve the CPU's intermediate rounding.
#include "versions.h"
#include <algorithm>
#include <cmath>
#include <map>
#include <vector>

namespace {
using Byte = unsigned char;
using Key = unsigned long long;
constexpr int cells = 8 * 5;
constexpr int threads = 256;

struct Level {
    int w, h, offset, quota, keyOffset, cellCapacity;
    float scale;
};

template<class T>
struct Buffer {
    T* ptr = nullptr;
    size_t capacity = 0;
    Buffer() = default;
    void reserve(size_t n) {
        if (n <= capacity) return;
        if (ptr) CUDA_CHECK(cudaFree(ptr));
        CUDA_CHECK(cudaMalloc(&ptr, n * sizeof(T)));
        capacity = n;
    }
    ~Buffer() {
        if (ptr) cudaFree(ptr);
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

// V3 retains only intermediate arrays. Output features are always owned by the
// caller, so processing B cannot overwrite A. Each front() waits for its last
// CUDA event before returning, including the zero-keypoint path.
struct Workspace {
    Buffer<Byte> rgb, raw, smooth;
    Buffer<float> horizontal, scores;
    Buffer<Level> deviceLevels;
    Buffer<Key> lists, selected;
    Buffer<int> sizes, offsets;
    Buffer<int2> local;
    Buffer<char4> pattern;
};

Workspace& cachedWorkspace() {
    static thread_local std::map<int, Workspace> cache;
    int device;
    CUDA_CHECK(cudaGetDevice(&device));
    return cache[device];
}

__global__ void grayscale(const Byte* rgb, Byte* gray, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        gray[i] = (77 * rgb[3*i] + 150 * rgb[3*i+1] + 29 * rgb[3*i+2] + 128) >> 8;
}

__global__ void resizeLevel(const Byte* src, Byte* dst, int sw, int sh, int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    float sx = (x + .5f) * (float(sw) / w) - .5f;
    float sy = (y + .5f) * (float(sh) / h) - .5f;
    sx = fminf(fmaxf(sx, 0.f), float(sw - 1));
    sy = fminf(fmaxf(sy, 0.f), float(sh - 1));
    int x0 = int(sx), x1 = min(x0 + 1, sw - 1);
    int y0 = int(sy), y1 = min(y0 + 1, sh - 1);
    float a = src[y0*sw+x0], b = src[y1*sw+x0];
    float top = a + (sx - x0) * (src[y0*sw+x1] - a);
    float bottom = b + (sx - x0) * (src[y1*sw+x1] - b);
    dst[y*w+x] = Byte(top + (sy - y0) * (bottom - top) + .5f);
}

__constant__ float weights[7] = {
    .032946f, .097782f, .196550f, .245444f, .196550f, .097782f, .032946f
};

template<bool horizontal, typename In, typename Out>
__global__ void blur(const In* src, Out* dst, int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    float sum = 0;
    #pragma unroll
    for (int d = -3; d <= 3; ++d) {
        int xx = horizontal ? min(max(0, x + d), w - 1) : x;
        int yy = horizontal ? y : min(max(0, y + d), h - 1);
        sum += weights[d+3] * src[yy*w+xx];
    }
    if constexpr (horizontal) dst[y*w+x] = sum;
    else dst[y*w+x] = Byte(min(255, int(sum + .5f)));
}

__device__ bool contiguous9(unsigned mask) {
    unsigned m = mask | (mask << 16);
    m &= m >> 1;
    m &= m >> 2;
    m &= m >> 4;
    return (m & (m >> 1) & 0xffffu) != 0;
}

__device__ bool corner(const Byte* p, int w, int threshold) {
    int high = *p + threshold, low = *p - threshold;
    int a = p[-3*w], b = p[3], c = p[3*w], d = p[-3];
    if ((a>high)+(b>high)+(c>high)+(d>high) < 3 &&
        (a<low)+(b<low)+(c<low)+(d<low) < 3) return false;
    const int dx[] = {0,1,2,3,3,3,2,1,0,-1,-2,-3,-3,-3,-2,-1};
    const int dy[] = {-3,-3,-2,-1,0,1,2,3,3,3,2,1,0,-1,-2,-3};
    unsigned hi = 0, lo = 0;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        int v = p[dy[i]*w + dx[i]];
        if (v > high) hi |= 1u << i;
        if (v < low) lo |= 1u << i;
    }
    return contiguous9(hi) || contiguous9(lo);
}

__device__ float harris(const Byte* p, int w, float k) {
    float xx = 0, yy = 0, xy = 0;
    for (int y = -2; y <= 2; ++y) {
        for (int x = -2; x <= 2; ++x) {
            const Byte* q = p + y*w + x;
            float gx = .5f * (q[1] - q[-1]);
            float gy = .5f * (q[w] - q[-w]);
            xx += gx*gx;
            yy += gy*gy;
            xy += gx*gy;
        }
    }
    float tr = xx + yy;
    return xx*yy - xy*xy - k*tr*tr;
}

__global__ void detect(const Byte* raw, float* scores, Level level, StitchConfig cfg) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= level.w || y >= level.h) return;
    int i = level.offset + y*level.w + x;
    int b = cfg.border_margin;
    float s = 0;
    if (x >= b && x < level.w-b && y >= b && y < level.h-b &&
        level.w > 2*b+4 && level.h > 2*b+4 && corner(raw+i, level.w, cfg.fast_threshold))
        s = harris(raw+i, level.w, cfg.harris_k);
    scores[i] = fmaxf(s, 0.f);
}

// Lower key = higher score; ties in row-major order, independent of atomicAdd order.
__global__ void suppress(const float* scores, Level level, int b, Key* lists, int* sizes) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int w = level.w;
    if (x < b || x >= w-b || y < b || y >= level.h-b) return;
    int pos = y*w + x;
    const float* p = scores + level.offset + pos;
    float s = *p;
    if (s <= 0 || s <= p[-w-1] || s <= p[-w] || s <= p[-w+1] || s <= p[-1] ||
        s < p[1] || s < p[w-1] || s < p[w] || s < p[w+1]) return;
    int cell = (y-b)*5/(level.h-2*b)*8 + (x-b)*8/(w-2*b);
    int slot = atomicAdd(sizes + cell, 1);
    lists[level.keyOffset + cell*level.cellCapacity + slot] =
        (Key(~__float_as_uint(s)) << 32) | unsigned(pos);
}

// One block owns each cell. Pad only up to the next power of two.
__device__ void bitonic(Key* keys, int n) {
    int length = 1;
    while (length < n) length *= 2;
    for (int i = n + threadIdx.x; i < length; i += blockDim.x) keys[i] = ~Key(0);
    __syncthreads();
    for (int size = 2; size <= length; size *= 2) {
        for (int stride = size/2; stride; stride /= 2) {
            for (int i = threadIdx.x; i < length/2; i += blockDim.x) {
                int a = 2*i - (i & (stride-1));
                int b = a + stride;
                Key left = keys[a], right = keys[b];
                if ((left > right) == ((a & size) == 0)) {
                    keys[a] = right;
                    keys[b] = left;
                }
            }
            __syncthreads();
        }
    }
}

__global__ void sortCells(const Level* levels, Key* lists, const int* sizes) {
    int cell = blockIdx.x;
    Level level = levels[cell/cells];
    bitonic(lists + level.keyOffset + (cell%cells)*level.cellCapacity, sizes[cell]);
}

__device__ int keptCount(const int* sizes, int quota) {
    int n = 0;
    for (int c = 0; c < cells; ++c) n += sizes[c];
    return min(n, quota);
}

__global__ void levelOffsets(const Level* levels, int n, const int* sizes, int* offsets) {
    int total = 0;
    offsets[0] = 0;
    for (int l = 0; l < n; ++l) {
        total += keptCount(sizes + l*cells, levels[l].quota);
        offsets[l+1] = total;
    }
}

// V1: straightforward 40-way merge per level. Pick the per-cell quota first,
// then refill from the remaining candidates. Canonicalize before description.
__global__ void mergeSerial(const Level* levels, const Key* lists, const int* sizes,
                            const int* offsets, Key* selected) {
    int l = blockIdx.x;
    Level level = levels[l];
    int perCell = (level.quota + cells-1) / cells;
    int taken[cells] = {};
    lists += level.keyOffset;
    sizes += l*cells;
    int dst = offsets[l], end = offsets[l+1];
    for (int pass = 0; pass < 2; ++pass) {
        while (dst < end) {
            Key best = ~Key(0);
            int winner = -1;
            for (int c = 0; c < cells; ++c) {
                if (taken[c] >= sizes[c] || (pass == 0 && taken[c] >= perCell)) continue;
                Key key = lists[c*level.cellCapacity + taken[c]];
                if (key < best) {
                    best = key;
                    winner = c;
                }
            }
            if (winner < 0) break;
            ++taken[winner];
            selected[dst++] = best;
        }
    }
}

// V2: rank each candidate independently in its pass of the 40-way merge.
// The secondary key (position) makes ranks unique even for equal Harris scores.
__device__ int countBefore(const Key* row, int begin, int end, Key key) {
    int lo = begin;
    while (lo < end) {
        int mid = (lo + end) / 2;
        if (row[mid] < key) lo = mid + 1;
        else end = mid;
    }
    return lo - begin;
}

__global__ void mergeParallel(const Level* levels, const Key* lists, const int* sizes,
                              const int* offsets, Key* selected) {
    int l = blockIdx.x / cells;
    int cell = blockIdx.x % cells;
    Level level = levels[l];
    int limit = offsets[l+1] - offsets[l];
    int perCell = (level.quota + cells-1) / cells;
    sizes += l*cells;
    lists += level.keyOffset;
    __shared__ int ends[cells];
    __shared__ int firstCount;
    if (threadIdx.x < cells) ends[threadIdx.x] = min(sizes[threadIdx.x], perCell);
    __syncthreads();
    if (threadIdx.x == 0) {
        int total = 0;
        for (int c = 0; c < cells; ++c) total += ends[c];
        firstCount = total;
    }
    __syncthreads();
    int refill = max(0, limit - firstCount);
    int n = min(sizes[cell], ends[cell] + refill);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        Key key = lists[cell*level.cellCapacity+i];
        bool overflow = i >= ends[cell];
        int rank = overflow ? firstCount : 0;
        for (int c = 0; c < cells && rank < limit; ++c) {
            int begin = overflow ? ends[c] : 0;
            int end = overflow ? min(sizes[c], begin + refill) : ends[c];
            rank += countBefore(lists+c*level.cellCapacity, begin, end, key);
        }
        if (rank < limit) selected[offsets[l]+rank] = key;
    }
}

__global__ void canonicalize(Key* selected, const int* offsets) {
    extern __shared__ Key shared[];
    int start = offsets[blockIdx.x];
    int n = offsets[blockIdx.x + 1] - start;
    for (int i = threadIdx.x; i < n; i += blockDim.x) shared[i] = selected[start+i];
    bitonic(shared, n);
    for (int i = threadIdx.x; i < n; i += blockDim.x) selected[start+i] = shared[i];
}

// The sums are integers well within float's exact range. Compute the angle in
// double before rounding to float so that boundary samples agree with the CPU.
__global__ void orientation(const Level* levels, const Key* selected, const int* offsets,
                            const Byte* smooth, DeviceFeatures out, int2* local) {
    int l = blockIdx.y;
    int i = offsets[l] + blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= offsets[l+1]) return;
    Level level = levels[l];
    int pos = int(unsigned(selected[i]));
    int x = pos % level.w, y = pos / level.w;
    const Byte* p = smooth + level.offset + pos;
    int mx = 0, my = 0;
    for (int dy = -15; dy <= 15; ++dy) {
        int radius = int(sqrtf(float(225 - dy*dy)));
        for (int dx = -radius; dx <= radius; ++dx) {
            int value = p[dy * level.w + dx];
            mx += dx*value;
            my += dy*value;
        }
    }
    local[i] = make_int2(x,y);
    out.x[i] = x * level.scale;
    out.y[i] = y * level.scale;
    out.level[i] = l;
    out.score[i] = __uint_as_float(~unsigned(selected[i] >> 32));
    out.angle[i] = float(atan2(double(my), double(mx)));
}

__device__ bool comparePair(const Byte* img, int w, int2 pt, float ca, float sa, char4 p) {
    int x1 = int(roundf(pt.x + ca*p.x - sa*p.y));
    int y1 = int(roundf(pt.y + sa*p.x + ca*p.y));
    int x2 = int(roundf(pt.x + ca*p.z - sa*p.w));
    int y2 = int(roundf(pt.y + sa*p.z + ca*p.w));
    return img[y1*w+x1] < img[y2*w+x2];
}

__global__ void describe(const Level* levels, const Byte* smooth, const int2* local,
                         const char4* pattern, DeviceFeatures out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= out.n) return;
    Level level = levels[out.level[i]];
    float ca = float(cos(double(out.angle[i]))), sa = float(sin(double(out.angle[i])));
    for (int word = 0; word < 8; ++word) {
        unsigned bits = 0;
        for (int bit = 0; bit < 32; ++bit) {
            if (comparePair(smooth + level.offset, level.w, local[i], ca, sa, pattern[word*32+bit]))
                bits |= 1u << bit;
        }
        out.desc[8*i+word] = bits;
    }
}

int nextPower(int n) {
    int power = 1;
    while (power < n) power *= 2;
    return power;
}

std::vector<Level> layout(const ImageRGB& image, const StitchConfig& cfg, int& pixels, int& capacity) {
    std::vector<Level> levels(cfg.num_levels);
    double scale = 1;
    pixels = capacity = 0;
    for (int l = 0; l < cfg.num_levels; ++l) {
        Level& level = levels[l];
        level.w = l ? std::max(64, int(std::round(image.width * scale))) : image.width;
        level.h = l ? std::max(48, int(std::round(image.height * scale))) : image.height;
        level.scale = float(image.width) / level.w;
        level.offset = pixels;
        level.keyOffset = capacity;
        // NMS can retain at most one point per 2x2 square in each grid cell.
        level.cellCapacity = nextPower(((level.w+15)/16) * ((level.h+9)/10));
        capacity += cells * level.cellCapacity;
        pixels += level.w*level.h;
        scale /= cfg.scale_factor;
    }
    int remaining = cfg.max_keypoints;
    for (auto& level : levels) {
        double fraction = double(level.w) * level.h / pixels;
        level.quota = std::max(10, int(std::round(cfg.max_keypoints * fraction)));
        remaining -= level.quota;
    }
    levels[0].quota += remaining;
    return levels;
}

dim3 gridFor(Level level) {
    return dim3((level.w+31)/32, (level.h+7)/8);
}

void allocateFeatures(DeviceFeatures& out, const ImageRGB& image, int count) {
    free_device_features(out);
    out.width = image.width;
    out.height = image.height;
    CUDA_CHECK(cudaMalloc(&out.x, count*sizeof(float)));
    CUDA_CHECK(cudaMalloc(&out.y, count*sizeof(float)));
    CUDA_CHECK(cudaMalloc(&out.angle, count*sizeof(float)));
    CUDA_CHECK(cudaMalloc(&out.score, count*sizeof(float)));
    CUDA_CHECK(cudaMalloc(&out.level, count*sizeof(int)));
    CUDA_CHECK(cudaMalloc(&out.desc, count*sizeof(Descriptor256)));
}

template<int version>
void front(const ImageRGB& image, const StitchConfig& cfg, DeviceFeatures& out,
           cudaStream_t stream, StageTimings& timing) {
    int pixels, capacity;
    auto levels = layout(image, cfg, pixels, capacity);
    int maxQuota = 0;
    for (const auto& level : levels) maxQuota = std::max(maxQuota, level.quota);
    int n = cfg.num_levels;
    Workspace temporary;
    Workspace& work = version == 3 ? cachedWorkspace() : temporary;
    auto& [rgb, raw, smooth, horizontal, scores, deviceLevels, lists,
           selected, sizes, offsets, local, pattern] = work;
    rgb.reserve(image.data.size());
    raw.reserve(pixels);
    smooth.reserve(pixels);
    size_t maxArea = image.num_pixels();
    for (auto level : levels) maxArea = std::max(maxArea, size_t(level.w)*level.h);
    horizontal.reserve(maxArea);
    scores.reserve(pixels);
    deviceLevels.reserve(n);
    lists.reserve(capacity);
    selected.reserve(cfg.max_keypoints);
    sizes.reserve(cells*n);
    offsets.reserve(n+1);
    local.reserve(cfg.max_keypoints);
    pattern.reserve(256);
    allocateFeatures(out, image, cfg.max_keypoints);

    int8_t pairs[256][4];
    get_brief_pattern(pairs);
    CudaTimer timer;
    timer.start(stream);
    CUDA_CHECK(cudaMemcpyAsync(rgb.ptr, image.data.data(), image.data.size(), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(deviceLevels.ptr, levels.data(), n*sizeof(Level), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(pattern.ptr, pairs, sizeof(pairs), cudaMemcpyHostToDevice, stream));
    timing.h2d_transfer_ms += timer.stop(stream);

    dim3 block(32,8);
    timer.start(stream);
    int count = image.width*image.height;
    grayscale<<<(count+255)/256,256,0,stream>>>(rgb.ptr, raw.ptr, count);
    for (int l = 0; l < n; ++l) {
        Level level = levels[l];
        dim3 grid = gridFor(level);
        if (l > 0) {
            Level prev = levels[l-1];
            resizeLevel<<<grid,block,0,stream>>>(smooth.ptr+prev.offset, raw.ptr+level.offset,
                                                 prev.w, prev.h, level.w, level.h);
        }
        blur<true><<<grid,block,0,stream>>>(raw.ptr+level.offset, horizontal.ptr, level.w, level.h);
        blur<false><<<grid,block,0,stream>>>(horizontal.ptr, smooth.ptr+level.offset, level.w, level.h);
    }
    CUDA_CHECK(cudaGetLastError());
    double s1 = timer.stop(stream);

    timer.start(stream);
    CUDA_CHECK(cudaMemsetAsync(sizes.ptr, 0, cells*n*sizeof(int), stream));
    for (int l = 0; l < n; ++l) {
        Level level = levels[l];
        dim3 grid = gridFor(level);
        detect<<<grid,block,0,stream>>>(raw.ptr, scores.ptr, level, cfg);
        suppress<<<grid,block,0,stream>>>(scores.ptr, level, cfg.border_margin, lists.ptr, sizes.ptr+l*cells);
    }
    levelOffsets<<<1,1,0,stream>>>(deviceLevels.ptr, n, sizes.ptr, offsets.ptr);
    sortCells<<<cells*n,threads,0,stream>>>(deviceLevels.ptr, lists.ptr, sizes.ptr);
    if constexpr (version == 1) {
        mergeSerial<<<n,1,0,stream>>>(deviceLevels.ptr, lists.ptr, sizes.ptr, offsets.ptr, selected.ptr);
    } else {
        mergeParallel<<<n*cells,128,0,stream>>>(deviceLevels.ptr, lists.ptr, sizes.ptr, offsets.ptr, selected.ptr);
    }
    canonicalize<<<n,threads,nextPower(maxQuota)*sizeof(Key),stream>>>(selected.ptr, offsets.ptr);
    dim3 orientGrid((maxQuota+127)/128, n);
    orientation<<<orientGrid,128,0,stream>>>(deviceLevels.ptr, selected.ptr, offsets.ptr, smooth.ptr, out, local.ptr);
    CUDA_CHECK(cudaGetLastError());
    double s2 = timer.stop(stream);
    timer.start(stream);
    CUDA_CHECK(cudaMemcpyAsync(&out.n, offsets.ptr+n, sizeof(int), cudaMemcpyDeviceToHost, stream));
    timing.d2h_transfer_ms += timer.stop(stream);

    double s3 = 0;
    if (out.n) {
        timer.start(stream);
        describe<<<(out.n+127)/128,128,0,stream>>>(deviceLevels.ptr, smooth.ptr, local.ptr, pattern.ptr, out);
        CUDA_CHECK(cudaGetLastError());
        s3 = timer.stop(stream);
    }
    timing.stage1_preproc_ms += s1;
    timing.stage2_detect_ms += s2;
    timing.stage3_describe_ms += s3;
    timing.total_kernel_ms += s1 + s2 + s3;
}
} // namespace

REGISTER_FRONT_VERSION(1, front<1>)
REGISTER_FRONT_VERSION(2, front<2>)
REGISTER_FRONT_VERSION(3, front<3>)
