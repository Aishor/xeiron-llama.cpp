#include "xeiron.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

#include "common-arch.cuh"
#include "convert.cuh"
#include "ggml-xeiron.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdlib>

static bool xe_reference() {
    static const bool enabled = [] {
        const char * value = std::getenv("GGML_CUDA_XEIRON_REF");
        return value && std::atoi(value) == 1;
    }();
    return enabled;
}

// Host offsets refer to interleaved blocks. Device offsets refer to the full storage, even for views.
struct xe_sections {
    uint8_t * codes;
    uint8_t * rings;
    half * centers;
    half * gravity;
    int64_t first;
};

static xe_sections xe_storage(const ggml_tensor * t) {
    const size_t stride = ggml_type_size(t->type);
    const size_t tail = t->type >= GGML_TYPE_XE_P4 ? 8 : 6;
    size_t off = 0;
    while (t->view_src) {
        off += t->view_offs;
        GGML_ASSERT(t->type == t->view_src->type && "XEIRON view changes type");
        t = t->view_src;
    }
    GGML_ASSERT(ggml_is_contiguous(t) && off % stride == 0 && "invalid XEIRON storage or view");
    auto * base = static_cast<uint8_t *>(t->data);
    GGML_ASSERT(uintptr_t(base) % 16 == 0 && "unaligned XEIRON storage");
    const size_t count = ggml_nbytes(t)/stride;
    auto * rings = base + count*(stride - tail);
    auto * scales = reinterpret_cast<half *>(rings + count*4);
    return { base, rings, tail == 8 ? scales : nullptr, scales + (tail == 8 ? count : 0), int64_t(off/stride) };
}

__global__ static void xe_repack(xe_sections w, uint8_t * buf, size_t offset, int size, int stride, int codes, bool upload, uint8_t value) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= size) {
        return;
    }
    const size_t b = w.first + (offset + i)/stride;
    const int j = (offset + i)%stride;
    uint8_t * p;
    if (j < codes) {
        p = w.codes + b*codes + j;
    } else if (j < codes + 4) {
        p = w.rings + 4*b + (j - codes);
    } else if (j < stride - 2) {
        p = reinterpret_cast<uint8_t *>(w.centers + b) + (j & 1);
    } else {
        p = reinterpret_cast<uint8_t *>(w.gravity + b) + (j & 1);
    }
    if (!buf) {
        *p = value;
    } else if (upload) {
        *p = buf[i];
    } else {
        buf[i] = *p;
    }
}

void ggml_cuda_xeiron_transfer(const ggml_tensor * t, const void * src, void * dst, size_t offset, size_t size,
        cudaStream_t stream, size_t rows, size_t pitch, size_t host_pitch, uint8_t value) {
    if (!size || !rows) {
        return;
    }
    const xe_sections w = xe_storage(t);
    const int stride = int(ggml_type_size(t->type));
    const int codes = stride - (w.centers ? 8 : 6);
    const size_t limit = std::min<size_t>(size, 8*1024*1024);
    uint8_t * scratch = nullptr;
    if (src || dst) {
        CUDA_CHECK(cudaMallocAsync(&scratch, limit, stream));
    }
    for (size_t r = 0; r < rows; ++r) {
        for (size_t pos = 0; pos < size; pos += limit) {
            const int len = int(std::min(limit, size - pos));
            if (src) {
                CUDA_CHECK(cudaMemcpyAsync(scratch, static_cast<const uint8_t *>(src) + r*host_pitch + pos, len, cudaMemcpyHostToDevice, stream));
            }
            xe_repack<<<(len + 255)/256, 256, 0, stream>>>(w, scratch, offset + r*pitch + pos, len, stride, codes, src != nullptr, value);
            CUDA_CHECK(cudaGetLastError());
            if (dst) {
                CUDA_CHECK(cudaMemcpyAsync(static_cast<uint8_t *>(dst) + r*host_pitch + pos, scratch, len, cudaMemcpyDeviceToHost, stream));
            }
        }
    }
    if (scratch) {
        CUDA_CHECK(cudaFreeAsync(scratch, stream));
    }
}



bool ggml_cuda_xeiron_supports(const ggml_tensor * op) {
    const ggml_tensor * w = op->src[0];
    const ggml_tensor * x = op->src[1];
    if (w->view_src && (w->type != w->view_src->type || w->view_offs % ggml_type_size(w->type))) {
        return false;
    }
    if (!ggml_is_matrix(w) || !ggml_is_contiguous(w) || !ggml_is_contiguous(x) || !ggml_is_contiguous(op) ||
            w->ne[0] > INT_MAX || w->ne[1] > INT_MAX - 256 || op->type != GGML_TYPE_F32) {
        return false;
    }
    if (op->op == GGML_OP_GET_ROWS) {
        return x->type == GGML_TYPE_I32 && ggml_is_vector(x) && x->ne[0] <= INT_MAX;
    }
    return op->op == GGML_OP_MUL_MAT && x->type == GGML_TYPE_F32 && ggml_is_matrix(x) && x->ne[1] <= INT_MAX - 64 && ggml_nelements(x)/256 <= INT_MAX;
}

// Allocate the device lookup tables before stream capture. They live as long as the graph's backend.
void ggml_cuda_xeiron_prepare(ggml_backend_cuda_context & ctx, ggml_cgraph * graph) {
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        const auto * op = ggml_graph_node(graph, i);
        if ((op->op != GGML_OP_MUL_MAT && op->op != GGML_OP_GET_ROWS) || !ggml_cuda_is_xeiron(op->src[0]->type)) {
            continue;
        }
        const ggml_type type = op->src[0]->type;
        auto & table = ctx.xeiron_tables[type - GGML_TYPE_XE_T2];
        if (!table) {
            const float * points = ggml_xeiron_points(type);
            GGML_ASSERT(points);
            const size_t entries = type == GGML_TYPE_XE_T2 || type == GGML_TYPE_XE_P4 ? 256 :
                                   type == GGML_TYPE_XE_P5 ? 1024 : 4096;
            // The FP32 reference points are followed by packed int8 pairs and their scale.
            CUDA_CHECK(cudaMalloc(&table, entries*(sizeof(float2) + sizeof(uint16_t)) + sizeof(float)));
            float scale = 0;
            int8_t polar[8192];
            const int8_t * raw = ggml_xeiron_trellis(type, &scale);
            if (type >= GGML_TYPE_XE_P4) {
                for (size_t j = 0; j < 2*entries; ++j) {
                    scale = std::max(scale, std::abs(points[j]));
                }
                scale /= 127.0f;
                for (size_t j = 0; j < 2*entries; ++j) {
                    polar[j] = int8_t(std::nearbyint(points[j]/scale));
                }
                raw = polar;
            }
            GGML_ASSERT(raw && scale > 0);
            auto * packed = reinterpret_cast<uint16_t *>(table + entries);
            CUDA_CHECK(cudaMemcpy(packed, raw, entries*sizeof(uint16_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(packed + entries, &scale, sizeof(scale), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(table, points, entries*sizeof(float2), cudaMemcpyHostToDevice));
        }
    }
}

namespace {

constexpr int warps = 4;

template<int bits, bool centered>
struct xe_block {
    static constexpr int depth = bits;
    static constexpr bool polar = centered;
    static constexpr int entries = 1 << (centered ? 2*bits : bits == 2 ? 8 : 12);

    // The aligned indices are followed by ring bytes, including after the last block.
    static __device__ __forceinline__ void unpack(xe_sections w, int64_t idx, const float2 * table, float (&v)[8]) {
        const int lane = threadIdx.x;
        const uint8_t * p = w.codes + idx*32*bits + lane*bits;
        const unsigned shift = unsigned(uintptr_t(p) & 3);
        const uint32_t * words = reinterpret_cast<const uint32_t *>(uintptr_t(p) & ~uintptr_t(3));
        const uint32_t a = words[0];
        const uint32_t b = words[1];
        const uint32_t lo = __funnelshift_r(a, b, 8*shift);
        const uint32_t hi = b >> (8*shift);
        uint64_t codes = (uint64_t(__byte_perm(lo, 0, 0x0123)) << 32) | __byte_perm(hi, 0, 0x0123);
        codes >>= 8*(8 - bits);
        if constexpr (!centered) {
            // At most six bits precede the current lane. Lane zero starts a new block.
            const uint32_t prev = __shfl_up_sync(0xffffffff, uint32_t(codes), 1);
            if (lane) {
                codes |= uint64_t(prev & 255) << (8*bits);
            }
        }
        const auto * rings = w.rings + 4*idx;
        const int ring = lane/4;
        const int scale = 1 + ((rings[ring/2] >> (4*(ring % 2))) & 15);
        const float gravity = __half2float(w.gravity[idx]) * (scale/16.0f);
        const float center = centered ? __half2float(w.centers[idx]) : 0.0f;
        constexpr int mask = (1 << (centered ? 2*bits : bits == 2 ? 8 : 12)) - 1;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 point = table[(codes >> ((3 - j)*2*bits)) & mask];
            v[2*j + 0] = center + gravity*point.x;
            v[2*j + 1] = center + gravity*point.y;
        }
    }
};

template<class block, int cols>
__global__ void xe_matvec(xe_sections w, const float * x, float * dst, const float2 * table, int m, int n, int k) {
    const int row = blockIdx.x*warps + threadIdx.y;
    if (row >= m) {
        return;
    }
    const int col = blockIdx.y*cols;
    const int blocks = k/256;
    const int64_t base = w.first + int64_t(row)*blocks;
    float sum[cols] = {};
    for (int i = 0; i < blocks; ++i) {
        float v[8];
        block::unpack(w, base + i, table, v);
#pragma unroll
        for (int t = 0; t < cols; ++t) {
            if (col + t < n) {
                const float * src = x + int64_t(col + t)*k + i*256 + threadIdx.x*8;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    sum[t] += v[j]*src[j];
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < cols; ++t) {
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            sum[t] += __shfl_down_sync(0xffffffff, sum[t], d);
        }
        if (threadIdx.x == 0 && col + t < n) {
            dst[int64_t(col + t)*m + row] = sum[t];
        }
    }
}

template<class block, class T>
__global__ void xe_rows(xe_sections w, const int32_t * ids, T * dst, const float2 * table, int rows, int m, int blocks) {
    const int64_t idx = int64_t(blockIdx.x)*warps + threadIdx.y;
    if (idx >= int64_t(rows)*blocks) {
        return;
    }
    const int row = int(idx/blocks);
    const int src = ids ? ids[row] : row;
    float v[8] = {};
    if (src >= 0 && src < m) {
        block::unpack(w, w.first + int64_t(src)*blocks + idx % blocks, table, v);
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        dst[idx*256 + threadIdx.x*8 + j] = T(v[j]);
    }
}

template<class block>
__device__ __forceinline__ void xe_load_lut(uint16_t * lut, const uint16_t * table) {
    for (int i = threadIdx.x; i < block::entries/8; i += blockDim.x) {
        reinterpret_cast<uint4 *>(lut)[i] = reinterpret_cast<const uint4 *>(table)[i];
    }
    __syncthreads();
}

// One lane decodes a ring. History crosses lanes only within a 256-weight block.
template<class block>
__device__ __forceinline__ float xe_ring(xe_sections w, int64_t b, int sb, unsigned mask,
        const uint16_t * lut, float scale, int (&weights)[8]) {
    constexpr int bits = block::depth;
    constexpr int index_mask = block::entries - 1;
    const auto * p = reinterpret_cast<const uint32_t *>(w.codes) + (b*8 + sb)*bits;
    uint32_t be[bits + 1];
    if constexpr (bits == 4) {
        const uint4 v = *reinterpret_cast<const uint4 *>(p);
        be[1] = __byte_perm(v.x, 0, 0x0123);
        be[2] = __byte_perm(v.y, 0, 0x0123);
        be[3] = __byte_perm(v.z, 0, 0x0123);
        be[4] = __byte_perm(v.w, 0, 0x0123);
    } else {
#pragma unroll
        for (int i = 0; i < bits; ++i) {
            be[i + 1] = __byte_perm(p[i], 0, 0x0123);
        }
    }
    be[0] = 0;
    if constexpr (!block::polar) {
        const uint32_t prev = __shfl_up_sync(mask, be[bits], 1);
        be[0] = sb ? prev : 0;
    }
    const int ring = 1 + ((w.rings[b*4 + sb/2] >> (4*(sb & 1))) & 15);
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        const int end = 32 + 4*bits*(q + 1);
        const int i = end/32;
        const int o = end%32;
        const uint32_t v = o ? __funnelshift_r(be[o ? i : 0], be[i - 1], 32 - o) : be[i - 1];
        weights[q] = int(uint32_t(lut[(v >> (2*bits)) & index_mask]) | (uint32_t(lut[v & index_mask]) << 16));
    }
    return __half2float(w.gravity[b])*(ring/16.0f)*scale;
}

__global__ static void xe_quant(const float * x, int8_t * xq, float * scales, float * sums, int cols, int nb) {
    const size_t i = size_t(blockIdx.x)*256 + threadIdx.x;
    const float v = x[i];
    float a = fabsf(v);
    float sum = v;
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, d));
        if (sums) {
            sum += __shfl_xor_sync(0xffffffff, sum, d);
        }
    }
    const float scale = fmaxf(a, 1e-30f)/127.0f;
    const size_t dst = cols ? (blockIdx.x%nb*8 + threadIdx.x/32)*size_t(cols) + blockIdx.x/nb : i/32;
    if ((threadIdx.x & 31) == 0) {
        scales[dst] = scale;
        if (sums) {
            sums[dst] = sum;
        }
    }
    xq[dst*32 + i%32] = int8_t(fminf(fmaxf(rintf(v/scale), -127.0f), 127.0f));
}

template<class block, int cols, int rows = 1>
__global__ static void xe_gemv(xe_sections w, const int8_t * xq, const float * scales, const float * sums,
        const uint16_t * table, float * y, int m, int n, int nb, bool add_center) {
    __shared__ __align__(16) uint16_t lut[block::entries];
    xe_load_lut<block>(lut, table);
    const float scale = *reinterpret_cast<const float *>(table + block::entries);
    const int lane = threadIdx.x & 31;
    const int sb = lane & 7;
    const int col = blockIdx.y*cols;
    const int step = gridDim.x*(blockDim.x/32)*rows;
    for (int row = (blockIdx.x*(blockDim.x/32) + threadIdx.x/32)*rows; row < m; row += step) {
        float acc[rows][cols] = {};
#pragma unroll 2
        for (int base = 0; base < nb; base += 4) {
            const int j = base + lane/8;
            const unsigned mask = __ballot_sync(0xffffffff, j < nb);
            if (j < nb) {
                int weights[rows][8];
                float gs[rows];
#pragma unroll
                for (int r = 0; r < rows; ++r) {
                    const int64_t b = w.first + int64_t(row + r < m ? row + r : row)*nb + j;
                    gs[r] = xe_ring<block>(w, b, sb, mask, lut, scale, weights[r]);
                }
#pragma unroll
                for (int t = 0; t < cols; ++t) {
                    if (cols == 1 || col + t < n) {
                        const int64_t idx = (int64_t(col + t)*nb + j)*8 + sb;
                        const int4 * px = reinterpret_cast<const int4 *>(xq) + 2*idx;
                        const int4 a = px[0], b4 = px[1];
                        const int x[8] = { a.x, a.y, a.z, a.w, b4.x, b4.y, b4.z, b4.w };
#pragma unroll
                        for (int r = 0; r < rows; ++r) {
                            int d = 0;
#pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                d = __dp4a(weights[r][i], x[i], d);
                            }
                            acc[r][t] = fmaf(float(d)*gs[r], scales[idx], acc[r][t]);
                            if constexpr (rows == 1 && block::polar) {
                                acc[r][t] = fmaf(__half2float(w.centers[w.first + int64_t(row)*nb + j]), sums[idx], acc[r][t]);
                            }
                        }
                    }
                }
            }
        }
#pragma unroll
        for (int r = 0; r < rows; ++r) {
            if (row + r >= m) {
                break;
            }
            // Keep the separate center pass at run time to preserve load scheduling on Blackwell.
            if (rows > 1 && add_center) {
                for (int j = lane; j < nb*8; j += 32) {
                    const float c = __half2float(w.centers[w.first + int64_t(row + r)*nb + j/8]);
#pragma unroll
                    for (int t = 0; t < cols; ++t) {
                        if (col + t < n) {
                            acc[r][t] = fmaf(c, sums[int64_t(col + t)*nb*8 + j], acc[r][t]);
                        }
                    }
                }
            }
#pragma unroll
            for (int t = 0; t < cols; ++t) {
#pragma unroll
                for (int d = 16; d > 0; d >>= 1) {
                    acc[r][t] += __shfl_down_sync(0xffffffff, acc[r][t], d);
                }
                if (!lane && (cols == 1 || col + t < n)) {
                    y[int64_t(col + t)*m + row + r] = acc[r][t];
                }
            }
        }
    }
}

// Store rings in K-major order so each warp reads adjacent rows for m16n8k32.
template<class block>
__global__ static void xe_expand(xe_sections w, const uint16_t * table, int4 * out, float * scales, int m, int nr) {
    __shared__ __align__(16) uint16_t lut[block::entries];
    xe_load_lut<block>(lut, table);
    const float scale = *reinterpret_cast<const float *>(table + block::entries);
    for (int base = blockIdx.x*blockDim.x; base < m*nr; base += gridDim.x*blockDim.x) {
        const int i = base + threadIdx.x;
        const unsigned mask = __ballot_sync(0xffffffff, i < m*nr);
        if (i >= m*nr) {
            continue;
        }
        const int row = i/nr;
        const int ring = i%nr;
        const int dest = ring*m + row;
        int v[8];
        scales[dest] = xe_ring<block>(w, w.first + i/8, ring & 7, mask, lut, scale, v);
        out[2*dest + 0] = make_int4(v[0], v[1], v[2], v[3]);
        out[2*dest + 1] = make_int4(v[4], v[5], v[6], v[7]);
    }
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
__device__ static __forceinline__ void xe_mma(int (&d)[4], int a0, int a1, int a2, int a3, int b0, int b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {0,0,0,0};"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

// One MMA spans exactly one scale interval. Apply the scales before adding the next dot product.
template<bool polar, int rm, int cn>
__global__ static void xe_gemm(const int * weights, const float * ws, const half * centers,
        const int * x, const float * xs, const float * sums, float * y, int m, int n, int nr, int ld) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int lane = threadIdx.x & 31;
    const int g = lane/4, c = lane%4;
    const int row = (blockIdx.x*2 + threadIdx.x/32%2)*16*rm;
    const int col = (blockIdx.y*2 + threadIdx.x/64)*8*cn;
    if (row >= m || col >= n) {
        return;
    }
    float acc[rm][cn][4] = {};
#pragma unroll 2
    for (int r = 0; r < nr; ++r) {
        int b[cn][2];
        float sx[cn][2];
        [[maybe_unused]] float sum[cn][2];
#pragma unroll
        for (int j = 0; j < cn; ++j) {
            const int t = col + j*8;
            const int64_t p = (int64_t(r)*n + min(t + g, n - 1))*8 + c;
            b[j][0] = x[p];
            b[j][1] = x[p + 4];
#pragma unroll
            for (int z = 0; z < 2; ++z) {
                const int64_t u = int64_t(r)*n + min(t + 2*c + z, n - 1);
                sx[j][z] = xs[u];
                if constexpr (polar) {
                    sum[j][z] = sums[u];
                }
            }
        }
#pragma unroll
        for (int i = 0; i < rm; ++i) {
            const int r0 = min(row + 16*i + g, m - 1);
            const int r1 = min(row + 16*i + g + 8, m - 1);
            const int * a0 = weights + (r*m + r0)*8 + c;
            const int * a1 = weights + (r*m + r1)*8 + c;
            const float sw[2] = { ws[r*m + r0], ws[r*m + r1] };
#pragma unroll
            for (int j = 0; j < cn; ++j) {
                int d[4];
                xe_mma(d, a0[0], a1[0], a0[4], a1[4], b[j][0], b[j][1]);
#pragma unroll
                for (int z = 0; z < 4; ++z) {
                    float v = fmaf(float(d[z])*sw[z/2], sx[j][z%2], acc[i][j][z]);
                    if constexpr (polar) {
                        v = fmaf(__half2float(centers[((z < 2 ? r0 : r1)*nr + r)/8]), sum[j][z%2], v);
                    }
                    acc[i][j][z] = v;
                }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < rm; ++i) {
#pragma unroll
        for (int j = 0; j < cn; ++j) {
#pragma unroll
            for (int z = 0; z < 4; ++z) {
                const int a = row + 16*i + g + 8*(z/2);
                const int b = col + 8*j + 2*c + z%2;
                if (a < m && b < n) {
                    y[int64_t(b)*ld + a] = acc[i][j][z];
                }
            }
        }
    }
#else
    NO_DEVICE_CODE;
#endif
}

template<class block>
void launch(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const auto * a = dst->src[0];
    const auto * b = dst->src[1];
    const auto * table = ctx.xeiron_tables[a->type - GGML_TYPE_XE_T2];
    const xe_sections w = xe_storage(a);
    auto * y = static_cast<float *>(dst->data);
    const int m = int(a->ne[1]);
    const int k = int(a->ne[0]);
    const int n = int(dst->ne[1]);
    const dim3 threads(32, warps);
    const auto stream = ctx.stream();
    if (dst->op == GGML_OP_GET_ROWS) {
        const auto * ids = static_cast<const int32_t *>(b->data);
        xe_rows<block><<<unsigned((int64_t(n)*(k/256) + warps - 1)/warps), threads, 0, stream>>>(w, ids, y, table, n, m, k/256);
    } else if (!xe_reference() && (n <= 16 || ampere_mma_available(ggml_cuda_info().devices[ctx.device].cc))) {
        const auto * packed = reinterpret_cast<const uint16_t *>(table + block::entries);
        const size_t count = size_t(n)*k;
        ggml_cuda_pool_alloc<int8_t> xq(ctx.pool(), count);
        ggml_cuda_pool_alloc<float> scales(ctx.pool(), count/32*(block::polar ? 2 : 1));
        float * sums = block::polar ? scales.get() + count/32 : nullptr;
        xe_quant<<<unsigned(count/256), 256, 0, stream>>>(static_cast<const float *>(b->data), xq.get(), scales.get(), sums, n > 16 ? n : 0, k/256);
        const int sm = ggml_cuda_info().devices[ctx.device].nsm;
        const int grid = std::min(sm*6, (m + 7)/8);
        if (n == 1) {
            xe_gemv<block, 1><<<grid, 256, 0, stream>>>(w, xq.get(), scales.get(), sums, packed, y, m, n, k/256, block::polar);
        } else if (n > 16) {
            const int tile = std::min(m, std::max(1, (64*1024*1024)/k));
            ggml_cuda_pool_alloc<int4> weights(ctx.pool(), size_t(tile)*k/16);
            ggml_cuda_pool_alloc<float> ws(ctx.pool(), size_t(tile)*k/32);
            const int nr = k/32;
            for (int first = 0; first < m; ) {
                const int rows = std::min(tile, m - first);
                xe_sections base = w;
                base.first += int64_t(first)*(k/256);
                const int blocks = std::min(sm*6, (rows*nr + 255)/256);
                xe_expand<block><<<blocks, 256, 0, stream>>>(base, packed, weights.get(), ws.get(), rows, nr);
                const dim3 tiles((rows + 63)/64, (n + 63)/64);
                xe_gemm<block::polar, 2, 4><<<tiles, 128, 0, stream>>>(
                    reinterpret_cast<const int *>(weights.get()), ws.get(), block::polar ? w.centers + base.first : nullptr,
                    reinterpret_cast<const int *>(xq.get()), scales.get(), sums, y + first, rows, n, nr, m);
                first += rows;
            }
        } else if (n <= 3) {
            xe_gemv<block, 3><<<grid, 256, 0, stream>>>(w, xq.get(), scales.get(), sums, packed, y, m, n, k/256, block::polar);
        } else {
            const dim3 tiles(std::min(sm*4, (m + 15)/16), (n + 7)/8);
            xe_gemv<block, 8, 4><<<tiles, 128, 0, stream>>>(w, xq.get(), scales.get(), sums, packed, y, m, n, k/256, block::polar);
        }
    } else if (n <= 16) {
        const auto * x = static_cast<const float *>(b->data);
        const unsigned grid = (unsigned(m) + warps - 1)/warps;
        if (n == 1) {
            xe_matvec<block, 1><<<grid, threads, 0, stream>>>(w, x, y, table, m, n, k);
        } else {
            xe_matvec<block, 4><<<dim3(grid, (n + 3)/4), threads, 0, stream>>>(w, x, y, table, m, n, k);
        }
    } else {
        // Bound scratch even for the vocabulary projection. GEMM accumulates in FP32.
        const int tile = std::min(m, std::max(1, (16*1024*1024)/k));
        ggml_cuda_pool_alloc<half> x(ctx.pool(), size_t(n)*k);
        ggml_cuda_pool_alloc<half> rows(ctx.pool(), size_t(tile)*k);
        ggml_get_to_fp16_cuda(b->type)(b->data, x.get(), int64_t(n)*k, stream);
        const float alpha = 1.f, beta = 0.f;
        for (int first = 0; first < m; ) {
            const int count = std::min(tile, m - first);
            xe_sections base = w;
            base.first += int64_t(first)*(k/256);
            xe_rows<block><<<unsigned((int64_t(count)*(k/256) + warps - 1)/warps), threads, 0, stream>>>(
                base, nullptr, rows.get(), table, count, count, k/256);
            CUBLAS_CHECK(cublasGemmEx(ctx.cublas_handle(), CUBLAS_OP_T, CUBLAS_OP_N, count, n, k,
                &alpha, rows.get(), CUDA_R_16F, k, x.get(), CUDA_R_16F, k, &beta, y + first, CUDA_R_32F, m,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            first += count;
        }
    }
}

} // namespace

void ggml_cuda_xeiron(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    switch (dst->src[0]->type) {
        case GGML_TYPE_XE_T2: launch<xe_block<2, false>>(ctx, dst); break;
        case GGML_TYPE_XE_T3: launch<xe_block<3, false>>(ctx, dst); break;
        case GGML_TYPE_XE_T4: launch<xe_block<4, false>>(ctx, dst); break;
        case GGML_TYPE_XE_P4: launch<xe_block<4, true>>(ctx, dst); break;
        case GGML_TYPE_XE_P5: launch<xe_block<5, true>>(ctx, dst); break;
        case GGML_TYPE_XE_P6: launch<xe_block<6, true>>(ctx, dst); break;
        default: GGML_ABORT("unsupported XEIRON type");
    }
}
#endif
