// Hopper SM90 persistent warp-specialized W8A8 INT8 GEMM, MoE down projection,
// and vectorized per-row BF16->INT8 quantization (zero external headers).
// One producer warp feeds two 64-row WGMMA consumer warpgroups via TMA 128B swizzle.
#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cmath>
#include <cstdint>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/csrc/utils/pybind.h>

namespace {
using Address = uint32_t;

__device__ __forceinline__ void wait_phase(Address barrier, int phase) {
    asm volatile(
        "{.reg .pred p; WAIT: mbarrier.try_wait.parity.shared::cta.b64 p,[%0],%1; @!p bra WAIT;}" ::"r"(barrier),
        "r"(phase)
        : "memory");
}

__device__ __forceinline__ void load_tile(Address dest, const CUtensorMap *map, int k, int row, Address barrier) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%0],[%1,{%2,%3}],[%4];" ::"r"(dest),
        "l"(map), "r"(k), "r"(row), "r"(barrier)
        : "memory");
}

__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
    uint32_t result;
    asm("cvt.rn.bf16x2.f32 %0,%1,%2;" : "=r"(result) : "f"(hi), "f"(lo));
    return result;
}

template <int kThreads>
__global__ __launch_bounds__(kThreads) void quant_per_row_bf16_kernel(
    const __nv_bfloat16 *__restrict__ X,
    int8_t *__restrict__ Out,
    float *__restrict__ Scale,
    int M, int K) {
    const int row = blockIdx.x;
    if (row >= M)
        return;
    const int tid = threadIdx.x;
    const int k_vec = K / 8; // uint4 = 8 bf16 = 16 bytes
    const uint4 *row_in = reinterpret_cast<const uint4 *>(X + static_cast<int64_t>(row) * K);
    uint2 *row_out = reinterpret_cast<uint2 *>(Out + static_cast<int64_t>(row) * K);

    uint4 vals[4];
    float local_max = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int idx = tid + i * kThreads;
        if (idx < k_vec) {
            uint4 v = row_in[idx];
            vals[i] = v;
            const __nv_bfloat162 *p = reinterpret_cast<const __nv_bfloat162 *>(&v);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(p[j]);
                local_max = fmaxf(local_max, fmaxf(fabsf(f.x), fabsf(f.y)));
            }
        }
    }

    constexpr int kWarps = kThreads / 32;
    __shared__ float smax[kWarps];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffff, local_max, off));
    if ((tid & 31) == 0)
        smax[tid >> 5] = local_max;
    __syncthreads();
    float row_max = smax[tid & (kWarps - 1)];
#pragma unroll
    for (int off = kWarps / 2; off > 0; off >>= 1)
        row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffff, row_max, off));
    float scale = fmaxf(row_max * (1.0f / 127.0f), 1e-12f);
    float inv_s = 1.0f / scale;
    if (tid == 0)
        Scale[row] = scale;

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int idx = tid + i * kThreads;
        if (idx < k_vec) {
            const __nv_bfloat162 *p = reinterpret_cast<const __nv_bfloat162 *>(&vals[i]);
            int8_t q[8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(p[j]);
                float a = rintf(f.x * inv_s);
                float b = rintf(f.y * inv_s);
                q[2 * j] = static_cast<int8_t>(fminf(fmaxf(a, -128.0f), 127.0f));
                q[2 * j + 1] = static_cast<int8_t>(fminf(fmaxf(b, -128.0f), 127.0f));
            }
            row_out[idx] = *reinterpret_cast<const uint2 *>(q);
        }
    }
}

__device__ __forceinline__ void mma_n256(int32_t (&d)[128], uint64_t a, uint64_t b, int add) {
    asm volatile(
        "{ .reg .pred p; setp.ne.b32 p,%130,0; "
        "wgmma.mma_async.sync.aligned.m64n256k32.s32.s8.s8 {"
        "%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
        "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
        "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
        "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,"
        "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,"
        "%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,"
        "%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127"
        "},%128,%129,p; }"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
          "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]),
          "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]), "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]),
          "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]), "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31]),
          "+r"(d[32]), "+r"(d[33]), "+r"(d[34]), "+r"(d[35]), "+r"(d[36]), "+r"(d[37]), "+r"(d[38]), "+r"(d[39]),
          "+r"(d[40]), "+r"(d[41]), "+r"(d[42]), "+r"(d[43]), "+r"(d[44]), "+r"(d[45]), "+r"(d[46]), "+r"(d[47]),
          "+r"(d[48]), "+r"(d[49]), "+r"(d[50]), "+r"(d[51]), "+r"(d[52]), "+r"(d[53]), "+r"(d[54]), "+r"(d[55]),
          "+r"(d[56]), "+r"(d[57]), "+r"(d[58]), "+r"(d[59]), "+r"(d[60]), "+r"(d[61]), "+r"(d[62]), "+r"(d[63]),
          "+r"(d[64]), "+r"(d[65]), "+r"(d[66]), "+r"(d[67]), "+r"(d[68]), "+r"(d[69]), "+r"(d[70]), "+r"(d[71]),
          "+r"(d[72]), "+r"(d[73]), "+r"(d[74]), "+r"(d[75]), "+r"(d[76]), "+r"(d[77]), "+r"(d[78]), "+r"(d[79]),
          "+r"(d[80]), "+r"(d[81]), "+r"(d[82]), "+r"(d[83]), "+r"(d[84]), "+r"(d[85]), "+r"(d[86]), "+r"(d[87]),
          "+r"(d[88]), "+r"(d[89]), "+r"(d[90]), "+r"(d[91]), "+r"(d[92]), "+r"(d[93]), "+r"(d[94]), "+r"(d[95]),
          "+r"(d[96]), "+r"(d[97]), "+r"(d[98]), "+r"(d[99]), "+r"(d[100]), "+r"(d[101]), "+r"(d[102]), "+r"(d[103]),
          "+r"(d[104]), "+r"(d[105]), "+r"(d[106]), "+r"(d[107]), "+r"(d[108]), "+r"(d[109]), "+r"(d[110]), "+r"(d[111]),
          "+r"(d[112]), "+r"(d[113]), "+r"(d[114]), "+r"(d[115]), "+r"(d[116]), "+r"(d[117]), "+r"(d[118]), "+r"(d[119]),
          "+r"(d[120]), "+r"(d[121]), "+r"(d[122]), "+r"(d[123]), "+r"(d[124]), "+r"(d[125]), "+r"(d[126]), "+r"(d[127])
        : "l"(a), "l"(b), "r"(add)
        : "memory");
}

__device__ __forceinline__ void mma_n128(int32_t (&d)[64], uint64_t a, uint64_t b, int add) {
    asm volatile(
        "{ .reg .pred p; setp.ne.b32 p,%66,0; "
        "wgmma.mma_async.sync.aligned.m64n128k32.s32.s8.s8 {"
        "%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
        "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
        "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63"
        "},%64,%65,p; }"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
          "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]),
          "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]), "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]),
          "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]), "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31]),
          "+r"(d[32]), "+r"(d[33]), "+r"(d[34]), "+r"(d[35]), "+r"(d[36]), "+r"(d[37]), "+r"(d[38]), "+r"(d[39]),
          "+r"(d[40]), "+r"(d[41]), "+r"(d[42]), "+r"(d[43]), "+r"(d[44]), "+r"(d[45]), "+r"(d[46]), "+r"(d[47]),
          "+r"(d[48]), "+r"(d[49]), "+r"(d[50]), "+r"(d[51]), "+r"(d[52]), "+r"(d[53]), "+r"(d[54]), "+r"(d[55]),
          "+r"(d[56]), "+r"(d[57]), "+r"(d[58]), "+r"(d[59]), "+r"(d[60]), "+r"(d[61]), "+r"(d[62]), "+r"(d[63])
        : "l"(a), "l"(b), "r"(add)
        : "memory");
}

template <int BN, bool SbIsBF16>
__device__ __forceinline__ void write_scaled_tile(
    int32_t (&d)[BN / 2],
    uint4 *out_base,
    Address buffer,
    int rows,
    int idx,
    int group,
    const CUtensorMap *output,
    int row0,
    int col0,
    int N,
    const float *sa,
    const void *sb_base) {
    constexpr int kChunks = BN / 64;
    const int warp = idx / 32;
    const int lane = idx % 32;
    const int r0 = warp * 16 + lane / 4;
    const int r1 = r0 + 8;
    const int c_lane = (lane % 4) * 2;
    const float sa0 = (r0 < rows) ? sa[row0 + r0] : 0.0f;
    const float sa1 = (r1 < rows) ? sa[row0 + r1] : 0.0f;
    const int st_row = warp * 16 + idx % 16;
    const int st_v = (idx / 16) % 2;

    auto load_sb = [&](int col) -> float {
        if constexpr (SbIsBF16)
            return __bfloat162float(static_cast<const __nv_bfloat16 *>(sb_base)[col]);
        else
            return static_cast<const float *>(sb_base)[col];
    };

#pragma unroll
    for (int chunk = 0; chunk < kChunks; ++chunk) {
        if (idx == 0)
            asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
        asm volatile("bar.sync %0,128;" ::"r"(group + 1) : "memory");
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int i = chunk * 32 + j * 8;
            int col_a = col0 + chunk * 64 + j * 16 + c_lane;
            int col_b = col_a + 8;
            float sba0 = load_sb(col_a), sba1 = load_sb(col_a + 1);
            float sbb0 = load_sb(col_b), sbb1 = load_sb(col_b + 1);
            uint32_t p0 = pack_bf16(float(d[i + 0]) * sa0 * sba0, float(d[i + 1]) * sa0 * sba1);
            uint32_t p1 = pack_bf16(float(d[i + 2]) * sa1 * sba0, float(d[i + 3]) * sa1 * sba1);
            uint32_t p2 = pack_bf16(float(d[i + 4]) * sa0 * sbb0, float(d[i + 5]) * sa0 * sbb1);
            uint32_t p3 = pack_bf16(float(d[i + 6]) * sa1 * sbb0, float(d[i + 7]) * sa1 * sbb1);
            Address dest = buffer + 16 * (st_row * 8 + ((2 * j + st_v) ^ (st_row % 8)));
            asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0],{%1,%2,%3,%4};" ::"r"(dest),
                         "r"(p0), "r"(p1), "r"(p2), "r"(p3)
                         : "memory");
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        asm volatile("bar.sync %0,128;" ::"r"(group + 1) : "memory");
        if (rows >= 64) {
            if (idx == 0) {
                asm volatile(
                    "cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0,{0,%1,%2}],[%3];" ::"l"(output),
                    "r"(col0 / 64 + chunk), "r"(row0), "r"(buffer)
                    : "memory");
                asm volatile("cp.async.bulk.commit_group;" ::: "memory");
            }
        } else {
            int row_stride_u4 = N / 8;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                int r = idx / 8 + j * 16, col = idx % 8;
                uint4 data;
                Address src = buffer + 16 * (r * 8 + (col ^ (r % 8)));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3},[%4];"
                             : "=r"(data.x), "=r"(data.y), "=r"(data.z), "=r"(data.w)
                             : "r"(src)
                             : "memory");
                if (r < rows)
                    out_base[r * row_stride_u4 + chunk * 8 + col] = data;
            }
        }
    }
}

template <int BN, int kStages, bool SbIsBF16>
__global__ __launch_bounds__(384, 1) void hopper_int8_gemm(
    const __grid_constant__ CUtensorMap a_map,
    const __grid_constant__ CUtensorMap b_map,
    const __grid_constant__ CUtensorMap out_map,
    const float *__restrict__ sa,
    const void *__restrict__ sb,
    uint4 *__restrict__ out,
    int M, int N, int K) {
    constexpr int kBM = 128, kBK = 128;
    constexpr int kABytes = kBM * kBK;
    constexpr int kBBytes = BN * kBK;
    constexpr int kStageBytes = kABytes + kBBytes;
    constexpr int kStoreBytes = 64 * 64 * 2;

    extern __shared__ __align__(1024) unsigned char sm[];
    const Address base = __cvta_generic_to_shared(sm);
    const Address stores = base + kStages * kStageBytes;
    const Address ready = stores + 2 * kStoreBytes;
    const Address done = ready + kStages * 8;

    const int group = threadIdx.x / 128;
    const int idx = threadIdx.x % 128;
    if (threadIdx.x == 256) {
#pragma unroll
        for (int i = 0; i < kStages; ++i) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" ::"r"(ready + i * 8));
            asm volatile("mbarrier.init.shared::cta.b64 [%0],256;" ::"r"(done + i * 8));
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();

    const int grid_m = (M + kBM - 1) / kBM;
    const int grid_n = N / BN;
    const int total_tiles = grid_m * grid_n;
    const int k_iters = K / kBK;
    constexpr int GROUP_M = 8;
    const int num_pid_in_group = GROUP_M * grid_n;

    auto decode_tile = [&](int work, int &m0, int &n0) {
        int group_id = work / num_pid_in_group;
        int first_m = group_id * GROUP_M;
        int group_size_m = min(grid_m - first_m, GROUP_M);
        int rem = work % num_pid_in_group;
        int tm = first_m + (rem % group_size_m);
        int tn = rem / group_size_m;
        m0 = tm * kBM;
        n0 = tn * BN;
    };

    int stage = 0, phase = 0;
    if (group == 2) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
        if (idx != 0)
            return;
        for (int work = blockIdx.x; work < total_tiles; work += gridDim.x) {
            int m0, n0;
            decode_tile(work, m0, n0);
            for (int ki = 0; ki < k_iters; ++ki) {
                int k = ki * kBK;
                Address addr = base + stage * kStageBytes;
                Address bar = ready + stage * 8;
                wait_phase(done + stage * 8, phase ^ 1);
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;" ::"r"(bar), "r"(kStageBytes)
                             : "memory");
                load_tile(addr, &a_map, k, m0, bar);
                load_tile(addr + kABytes, &b_map, k, n0, bar);
                stage = (stage + 1) % kStages;
                phase ^= int(stage == 0);
            }
        }
    } else {
        if constexpr (BN == 256)
            asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");
        else
            asm volatile("setmaxnreg.inc.sync.aligned.u32 168;" ::: "memory");

        for (int work = blockIdx.x; work < total_tiles; work += gridDim.x) {
            int m0, n0;
            decode_tile(work, m0, n0);
            int row = m0 + group * 64;
            int32_t d[BN / 2];
            asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
            for (int ki = 0; ki < k_iters; ++ki) {
                wait_phase(ready + stage * 8, phase);
                uint64_t desc_a = 0x4000004000000000ull | ((base + stage * kStageBytes + group * (64 * kBK)) >> 4);
                uint64_t desc_b = 0x4000004000000000ull | ((base + stage * kStageBytes + kABytes) >> 4);
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    if constexpr (BN == 256)
                        mma_n256(d, desc_a + t * 2, desc_b + t * 2, ki | t);
                    else
                        mma_n128(d, desc_a + t * 2, desc_b + t * 2, ki | t);
                }
                asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
                if (ki > 0) {
                    asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
                    int prev = stage ? (stage - 1) : (kStages - 1);
                    asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" ::"r"(done + prev * 8) : "memory");
                }
                if (ki == k_iters - 1) {
                    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
                    asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" ::"r"(done + stage * 8) : "memory");
                }
                stage = (stage + 1) % kStages;
                phase ^= int(stage == 0);
            }
            if (row < M) {
                write_scaled_tile<BN, SbIsBF16>(
                    d, out + (static_cast<int64_t>(row) * N + n0) / 8,
                    stores + group * kStoreBytes,
                    M - row, idx, group, &out_map, row, n0, N, sa, sb);
            }
        }
        if (idx == 0)
            asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
    }
}

// Persistent Hopper SM90 W8A8 MoE down projection (K=512, N=2048, 256 experts, BM=128, BN=256).
template <bool SbIsBF16>
__global__ __launch_bounds__(384, 1) void hopper_down_int8(
    const __grid_constant__ CUtensorMap input,
    const __grid_constant__ CUtensorMap weight,
    const __grid_constant__ CUtensorMap output,
    const float *__restrict__ sa,
    const void *__restrict__ sb,
    const int *__restrict__ ends,
    const int *__restrict__ tiles,
    uint4 *__restrict__ out,
    int max_tiles) {
    constexpr int kStages = 4;
    constexpr int kBM = 128, kBN = 256, kBK = 128;
    constexpr int kABytes = kBM * kBK;
    constexpr int kBBytes = kBN * kBK;
    constexpr int kStageBytes = kABytes + kBBytes;
    constexpr int kStoreBytes = 64 * 64 * 2;

    extern __shared__ __align__(1024) unsigned char sm[];
    const Address base = __cvta_generic_to_shared(sm);
    const Address stores = base + kStages * kStageBytes;
    const Address ready = stores + 2 * kStoreBytes;
    const Address done = ready + kStages * 8;

    const int group = threadIdx.x / 128;
    const int idx = threadIdx.x % 128;
    if (threadIdx.x == 256) {
#pragma unroll
        for (int i = 0; i < kStages; ++i) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" ::"r"(ready + i * 8));
            asm volatile("mbarrier.init.shared::cta.b64 [%0],256;" ::"r"(done + i * 8));
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();

    const int count = tiles[max_tiles] * 8;
    int stage = 0, phase = 0;
    if (group == 2) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
        if (idx != 0)
            return;
        for (int work = blockIdx.x; work < count; work += gridDim.x) {
            int entry = tiles[work / 8];
            int expert = entry & 255;
            int m0 = entry >> 8;
            int n0 = (work % 8) * 256;
#pragma unroll
            for (int ki = 0; ki < 4; ++ki) {
                int k = ki * kBK;
                Address addr = base + stage * kStageBytes;
                Address bar = ready + stage * 8;
                wait_phase(done + stage * 8, phase ^ 1);
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;" ::"r"(bar), "r"(kStageBytes)
                             : "memory");
                load_tile(addr, &input, k, m0, bar);
                load_tile(addr + kABytes, &weight, k, expert * 2048 + n0, bar);
                stage = (stage + 1) % kStages;
                phase ^= int(stage == 0);
            }
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");
        for (int work = blockIdx.x; work < count; work += gridDim.x) {
            int entry = tiles[work / 8];
            int expert = entry & 255;
            int row = (entry >> 8) + group * 64;
            int n0 = (work % 8) * 256;
            int end = ends[expert];
            int32_t d[128];
            asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
            for (int ki = 0; ki < 4; ++ki) {
                wait_phase(ready + stage * 8, phase);
                uint64_t desc_a = 0x4000004000000000ull | ((base + stage * kStageBytes + group * (64 * kBK)) >> 4);
                uint64_t desc_b = 0x4000004000000000ull | ((base + stage * kStageBytes + kABytes) >> 4);
#pragma unroll
                for (int t = 0; t < 4; ++t)
                    mma_n256(d, desc_a + t * 2, desc_b + t * 2, ki | t);
                asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
                if (ki > 0) {
                    asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
                    int prev = stage ? (stage - 1) : (kStages - 1);
                    asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" ::"r"(done + prev * 8) : "memory");
                }
                if (ki == 3) {
                    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
                    asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" ::"r"(done + stage * 8) : "memory");
                }
                stage = (stage + 1) % kStages;
                phase ^= int(stage == 0);
            }
            if (row < end) {
                const void *sb_expert = SbIsBF16
                    ? static_cast<const void *>(static_cast<const __nv_bfloat16 *>(sb) + expert * 2048)
                    : static_cast<const void *>(static_cast<const float *>(sb) + expert * 2048);
                write_scaled_tile<256, SbIsBF16>(
                    d, out + (static_cast<int64_t>(row) * 2048 + n0) / 8,
                    stores + group * kStoreBytes,
                    end - row, idx, group, &output, row, n0, 2048, sa, sb_expert);
            }
        }
        if (idx == 0)
            asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
    }
}

void encode_i8(CUtensorMap &map, void *ptr, int rows, int K, int tile_rows) {
    cuuint64_t dims[2] = {static_cast<cuuint64_t>(K), static_cast<cuuint64_t>(rows)};
    cuuint64_t strides[1] = {static_cast<cuuint64_t>(K)};
    cuuint32_t box[2] = {128, static_cast<cuuint32_t>(tile_rows)};
    cuuint32_t elem[2] = {1, 1};
    auto res = cuTensorMapEncodeTiled(&map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, ptr, dims, strides, box, elem,
                                      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                      CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(res == CUDA_SUCCESS, "Qwen4 int8 tensor map error ", int(res));
}

void encode_bf16_out(CUtensorMap &map, void *ptr, int rows, int N) {
    cuuint64_t shape[3] = {64, static_cast<cuuint64_t>(N / 64), static_cast<cuuint64_t>(rows)};
    cuuint64_t pitch[2] = {128, static_cast<cuuint64_t>(N * 2)};
    cuuint32_t box[3] = {64, 1, 64}, step[3] = {1, 1, 1};
    auto res = cuTensorMapEncodeTiled(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, ptr, shape, pitch, box, step,
                                      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                      CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(res == CUDA_SUCCESS, "Qwen4 bf16 output tensor map error ", int(res));
}

std::tuple<at::Tensor, at::Tensor> quant_per_row(const at::Tensor &x) {
    int M = static_cast<int>(x.size(0));
    int K = static_cast<int>(x.size(1));
    TORCH_CHECK(K % 8 == 0 && K <= 8192, "Unsupported K for CUDA quant_per_row: ", K);
    auto out = at::empty({M, K}, x.options().dtype(at::kChar));
    auto scale = at::empty({M}, x.options().dtype(at::kFloat));
    auto stream = c10::cuda::getCurrentCUDAStream();
    if (K <= 4096) {
        quant_per_row_bf16_kernel<128><<<M, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16 *>(x.data_ptr()),
            out.data_ptr<int8_t>(), scale.data_ptr<float>(), M, K);
    } else {
        quant_per_row_bf16_kernel<256><<<M, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16 *>(x.data_ptr()),
            out.data_ptr<int8_t>(), scale.data_ptr<float>(), M, K);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out, scale};
}

template <int BN, int kStages, bool SbIsBF16>
void launch_dense(const at::Tensor &a, const at::Tensor &b, const at::Tensor &sa, const at::Tensor &sb, at::Tensor &out,
                  int blocks) {
    int M = static_cast<int>(a.size(0));
    int K = static_cast<int>(a.size(1));
    int N = static_cast<int>(b.size(0));
    constexpr int kShared = kStages * (128 + BN) * 128 + 2 * 64 * 64 * 2 + 2 * kStages * 8;
    CUtensorMap a_map, b_map, out_map;
    encode_i8(a_map, a.data_ptr(), M, K, 128);
    encode_i8(b_map, b.data_ptr(), N, K, BN);
    encode_bf16_out(out_map, out.data_ptr(), M, N);
    auto fn = hopper_int8_gemm<BN, kStages, SbIsBF16>;
    int grid_tiles = ((M + 127) / 128) * (N / BN);
    int grid = blocks < grid_tiles ? blocks : grid_tiles;
    fn<<<grid, 384, kShared, c10::cuda::getCurrentCUDAStream()>>>(
        a_map, b_map, out_map, sa.data_ptr<float>(), sb.data_ptr(), static_cast<uint4 *>(out.data_ptr()), M, N, K);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

at::Tensor int8_gemm(const at::Tensor &a, const at::Tensor &b, const at::Tensor &sa, const at::Tensor &sb, int blocks) {
    int M = static_cast<int>(a.size(0));
    int N = static_cast<int>(b.size(0));
    auto out = at::empty({M, N}, a.options().dtype(at::kBFloat16));
    bool sb_bf16 = sb.scalar_type() == at::kBFloat16;
    bool use_256 = (N % 256 == 0) && (M >= 1024 || (M >= 512 && N >= 4096));
    if (use_256) {
        if (sb_bf16)
            launch_dense<256, 4, true>(a, b, sa, sb, out, blocks);
        else
            launch_dense<256, 4, false>(a, b, sa, sb, out, blocks);
    } else {
        if (sb_bf16)
            launch_dense<128, 5, true>(a, b, sa, sb, out, blocks);
        else
            launch_dense<128, 5, false>(a, b, sa, sb, out, blocks);
    }
    return out;
}

void down_int8(const at::Tensor &act_i8, const at::Tensor &act_s, const at::Tensor &weight_i8,
               const at::Tensor &weight_s, const at::Tensor &ends, const at::Tensor &tiles, at::Tensor out, int blocks,
               int max_tiles) {
    int total_rows = static_cast<int>(act_i8.size(0));
    constexpr int kStages = 4;
    constexpr int kShared = kStages * (128 + 256) * 128 + 2 * 64 * 64 * 2 + 2 * kStages * 8;
    CUtensorMap a_map, b_map, out_map;
    encode_i8(a_map, act_i8.data_ptr(), total_rows, 512, 128);
    encode_i8(b_map, weight_i8.data_ptr(), 256 * 2048, 512, 256);
    encode_bf16_out(out_map, out.data_ptr(), total_rows, 2048);
    if (weight_s.scalar_type() == at::kBFloat16) {
        hopper_down_int8<true><<<blocks, 384, kShared, c10::cuda::getCurrentCUDAStream()>>>(
            a_map, b_map, out_map, act_s.data_ptr<float>(), weight_s.data_ptr(), ends.data_ptr<int>(),
            tiles.data_ptr<int>(), static_cast<uint4 *>(out.data_ptr()), max_tiles);
    } else {
        hopper_down_int8<false><<<blocks, 384, kShared, c10::cuda::getCurrentCUDAStream()>>>(
            a_map, b_map, out_map, act_s.data_ptr<float>(), weight_s.data_ptr(), ends.data_ptr<int>(),
            tiles.data_ptr<int>(), static_cast<uint4 *>(out.data_ptr()), max_tiles);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// =========================================================================
// Fused MoE Router: FP32 softmax + top-8 + optional renorm for E=256
// =========================================================================
__global__ void __launch_bounds__(128) router_softmax_topk_256_8_kernel(
    const __nv_bfloat16 *__restrict__ logits,
    __nv_bfloat16 *__restrict__ topk_weights,
    int64_t *__restrict__ topk_indices,
    int M,
    bool norm_topk_prob) {
    int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= M)
        return;

    const uint4 *row_ptr = reinterpret_cast<const uint4 *>(logits + static_cast<int64_t>(row) * 256);
    uint4 raw = row_ptr[lane];
    const __nv_bfloat16 *vals_bf = reinterpret_cast<const __nv_bfloat16 *>(&raw);

    float v[8];
    float local_max = -INFINITY;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = __bfloat162float(vals_bf[i]);
        local_max = fmaxf(local_max, v[i]);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffff, local_max, off));

    float local_sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = expf(v[i] - local_max);
        local_sum += v[i];
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        local_sum += __shfl_xor_sync(0xffffffff, local_sum, off);
    float inv_sum = 1.0f / local_sum;
#pragma unroll
    for (int i = 0; i < 8; ++i)
        v[i] *= inv_sum;

    float top_w[8];
    int top_i[8];
    float top_sum = 0.0f;
    int base_idx = lane * 8;

#pragma unroll
    for (int k = 0; k < 8; ++k) {
        float best_v = -1.0f;
        int best_idx = 256;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (v[i] > best_v) {
                best_v = v[i];
                best_idx = base_idx + i;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffff, best_v, off);
            int oi = __shfl_xor_sync(0xffffffff, best_idx, off);
            if (ov > best_v || (ov == best_v && oi < best_idx)) {
                best_v = ov;
                best_idx = oi;
            }
        }
        if (best_idx >= 256) {
            best_idx = k;
            best_v = 0.0f;
        }
        top_w[k] = best_v;
        top_i[k] = best_idx;
        top_sum += best_v;
        if (best_idx >= base_idx && best_idx < base_idx + 8)
            v[best_idx - base_idx] = -2.0f;
    }

    if (lane < 8) {
        float w = norm_topk_prob ? (top_sum > 0.0f ? top_w[lane] / top_sum : 0.125f) : top_w[lane];
        topk_weights[static_cast<int64_t>(row) * 8 + lane] = __float2bfloat16(w);
        topk_indices[static_cast<int64_t>(row) * 8 + lane] = static_cast<int64_t>(top_i[lane]);
    }
}

std::tuple<at::Tensor, at::Tensor> router_topk_256_8(const at::Tensor &logits, bool norm_topk_prob) {
    int M = static_cast<int>(logits.size(0));
    auto w = at::empty({M, 8}, logits.options());
    auto idx = at::empty({M, 8}, logits.options().dtype(at::kLong));
    int blocks = (M + 3) / 4;
    router_softmax_topk_256_8_kernel<<<blocks, 128, 0, c10::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __nv_bfloat16 *>(logits.data_ptr()),
        reinterpret_cast<__nv_bfloat16 *>(w.data_ptr()),
        idx.data_ptr<int64_t>(), M, norm_topk_prob);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {w, idx};
}

// =========================================================================
// Vectorized 4-warp HyperConnection grouped RMSNorm + block_inject_weight (D=2048, C=4 -> 8192)
// =========================================================================
template <bool InjIsInt8, bool ScaleIsBF16>
__global__ void __launch_bounds__(128) hc_norm_inject_8192_kernel(
    const __nv_bfloat16 *__restrict__ X,
    const __nv_bfloat16 *__restrict__ NormW,
    const void *__restrict__ InjW,
    const void *__restrict__ InjS,
    __nv_bfloat16 *__restrict__ OutNorm,
    __nv_bfloat16 *__restrict__ OutInj,
    int L,
    float eps) {
    int row = blockIdx.x;
    if (row >= L)
        return;
    int g = threadIdx.x >> 5;   // 0..3 (each warp handles 1 stream of 2048 bf16!)
    int lane = threadIdx.x & 31;

    const int stream_off = g * 2048;
    const uint4 *x_ptr = reinterpret_cast<const uint4 *>(X + static_cast<int64_t>(row) * 8192 + stream_off);
    const uint4 *nw_ptr = reinterpret_cast<const uint4 *>(NormW + stream_off);
    uint4 *out_ptr = reinterpret_cast<uint4 *>(OutNorm + static_cast<int64_t>(row) * 8192 + stream_off);

    // Each lane loads 8 uint4 = 64 bf16 (32 * 64 = 2048)
    uint4 xv[8];
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint4 v = x_ptr[i * 32 + lane];
        xv[i] = v;
        const __nv_bfloat162 *p = reinterpret_cast<const __nv_bfloat162 *>(&v);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(p[j]);
            ss = fmaf(f.x, f.x, ss);
            ss = fmaf(f.y, f.y, ss);
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        ss += __shfl_xor_sync(0xffffffff, ss, off);
    float rrms = rsqrtf(ss * (1.0f / 2048.0f) + eps);

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int vec_idx = i * 32 + lane;
        uint4 nw = nw_ptr[vec_idx];
        const __nv_bfloat162 *xp = reinterpret_cast<const __nv_bfloat162 *>(&xv[i]);
        const __nv_bfloat162 *np = reinterpret_cast<const __nv_bfloat162 *>(&nw);
        __nv_bfloat162 yp[4];
        float yf[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __bfloat1622float2(xp[j]);
            float2 nf = __bfloat1622float2(np[j]);
            __nv_bfloat162 yb = __floats2bfloat162_rn(xf.x * rrms * (1.0f + nf.x), xf.y * rrms * (1.0f + nf.y));
            yp[j] = yb;
            float2 yr = __bfloat1622float2(yb);
            yf[2 * j] = yr.x;
            yf[2 * j + 1] = yr.y;
        }
        out_ptr[vec_idx] = *reinterpret_cast<const uint4 *>(yp);

        if constexpr (InjIsInt8) {
            const int8_t *iw_base = static_cast<const int8_t *>(InjW) + stream_off + vec_idx * 8;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint2 wraw = *reinterpret_cast<const uint2 *>(iw_base + k * 8192);
                const int8_t *wb = reinterpret_cast<const int8_t *>(&wraw);
#pragma unroll
                for (int m = 0; m < 8; ++m)
                    acc[k] = fmaf(yf[m], float(wb[m]), acc[k]);
            }
        } else {
            const __nv_bfloat16 *iw_base = static_cast<const __nv_bfloat16 *>(InjW) + stream_off + vec_idx * 8;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint4 wraw = *reinterpret_cast<const uint4 *>(iw_base + k * 8192);
                const __nv_bfloat162 *wp = reinterpret_cast<const __nv_bfloat162 *>(&wraw);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 wf = __bfloat1622float2(wp[j]);
                    acc[k] = fmaf(yf[2 * j], wf.x, acc[k]);
                    acc[k] = fmaf(yf[2 * j + 1], wf.y, acc[k]);
                }
            }
        }
    }

    __shared__ float sAcc[4][4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            acc[k] += __shfl_xor_sync(0xffffffff, acc[k], off);
        if (lane == 0)
            sAcc[g][k] = acc[k];
    }
    __syncthreads();
    if (threadIdx.x < 4) {
        int k = threadIdx.x;
        float tot = sAcc[0][k] + sAcc[1][k] + sAcc[2][k] + sAcc[3][k];
        if constexpr (InjIsInt8) {
            float sc = ScaleIsBF16
                ? __bfloat162float(static_cast<const __nv_bfloat16 *>(InjS)[k])
                : static_cast<const float *>(InjS)[k];
            tot *= sc;
        }
        OutInj[static_cast<int64_t>(row) * 4 + k] = __float2bfloat16(2.0f / (1.0f + expf(-tot * 0.25f)));
    }
}

std::tuple<at::Tensor, at::Tensor> hc_norm_inject(
    const at::Tensor &x, const at::Tensor &norm_w, const at::Tensor &inj_w,
    const c10::optional<at::Tensor> &inj_s, double eps) {
    int L = static_cast<int>(x.size(0));
    auto out_norm = at::empty_like(x);
    auto out_inj = at::empty({L, 4}, x.options());
    auto stream = c10::cuda::getCurrentCUDAStream();
    if (inj_s.has_value() && inj_s->defined()) {
        if (inj_s->scalar_type() == at::kBFloat16) {
            hc_norm_inject_8192_kernel<true, true><<<L, 128, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16 *>(x.data_ptr()),
                reinterpret_cast<const __nv_bfloat16 *>(norm_w.data_ptr()),
                inj_w.data_ptr(), inj_s->data_ptr(),
                reinterpret_cast<__nv_bfloat16 *>(out_norm.data_ptr()),
                reinterpret_cast<__nv_bfloat16 *>(out_inj.data_ptr()), L, float(eps));
        } else {
            hc_norm_inject_8192_kernel<true, false><<<L, 128, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16 *>(x.data_ptr()),
                reinterpret_cast<const __nv_bfloat16 *>(norm_w.data_ptr()),
                inj_w.data_ptr(), inj_s->data_ptr(),
                reinterpret_cast<__nv_bfloat16 *>(out_norm.data_ptr()),
                reinterpret_cast<__nv_bfloat16 *>(out_inj.data_ptr()), L, float(eps));
        }
    } else {
        hc_norm_inject_8192_kernel<false, false><<<L, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16 *>(x.data_ptr()),
            reinterpret_cast<const __nv_bfloat16 *>(norm_w.data_ptr()),
            inj_w.data_ptr(), nullptr,
            reinterpret_cast<__nv_bfloat16 *>(out_norm.data_ptr()),
            reinterpret_cast<__nv_bfloat16 *>(out_inj.data_ptr()), L, float(eps));
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out_norm, out_inj};
}
void init_smem_attrs() {
    constexpr int kShared256 = 4 * (128 + 256) * 128 + 2 * 64 * 64 * 2 + 2 * 4 * 8;
    constexpr int kShared128 = 5 * (128 + 128) * 128 + 2 * 64 * 64 * 2 + 2 * 5 * 8;
    C10_CUDA_CHECK(cudaFuncSetAttribute(hopper_int8_gemm<256, 4, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, kShared256));
    C10_CUDA_CHECK(cudaFuncSetAttribute(hopper_int8_gemm<256, 4, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, kShared256));
    C10_CUDA_CHECK(cudaFuncSetAttribute(hopper_int8_gemm<128, 5, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, kShared128));
    C10_CUDA_CHECK(cudaFuncSetAttribute(hopper_int8_gemm<128, 5, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, kShared128));
    C10_CUDA_CHECK(cudaFuncSetAttribute(hopper_down_int8<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, kShared256));
    C10_CUDA_CHECK(cudaFuncSetAttribute(hopper_down_int8<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, kShared256));
}
} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    init_smem_attrs();
    m.def("quant_per_row", &quant_per_row);
    m.def("int8_gemm", &int8_gemm);
    m.def("down_int8", &down_int8);
    m.def("router_topk_256_8", &router_topk_256_8);
    m.def("hc_norm_inject", &hc_norm_inject);
}
