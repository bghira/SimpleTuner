// Qwen4 frozen BF16 experts. Each persistent CTA owns a 128 x 256 output tile.
// One producer warp feeds two 64-row WGMMA consumers with a common weight tile.
#include <ATen/core/Tensor.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>
#include <cuda.h>
#include <cuda_runtime.h>
#include <torch/csrc/utils/pybind.h>

namespace {
constexpr int kStages = 4;
constexpr int kStageBytes = (128 + 256) * 64 * 2;
constexpr int kStoreBytes = 64 * 64 * 2;
constexpr int kShared = kStages * kStageBytes + 4 * kStoreBytes + 2 * kStages * 8;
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

__device__ __forceinline__ uint32_t pack(float lo, float hi) {
    uint32_t result;
    asm("cvt.rn.bf16x2.f32 %0,%1,%2;" : "=r"(result) : "f"(hi), "f"(lo));
    return result;
}

// One m64n256 accumulator holds 128 FP32 registers per thread.
__device__ __forceinline__ void mma(float (&d)[128], uint64_t a, uint64_t b, int add) {
    asm volatile(
        "{ .reg .pred p; setp.ne.b32 p,%130,0; "
        "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {"
        "%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
        "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
        "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
        "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,"
        "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,"
        "%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,"
        "%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127"
        "},%128,%129,p,1,1,0,0; }"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]),
          "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]),
          "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),
          "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]),
          "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]),
          "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]),
          "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]),
          "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]),
          "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]),
          "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]),
          "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]),
          "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]),
          "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]),
          "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]),
          "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]),
          "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]),
          "+f"(d[126]), "+f"(d[127])
        : "l"(a), "l"(b), "r"(add)
        : "memory");
}

__device__ __forceinline__ void write_tile(float (&d)[128], uint4 *out, Address scratch, int rows, int idx, int group,
                                           const CUtensorMap *output, int row0, int col0) {
    const int row = idx / 32 * 16 + idx % 16;
    const int v = (idx / 16) % 2;
// Double buffer full tiles. Partial tiles cannot use TMA across the next expert's rows.
#pragma unroll
    for (int chunk = 0; chunk < 4; ++chunk) {
        if (idx == 0) {
            if (rows >= 64)
                asm volatile("cp.async.bulk.wait_group.read 1;" ::: "memory");
            else
                asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
        }
        Address buffer = scratch + (chunk % 2) * kStoreBytes;
        asm volatile("bar.sync %0,128;" ::"r"(group + 1) : "memory");
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int i = chunk * 32 + j * 8;
            Address dest = buffer + 16 * (row * 8 + ((2 * j + v) ^ (row % 8)));
            asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0],{%1,%2,%3,%4};" ::"r"(dest),
                         "r"(pack(d[i], d[i + 1])), "r"(pack(d[i + 2], d[i + 3])), "r"(pack(d[i + 4], d[i + 5])),
                         "r"(pack(d[i + 6], d[i + 7]))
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
                    out[r * 256 + chunk * 8 + col] = data;
            }
        }
    }
}

__global__ __launch_bounds__(288) void hopper_down(const __grid_constant__ CUtensorMap input,
                                                   const __grid_constant__ CUtensorMap weight,
                                                   const __grid_constant__ CUtensorMap output, const int *ends,
                                                   const int *tiles, uint4 *out, int max_tiles) {
    extern __shared__ __align__(1024) unsigned char sm[];
    const Address base = __cvta_generic_to_shared(sm);
    const Address stores = base + kStages * kStageBytes;
    const Address ready = stores + 4 * kStoreBytes, done = ready + kStages * 8;
    const int group = __shfl_sync(0xffffffff, threadIdx.x / 128, 0), idx = threadIdx.x % 128;
    if (threadIdx.x == 256) {
#pragma unroll
        for (int i = 0; i < kStages; i++) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" ::"r"(ready + i * 8));
            asm volatile("mbarrier.init.shared::cta.b64 [%0],256;" ::"r"(done + i * 8));
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();
    // Eight column tiles for each entry in the device-built expert row map.
    const int count = tiles[max_tiles] * 8;
    int stage = 0, phase = 0;
    if (group == 2) {
        if (idx != 0)
            return;
        for (int work = blockIdx.x; work < count; work += gridDim.x) {
            int entry = tiles[work / 8], expert = entry & 255, row = entry >> 8, n = work % 8 * 256;
#pragma unroll
            for (int k = 0; k < 512; k += 64) {
                Address addr = base + stage * kStageBytes, bar = ready + stage * 8;
                wait_phase(done + stage * 8, phase ^ 1);
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;" ::"r"(bar), "r"(kStageBytes)
                             : "memory");
                load_tile(addr, &input, k, row, bar);
                load_tile(addr + 128 * 128, &weight, k, expert * 2048 + n, bar);
                stage = (stage + 1) % kStages;
                phase ^= int(stage == 0);
            }
        }
    } else {
        for (int work = blockIdx.x; work < count; work += gridDim.x) {
            int entry = tiles[work / 8], row = (entry >> 8) + group * 64, n = work % 8 * 256;
            int end = ends[entry & 255];
            float d[128] = {};
            asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll 2
            for (int k = 0; k < 512; k += 64) {
                wait_phase(ready + stage * 8, phase);
                // K-major, 128-byte swizzle, 1024-byte stride in 16-byte units.
                uint64_t desc = 0x4000004000000000ull | ((base + stage * kStageBytes) >> 4);
#pragma unroll
                for (int t = 0; t < 4; t++)
                    mma(d, desc + group * 512 + t * 2, desc + 1024 + t * 2, k + t);
                asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
                // All 256 consumers release the previous stage, including inactive tail rows.
                if (k) {
                    asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
                    asm volatile(
                        "mbarrier.arrive.shared::cta.b64 _,[%0];" ::"r"(done + 8 * (stage ? stage - 1 : kStages - 1))
                        : "memory");
                }
                if (k == 448) {
                    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
                    asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" ::"r"(done + 8 * stage) : "memory");
                }
                stage = (stage + 1) % kStages;
                phase ^= int(stage == 0);
            }
            if (row < end)
                write_tile(d, out + row * 256 + n / 8, stores + group * 2 * kStoreBytes, end - row, idx, group,
                           &output, row, n);
        }
        if (idx == 0)
            asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
    }
}

void encode(CUtensorMap &map, void *ptr, int rows, int tile) {
    cuuint64_t dims[2] = {512, static_cast<cuuint64_t>(rows)}, strides[1] = {1024};
    cuuint32_t box[2] = {64, static_cast<cuuint32_t>(tile)}, elem[2] = {1, 1};
    auto result = cuTensorMapEncodeTiled(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, ptr, dims, strides, box, elem,
                                         CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                         CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(result == CUDA_SUCCESS, "Qwen4 input tensor map error ", int(result));
}

void down(const at::Tensor &input, const at::Tensor &weight, const at::Tensor &ends, const at::Tensor &tiles,
          at::Tensor out, int blocks, int max_tiles) {
    const int total_rows = static_cast<int>(input.size(0));
    CUtensorMap a, b, c;
    encode(a, input.data_ptr(), total_rows, 128);
    encode(b, weight.data_ptr(), 256 * 2048, 256);
    cuuint64_t shape[3] = {64, 32, static_cast<cuuint64_t>(total_rows)}, pitch[2] = {128, 4096};
    cuuint32_t box[3] = {64, 1, 64}, step[3] = {1, 1, 1};
    auto result = cuTensorMapEncodeTiled(&c, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, out.data_ptr(), shape, pitch, box,
                                         step, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                         CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(result == CUDA_SUCCESS, "Qwen4 output tensor map error ", int(result));
    hopper_down<<<blocks, 288, kShared, c10::cuda::getCurrentCUDAStream()>>>(
        a, b, c, ends.data_ptr<int>(), tiles.data_ptr<int>(), static_cast<uint4 *>(out.data_ptr()), max_tiles);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(hopper_down, cudaFuncAttributeMaxDynamicSharedMemorySize, kShared));
    m.def("down", &down);
}
