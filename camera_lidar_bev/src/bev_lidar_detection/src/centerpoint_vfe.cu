#include "centerpoint_vfe.hpp"

namespace bev_lidar_detection {
namespace {
constexpr int threads = 64;  // output channels (clear_kernel)
constexpr int grid_x = 512;
constexpr int canvas_plane = 512 * 512;
constexpr float voxel = 0.2f, range_min_xy = -51.2f, z_center = -1.0f;  // z_min + voxel_z / 2

// pfn_weights.bin layout: W1[32][11], scale1[32], shift1[32], W2[64][64], scale2[64], shift2[64].
constexpr int w1 = 0, s1 = w1 + 32 * 11, t1 = s1 + 32, w2 = t1 + 32, s2 = w2 + 64 * 64, t2 = s2 + 64;
static_assert(t2 + 64 == centerpoint_pfn_weight_count, "PFN weight layout");

// Exact DynamicPillarVFE: every point of the pillar, max-pooled twice. ReLU outputs are >= 0
// and every pillar has at least one point, so zero-initialised maxima are exact.
// One warp per pillar (no block barriers): lane c computes layer-1 channel c and layer-2 channels
// c and c + 32; layer-1 outputs reach the other lanes by warp shuffles. W2 is kept transposed in
// shared memory so the 32 lanes read consecutive words (no bank conflicts).
constexpr int warps_per_block = 8;

__global__ void vfe_kernel(const float4 *__restrict__ points, const float *__restrict__ ages,
                           const int *__restrict__ offsets, const int *__restrict__ flat, int pillars,
                           const float *__restrict__ weights, float *__restrict__ canvas, float grid_min_y,
                           float y_knee, float y_scale) {
  __shared__ float wa[32 * 11], sa[32], ta[32], w2t[64 * 64], sb[64], tb[64];
  for (int i = threadIdx.x; i < 32 * 11; i += blockDim.x) wa[i] = weights[w1 + i];
  for (int i = threadIdx.x; i < 64 * 64; i += blockDim.x) w2t[(i % 64) * 64 + i / 64] = weights[w2 + i];  // [k][o]
  for (int i = threadIdx.x; i < 64; i += blockDim.x) {
    sb[i] = weights[s2 + i];
    tb[i] = weights[t2 + i];
    if (i < 32) { sa[i] = weights[s1 + i]; ta[i] = weights[t1 + i]; }
  }
  __syncthreads();
  constexpr unsigned all = 0xffffffffu;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  for (int p = blockIdx.x * warps_per_block + warp; p < pillars; p += gridDim.x * warps_per_block) {
    const int begin = offsets[p], end = offsets[p + 1], cell = flat[p];
    const float cx = (cell % grid_x) * voxel + voxel / 2 + range_min_xy;
    const float cy = (cell / grid_x) * voxel + voxel / 2 + grid_min_y;
    float mx = 0, my = 0, mz = 0;
    for (int i = begin + lane; i < end; i += 32) { mx += points[i].x; my += points[i].y; mz += points[i].z; }
    for (int o = 16; o > 0; o >>= 1) {
      mx += __shfl_xor_sync(all, mx, o);
      my += __shfl_xor_sync(all, my, o);
      mz += __shfl_xor_sync(all, mz, o);
    }
    const float inv = 1.0f / static_cast<float>(end - begin);
    mx *= inv; my *= inv; mz *= inv;
    const auto layer1 = [&](int i) {  // this lane's layer-1 channel for point i
      const float4 q = points[i];
      const float age = ages ? ages[i] : 0.0f;  // sweep time lag (s); 0 for a single sweep
      const float ya = q.y > y_knee ? y_knee + (q.y - y_knee) * y_scale : q.y;  // absolute y, compressed far ahead
      const float f[11] = {q.x, ya, q.z, q.w, age, q.x - mx, q.y - my, q.z - mz,
                           q.x - cx, q.y - cy, q.z - z_center};
      float acc = 0;
#pragma unroll
      for (int k = 0; k < 11; ++k) acc += wa[lane * 11 + k] * f[k];
      return fmaxf(acc * sa[lane] + ta[lane], 0.0f);
    };
    float m1 = 0;
    for (int i = begin; i < end; ++i) m1 = fmaxf(m1, layer1(i));
    float pa = 0, pb = 0;  // W2[:, 32:64] . pillar max, identical for every point
#pragma unroll 8
    for (int k = 0; k < 32; ++k) {
      const float mk = __shfl_sync(all, m1, k);
      pa += w2t[(32 + k) * 64 + lane] * mk;
      pb += w2t[(32 + k) * 64 + lane + 32] * mk;
    }
    float ma = 0, mb = 0;
    for (int i = begin; i < end; ++i) {
      const float h = layer1(i);
      float a = pa, b = pb;
#pragma unroll 8
      for (int k = 0; k < 32; ++k) {
        const float hk = __shfl_sync(all, h, k);
        a += w2t[k * 64 + lane] * hk;
        b += w2t[k * 64 + lane + 32] * hk;
      }
      ma = fmaxf(ma, fmaxf(a * sb[lane] + tb[lane], 0.0f));
      mb = fmaxf(mb, fmaxf(b * sb[lane + 32] + tb[lane + 32], 0.0f));
    }
    canvas[lane * canvas_plane + cell] = ma;
    canvas[(lane + 32) * canvas_plane + cell] = mb;
  }
}

__global__ void clear_kernel(const int *__restrict__ flat, int pillars, float *__restrict__ canvas) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < pillars * threads) canvas[(i % threads) * canvas_plane + flat[i / threads]] = 0.0f;
}
}  // namespace

cudaError_t launch_centerpoint_vfe(const float4 *points, const float *ages, const int *offsets, const int *flat,
                                   int pillars, const float *weights, float *canvas, float grid_min_y, float y_knee,
                                   float y_scale, cudaStream_t stream) {
  if (pillars <= 0) return cudaSuccess;
  const int needed = (pillars + warps_per_block - 1) / warps_per_block;
  const int blocks = needed < 65535 ? needed : 65535;
  vfe_kernel<<<blocks, 32 * warps_per_block, 0, stream>>>(points, ages, offsets, flat, pillars, weights, canvas, grid_min_y, y_knee, y_scale);
  return cudaGetLastError();
}

cudaError_t launch_centerpoint_clear(const int *flat, int pillars, float *canvas, cudaStream_t stream) {
  if (pillars <= 0) return cudaSuccess;
  const int n = pillars * threads;
  clear_kernel<<<(n + 255) / 256, 256, 0, stream>>>(flat, pillars, canvas);
  return cudaGetLastError();
}
}  // namespace bev_lidar_detection
