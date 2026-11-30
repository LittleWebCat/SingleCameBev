#include "centerpoint_gpu_pillars.hpp"

#include <cub/device/device_scan.cuh>

namespace bev_lidar_detection {
namespace {
constexpr int grid = 512;
constexpr int cells = grid * grid;
constexpr float voxel = 0.2f, range_min_xy = -51.2f;

// One sweep (os_sensor points of that sweep) -> the newest sweep's frame -> nuScenes model frame,
// its pillar cell, and its rank inside the cell (atomic count = the slot after the scan).
__global__ void transform_kernel(const float4 *__restrict__ in, int n, SweepTransform tf, float age, float z_offset,
                                 float intensity_scale, float y_shift, float grid_min_y, float4 *__restrict__ model, float *__restrict__ ages,
                                 int *__restrict__ cell, int *__restrict__ rank, int *__restrict__ counts) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float4 p = in[i];
  int c = -1, r = 0;
  float4 q = make_float4(0, 0, 0, 0);
  if (isfinite(p.x) && isfinite(p.y) && isfinite(p.z) && isfinite(p.w)) {
    const float sx = tf.m[0] * p.x + tf.m[1] * p.y + tf.m[2] * p.z + tf.m[3];
    const float sy = tf.m[4] * p.x + tf.m[5] * p.y + tf.m[6] * p.z + tf.m[7];
    const float sz = tf.m[8] * p.x + tf.m[9] * p.y + tf.m[10] * p.z + tf.m[11];
    // os_sensor (x fwd, y left) -> nuScenes LIDAR_TOP (x right, y fwd).
    q = make_float4(-sy, sx - y_shift, sz + z_offset, p.w * intensity_scale);
    const int cx = static_cast<int>(floorf((q.x - range_min_xy) / voxel));
    const int cy = static_cast<int>(floorf((q.y - grid_min_y) / voxel));
    if (cx >= 0 && cx < grid && cy >= 0 && cy < grid) {
      c = cy * grid + cx;
      r = atomicAdd(&counts[c], 1);
    }
  }
  model[i] = q;
  ages[i] = age;
  cell[i] = c;
  rank[i] = r;
}

__global__ void flag_kernel(const int *__restrict__ counts, int *__restrict__ flags) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c < cells) flags[c] = counts[c] > 0;
}

// Pillar p = the p-th occupied cell in raster order: its cell, its first point slot and (written by
// every pillar for p + 1, the same value the next pillar writes as its start) its end.
__global__ void pillar_kernel(const int *__restrict__ counts, const int *__restrict__ cell_start,
                              const int *__restrict__ pillar_index, int *__restrict__ flat, int *__restrict__ offsets,
                              int *__restrict__ totals) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= cells) return;
  const int k = counts[c];
  if (c == cells - 1) {  // number of pillars and of points
    totals[0] = pillar_index[c] + (k > 0);
    totals[1] = cell_start[c] + k;
  }
  if (k == 0) return;
  const int p = pillar_index[c];
  flat[p] = c;
  offsets[p] = cell_start[c];
  offsets[p + 1] = cell_start[c] + k;
}

__global__ void scatter_kernel(const float4 *__restrict__ model, const float *__restrict__ ages, const int *__restrict__ cell,
                               const int *__restrict__ rank, int n, const int *__restrict__ cell_start,
                               float4 *__restrict__ out_points, float *__restrict__ out_ages) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n || cell[i] < 0) return;
  const int slot = cell_start[cell[i]] + rank[i];
  out_points[slot] = model[i];
  out_ages[slot] = ages[i];
}
}  // namespace

GpuPillarizer::~GpuPillarizer() {
  for (void *p : {static_cast<void *>(model_), static_cast<void *>(ages_), static_cast<void *>(cell_), static_cast<void *>(rank_),
                  static_cast<void *>(counts_), static_cast<void *>(flags_), static_cast<void *>(pillar_index_),
                  static_cast<void *>(cell_start_), static_cast<void *>(temp_), static_cast<void *>(totals_)})
    if (p) cudaFree(p);
  if (h_totals_) cudaFreeHost(h_totals_);
}

cudaError_t GpuPillarizer::allocate(std::size_t max_points) {
  max_points_ = max_points;
  cudaError_t e;
  if ((e = cudaMalloc(&model_, max_points * sizeof(float4))) || (e = cudaMalloc(&ages_, max_points * sizeof(float))) ||
      (e = cudaMalloc(&cell_, max_points * sizeof(int))) || (e = cudaMalloc(&rank_, max_points * sizeof(int))) ||
      (e = cudaMalloc(&counts_, cells * sizeof(int))) || (e = cudaMalloc(&flags_, cells * sizeof(int))) ||
      (e = cudaMalloc(&pillar_index_, cells * sizeof(int))) || (e = cudaMalloc(&cell_start_, cells * sizeof(int))) ||
      (e = cudaMalloc(&totals_, 2 * sizeof(int))) || (e = cudaMallocHost(&h_totals_, 2 * sizeof(int))))
    return e;
  std::size_t a = 0, b = 0;
  cub::DeviceScan::ExclusiveSum(nullptr, a, counts_, cell_start_, cells);
  cub::DeviceScan::ExclusiveSum(nullptr, b, flags_, pillar_index_, cells);
  temp_bytes_ = a > b ? a : b;
  return cudaMalloc(&temp_, temp_bytes_);
}

cudaError_t GpuPillarizer::run(const std::vector<GpuSweep> &sweeps, float z_offset, float intensity_scale, float y_shift,
                               float grid_min_y, float4 *points, float *ages, int *offsets, int *flat, int &pillars, int &accepted,
                               cudaStream_t stream) {
  std::size_t n = 0;
  for (const auto &s : sweeps) n += s.n;
  if (n > max_points_) return cudaErrorInvalidValue;
  cudaError_t e = cudaMemsetAsync(counts_, 0, cells * sizeof(int), stream);
  if (e) return e;
  std::size_t base = 0;
  for (const auto &s : sweeps) {
    if (s.n) {
      transform_kernel<<<(s.n + 255) / 256, 256, 0, stream>>>(s.points, s.n, s.tf, s.age, z_offset, intensity_scale, y_shift, grid_min_y,
                                                             model_ + base, ages_ + base, cell_ + base, rank_ + base, counts_);
      if ((e = cudaGetLastError())) return e;
    }
    base += s.n;
  }
  flag_kernel<<<(cells + 255) / 256, 256, 0, stream>>>(counts_, flags_);
  if ((e = cub::DeviceScan::ExclusiveSum(temp_, temp_bytes_, counts_, cell_start_, cells, stream))) return e;
  if ((e = cub::DeviceScan::ExclusiveSum(temp_, temp_bytes_, flags_, pillar_index_, cells, stream))) return e;
  pillar_kernel<<<(cells + 255) / 256, 256, 0, stream>>>(counts_, cell_start_, pillar_index_, flat, offsets, totals_);
  if (n) scatter_kernel<<<(static_cast<int>(n) + 255) / 256, 256, 0, stream>>>(model_, ages_, cell_, rank_, static_cast<int>(n),
                                                                              cell_start_, points, ages);
  if ((e = cudaMemcpyAsync(h_totals_, totals_, 2 * sizeof(int), cudaMemcpyDeviceToHost, stream))) return e;
  if ((e = cudaStreamSynchronize(stream))) return e;
  pillars = h_totals_[0];
  accepted = h_totals_[1];
  return cudaGetLastError();
}

}  // namespace bev_lidar_detection
