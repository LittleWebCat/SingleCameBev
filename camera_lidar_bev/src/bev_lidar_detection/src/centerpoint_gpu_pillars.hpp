#pragma once

#include <cuda_runtime_api.h>
#include <vector_types.h>

#include <cstddef>
#include <vector>

namespace bev_lidar_detection {

// Row-major 3x4: newest os_sensor frame <- this sweep's os_sensor frame.
struct SweepTransform { float m[12]; };

// One sweep already on the GPU (os_sensor x, y, z, intensity 0..1).
struct GpuSweep {
  const float4 *points;
  int n;
  SweepTransform tf;
  float age;  // seconds behind the newest sweep (CenterPoint's time-lag feature)
};

// Multi-sweep CenterPoint input on the GPU: moves every sweep into the newest sweep's frame and the
// model frame, and groups the points by pillar in the layout launch_centerpoint_vfe expects
// (pillar p owns points[offsets[p], offsets[p+1]) at canvas cell flat[p]; pillars in raster order).
// Replaces the CPU merge (SweepAccumulator::build) and the CPU pillar grouping.
class GpuPillarizer {
 public:
  GpuPillarizer() = default;
  ~GpuPillarizer();
  GpuPillarizer(const GpuPillarizer &) = delete;
  GpuPillarizer &operator=(const GpuPillarizer &) = delete;
  cudaError_t allocate(std::size_t max_points);
  // Writes points / ages / offsets / flat (device) and returns the pillar and point counts (synchronises).
  // y_shift is subtracted from the model y (the window moved ahead), grid_min_y is the model y of the first row.
  cudaError_t run(const std::vector<GpuSweep> &sweeps, float z_offset, float intensity_scale, float y_shift, float grid_min_y,
                  float4 *points, float *ages, int *offsets, int *flat, int &pillars, int &accepted, cudaStream_t stream);

 private:
  std::size_t max_points_ = 0, temp_bytes_ = 0;
  float4 *model_ = nullptr;
  float *ages_ = nullptr;
  int *cell_ = nullptr, *rank_ = nullptr, *counts_ = nullptr, *flags_ = nullptr, *pillar_index_ = nullptr,
      *cell_start_ = nullptr, *totals_ = nullptr, *h_totals_ = nullptr;
  void *temp_ = nullptr;
};

}  // namespace bev_lidar_detection
