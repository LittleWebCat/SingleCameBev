#pragma once

#include "bev_lidar_detection/detector.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace bev_lidar_detection {

struct CenterPointConfig {
  std::string engine_path;
  // BatchNorm-folded pillar feature network; empty means pfn_weights.bin beside the engine.
  std::string pfn_weights_path;
  float score_threshold = 0.3f;
  std::size_t max_output = 200;
  // Added to os_sensor z to match the nuScenes LIDAR_TOP height (about 1.84 m).
  float z_offset = 0.0f;
  // Model intensity = PointXYZI::intensity * intensity_scale (nuScenes uses 0..255).
  float intensity_scale = 255.0f;
  // The 102.4 m detection window moved this far ahead (os_sensor x), at the same cost: 19.2 covers -32..70.4 m
  // instead of -51.2..51.2 m (keep it a multiple of 1.6 m, the backbone's coarsest stride, or every box changes).
  // shift_features: the network sees the scene moved back by forward_shift (its coordinate features stay in the
  // trained +-51.2 m); false: true coordinates. compress_from_m (with true coordinates, 0 = off): beyond this far
  // ahead only the absolute forward-coordinate feature is compressed so the window's far edge reads 51.2 m; boxes
  // nearer than about compress_from_m stay the same as without it.
  float forward_shift = 0.0f;
  bool shift_features = false;
  float compress_from = 0.0f;
};

// One accumulated sweep for CenterPointDetector::infer_sweeps: its points in its own os_sensor frame, a key that
// stays the same while the sweep is kept (its stamp), the newest frame <- sweep transform (row-major 3x4) and its age
// in seconds behind the newest sweep.
struct SweepRef {
  std::int64_t key;
  const std::vector<PointXYZI> *points;
  std::array<float, 12> newest_from_sweep;
  float age;
};

// OpenPCDet CenterPoint-PointPillar, nuScenes weights: 360 degrees, +-51.2 m (or moved ahead, forward_shift), 10 classes.
// Points are grouped by pillar on the CPU (infer) or the GPU (infer_sweeps), a CUDA kernel computes the exact
// dynamic-pillar features into the BEV canvas, TensorRT runs backbone + heads, and the CPU decodes boxes.
class CenterPointDetector final : public ObjectDetector {
 public:
  static constexpr std::size_t max_points = 2000000;  // several accumulated sweeps
  explicit CenterPointDetector(const CenterPointConfig &config);
  ~CenterPointDetector() override;
  CenterPointDetector(const CenterPointDetector &) = delete;
  CenterPointDetector &operator=(const CenterPointDetector &) = delete;
  std::vector<Box3D> infer(const std::vector<PointXYZI> &points) override;
  // Multi-sweep input: ages[i] is how many seconds older point i's sweep is than the newest
  // sweep (the model's time-lag feature, 0 for the newest). Older sweeps must already be
  // transformed into the newest sweep's os_sensor frame.
  std::vector<Box3D> infer(const std::vector<PointXYZI> &points, const std::vector<float> &ages);
  // Multi-sweep input merged on the GPU (oldest first, newest last): each sweep's points are uploaded once and
  // kept on the GPU while its key is in the list; the transform into the newest frame and the pillar grouping run
  // in CUDA. Same detections as merging on the CPU and calling infer(points, ages).
  std::vector<Box3D> infer_sweeps(const std::vector<SweepRef> &sweeps);
  const DetectorStats &lastStats() const noexcept override;
  const std::vector<std::string> &classNames() const noexcept override;
  std::size_t maxPoints() const noexcept override { return max_points; }
  const char *modelName() const noexcept override { return "CenterPoint_Pillar_nuScenes_FP16"; }

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

// Rotated bird's-eye-view IoU of two boxes (x, y, size_x, size_y, yaw). Exposed for tests.
double bev_iou(const Box3D &a, const Box3D &b);

}  // namespace bev_lidar_detection
