# Camera + LiDAR BEV

A ROS 2 Jazzy/C++ project for one front camera and Ouster LiDAR on NVIDIA AGX Thor, based on the supplied [BEV_README.md](docs/BEV_README.md). It provides recording, camera/LiDAR object BEV, local mapping, experimental localization against a GPS-aligned saved map and Pure Pursuit diagnostic targets. The live localized display places the sensor and detected objects on that map; timing and absolute accuracy remain provisional. An optional sibling DBW bridge consumes live tracking targets through an explicitly engaged hardware interface.

The [previous issues and solutions](docs/issues_and_solutions.md) document covers sensor/DDS startup failures, calibration, distant LiDAR visibility, missing matches, recording loss, mapping/localization, controller signals and DBW engagement behavior. It distinguishes implemented fixes from archived experiments and unverified physical results.

## Results

![Live camera detections, projected LiDAR boxes, flat BEV and saved-map localization](docs/media/live_localized_bev.png)

Live physical sensors: camera 2D labels and projected LiDAR 3D predictions beside an **80 m flat BEV**, with the independently estimated live position on a saved map. A subsequent optimized 20-second check maintained **10 FPS**, with the map ready in **200/200 frames**.

![Short camera and LiDAR replay beside the saved-map BEV](docs/media/camera_bev_replay.gif)

Short **1× recording replay** using the original recording's saved trajectory poses for the map overlay. This replay and the live localization snapshot are separate runs; object boxes are model predictions.

See the [visual results gallery](docs/results.md) for the GPS/LiDAR drive comparison, measured processing times and each result's context.

## Live 3D BEV with prediction and planning

**Running it in real time on the Thor:** [docs/thor_realtime.md](docs/thor_realtime.md) lists every model, process and
system change made for real time (TensorRT engines, GPU sweep merging, Triton kernels, GPU stream priorities, clock
locking, DDS buffers, CPU-thread and USB-camera fixes) with the measured time of each part, and how to measure the
whole pipeline's GPU / CPU / memory load.

One RViz 3D view of the localized car with CenterPoint 3D boxes (vehicles, pedestrians, cyclists), their
predicted paths (5 s vehicles, 4 s pedestrians), the aligned HD map (lanes, kerbs, crosswalks, stop lines), the
mapped route, the kept stop signs and a planned trajectory, plus charts of measured vs planned vx, vy, ax, ay and a
recording of every drive. **It plans, displays and records only; nothing commands the vehicle.** One command, from
the repository root (`~/SingleCameraBev`):

```bash
bash camera_lidar_bev/tools/run_bev_3d.sh
```

It starts the Ouster LiDAR at 1024x20 (20 Hz), map localization (and waits for `localized`: start on or near the
mapped route), CenterPoint, the RViz bridge, object prediction, the route planner with recording
(`data/drive_<UTC>/`), the charts, the HD map and the 3D view, reusing anything already running; Ctrl+C stops what
it started (the charts only with `--plots`, the GPS vs LiDAR localization window only with `--map-view`). Measured with everything running: LiDAR 20 Hz, localization 18 Hz,
3D boxes 17 Hz, about 5 ms per plan. See the [live 3D BEV guide](docs/live_3d_planning.md) for the details.

What runs in it (all rule-based, see the guide):

- **Prediction:** IMM / Kalman tracking of the CenterPoint boxes in the map frame; vehicles follow the HD map's
  lanes (lane match, turn branch from the turn rate, stop and go at mapped stop lines). Benchmarked on two drives.
- **Planner (shadow mode):** follows the mapped route at the 10 mph cap; stops at the kept stop signs; follows the
  car ahead on tracked objects (kept through missed detections); yields to pedestrians and cars whose predicted
  path enters the lane; brakes harder than 4 m/s^2 only when it must; stops at red / yellow traffic lights at the
  three signalized intersections (in simulation: on the car there is no light-colour input yet, so live the
  lights change nothing).
- **HD map:** the HD map of 2026-11-25 aligned to the saved map (`tools/align_hdmap.py`, median 0.22 m) and shown
  in the view (`tools/hdmap_publisher.py`).

### Test the planner without driving

All from `camera_lidar_bev/`; the ROS-free ones need only numpy, scipy (and matplotlib for charts).

| What | Command |
| --- | --- |
| Traffic simulation: 10 scenarios (car ahead braking, stopped car, cut-in, pull-out, crossing pedestrian / car, oncoming, stop-and-go, ...) with realistic detection misses, scored for collisions | `python3 tools/simulate_planner.py --episodes 40` |
| Traffic lights in simulation: red, green, yellow in the dilemma zone, light cycles, queues | `python3 tools/simulate_planner.py --scenarios light_red light_green light_yellow light_cycle light_red_queue --duration-s 45 --max-speed-mps 8.94 --unknown-light stop` |
| Watch simulated episodes live in the 3D view (own ROS domain 78) | `bash tools/run_sim_live.sh [--scenarios light_yellow cut_in ...] [--rate 2]` |
| Replay a recorded drive through the current prediction and planner in the 3D view (domain 77) | `bash tools/run_planner_replay.sh --start-s 870 --duration-s 300` |
| First vs current planner on a whole recorded drive (chart) | `python3 tools/compare_planner_replay.py` |

Simulation results (400 episodes): no collision that braking could have avoided at 10 mph (the first planner
had 7, mostly from forgetting the car ahead after one missed detection); at 20 mph with lights unseen treated as
red, no red-light runs. Results are in `evaluation/planner_sim_*.json`.

### Traffic-light camera: narrow or wide

`python3 tools/compare_light_cameras.py` predicts from the calibration and the wide camera's measured detection
that the narrow camera sees the lights from 80-120 m and the wide one only from 0-27 m (the light model shrinks
the 1920 px wide image 3x). To measure both on a drive, with `run_bev_3d.sh` running, in a second terminal:

```bash
bash camera_lidar_bev/tools/run_light_camera_test.sh
```

Ctrl+C after the signalized intersections prints the measured detection rate by distance for wide, narrow and both.

### Far vehicles at intersections (test plan)

The LiDAR detector reaches 70 m ahead (32 m behind). [Far-vehicle camera test plan](docs/far_vehicle_camera_test_plan.md): the side cameras
watch both directions when waiting on a T-junction's side road (about 70 m), the narrow camera the opposite lane at
four-way intersections (114-120 m); coverage from `python3 tools/intersection_camera_coverage.py`.

### Prediction on any PC

**Object prediction can be developed on any PC** without ROS: the tracking/prediction code, two recorded drives of
real detections (`datasets/prediction/`, 24 and 20 minutes) and the benchmark need only numpy and scipy.

```bash
python3 -m pip install -r tools/requirements-prediction.txt
python3 tools/eval_prediction.py --quick
python3 -m unittest discover -s tests -p 'test_hdmap_planner.py'   # HD map rules, planner, simulation, lights
```

See [prediction development](docs/prediction_development.md) for the metrics, adding your own model as a
plugin and exporting more drives. Vehicle error at 3 s is about 1.5 to 3.6 m depending on traffic, almost all
along the direction of travel (speed changes), which the HD map cannot fix.

### Lanes: camera vs LiDAR

`bash tools/run_lane_compare.sh --rviz --view` compares real-time lane lines, road boundaries and lane centre from
TwinLiteNet on the narrow and wide front cameras (one process each, GPU) and from the LiDAR; see
[lane detection comparison](docs/lane_detection_comparison.md).

## Record camera + LiDAR test data

For a five-minute sensors-only session with several scenes, position the stationary rig and run:

```bash
cd /home/agxthor/SingleCameraBev/camera_lidar_bev
bash tools/collect_camera_lidar.sh --duration 300 --scene 'multi_scene_test'
```

This records the calibrated native camera and original Ouster scans, without starting detectors or RViz. Calibration/configuration snapshots and bag validation stay with the local recording. Five minutes is approximately 60 GB uncompressed; MCAP uses lossless compression when available. The collector checks available space at startup and stops cleanly at a 2 GiB free-space floor. Actual compressed size depends on the scene and measured rates. Use `--output` on a larger disk if needed. See [the recording guide](docs/camera_lidar_recording.md) for scene ideas, output paths, validation and unverified sensor timing. Preparing the code does not start a recording.

For dense **10 Hz** scans, stop an existing LiDAR/BEV launcher with Ctrl+C, then run `bash tools/collect_camera_lidar.sh --lidar-mode 2048x10 --duration 300 --scene '10hz_test'`. This uses a separate recording profile and preserves the usual 20 Hz live default.

## Run the live camera + LiDAR BEV

On the configured AGX Thor, close an existing RViz window and run:

```bash
cd /home/agxthor/SingleCameraBev/camera_lidar_bev
bash tools/run_bev.sh --camera-lidar-boxes
```

The wrapper sources ROS 2 Jazzy, the Ouster driver workspace and this project's overlay. It defaults to `ROS_DOMAIN_ID=1` and `DISPLAY=:1`, checks the installed executables and saved engines, and starts or reuses the required sensors and detectors.

The current layout shows:

- The labeled front-camera image beside a black, top-down BEV covering approximately 0–60 m forward.
- Orange LiDAR points inside predicted car boxes and magenta points inside predicted person boxes. These points remain visible independently of camera matching.
- Flat oriented rectangles and length/width/height labels **only for boxes with a camera match**. PointPillars predicts the 3D geometry; YOLO supplies the camera class and its separate confidence.

Keep the rig stationary for this preview. Ctrl+C stops processes started by the wrapper; reused processes continue. Closing RViz leaves the processors running. Use `--no-rviz` to start missing processors without opening another viewer.

The local runtime needs `models/camera_objects_001/yolo11n_fp16_raw.engine` and `models/lidar_objects_001/pointpillar_fp16.plan`, plus the imported native 1024 × 768 camera calibration and candidate B extrinsics. The [camera provenance](models/camera_objects_001/provenance.json) and [LiDAR provenance](models/lidar_objects_001/provenance.json) record the engine builds for the local CUDA/TensorRT environment. Engines are excluded from source control. See [the combined guide](docs/camera_lidar_boxes.md) for setup and [the build instructions below](#build).

## View modes

The combined image/BEV view also includes [camera road/lane segmentation](docs/road_lane_detection.md) and semantic road-mask edges on the camera image. Road-to-BEV geometry and curb processing have been removed. Run `bash tools/replay_combined_bev.sh` to view the saved outdoor recording. Keys `6`–`8` toggle image road masks, lane masks and edges.

For the camera image with LiDAR projections, YOLO 2D boxes and projected LiDAR 3D boxes beside a flat 80 m BEV and tracking-target side panel:

```bash
bash tools/run_bev.sh --combined-view
```

The [combined display guide](docs/combined_bev_display.md) also covers bag replay and browsing the ten cached comparison samples without running models.

The combined display includes raw points to 80 m forward. PointPillars box centers are limited to its trained 69.12 m forward range. Other RViz object modes keep their existing 60 m profiles.

Run `bash tools/run_bev.sh` with one of these display modes:

| Flag | View |
| --- | --- |
| `--camera-lidar-boxes` | Labeled camera, native car/person points and camera-matched learned boxes; current combined view |
| `--combined-view` | Camera 2D labels, LiDAR 3D boxes, road/lane masks, projected LiDAR returns, flat BEV and tracking-target side panel |
| `--lidar-3d-boxes` | LiDAR-only car/person predictions, flat footprints and predicted dimensions |
| `--camera-labels` | Camera labels and boxes around associated visible LiDAR returns |
| `--bev-only` | Ground/obstacle points and camera-associated observed boxes in one flat BEV |
| `--object-points-only` | Camera-associated vehicle/person points |
| `--vehicle-bev-boxes` | Camera-associated points and flat vehicle footprints from observed returns |
| No display flag | Stationary ground/obstacle view and a separate occupancy window |

Observed-return boxes describe the visible points. Learned PointPillars boxes predict full dimensions and yaw. The `--lidar-3d-boxes` and `--camera-lidar-boxes` modes both retain the flat layout. Their enabled LiDAR classes are `car` and `person`; cyclists remain disabled.

Camera-only SMOKE 3D detection has been removed from the active live/replay pipeline and display controls. Its source, models and earlier results remain as an [archived experiment](docs/camera_3d_detection.md).

## If points are visible but boxes are missing

The combined profile requires a compatible camera detection, fresh inputs and sufficient projected overlap. Objects outside the front camera's field of view, missed detections or disagreement between projected LiDAR and camera boxes can leave the BEV without boxes even when the LiDAR is healthy.

The default RViz point display uses `/camera_lidar_bev/lidar_vehicle_points`. The optional **Camera-matched vehicle/person points (toggle)** uses `/camera_lidar_bev/camera_lidar_points`; that filtered topic can be empty when there are no matches. Keep the native point display enabled for context. The box overlay uses `/camera_lidar_bev/camera_lidar_markers` and retains `require_camera_match: true` in the [fusion profile](config/perception/camera_lidar_boxes.yaml).

Association currently requires camera confidence ≥ 0.35, projected image-box IoU ≥ 0.20, compatible classes and camera/LiDAR header differences ≤ 0.15 s. Inputs expire after 0.5 s. The [combined guide](docs/camera_lidar_boxes.md) describes the remaining checks and diagnostics.

If startup reports a DDS socket receive-buffer error, install the host settings once so they survive reboot:

```bash
sudo bash tools/setup_dds_transport.sh
```

Then rerun the launcher. The helper applies only `/etc/sysctl.d/90-camera-lidar-bev.conf` and retains larger existing buffer limits. The launcher checks these prerequisites and does not run sudo itself; see [LiDAR bring-up](docs/lidar_bringup.md).

## Measured performance and validation

The [earlier 10-second object-view observation](evaluation/camera_lidar_boxes_live_002.json) measured approximately **20 Hz** for raw LiDAR scans, both detectors, the labeled camera image and combined output updates. That run used `1024x20` mode with 131,072 returns per scan and native 1024 × 768 camera images at a requested 30 FPS. Dense recording/localization instead uses `2048x10`; the coupled localized view later observed **10 FPS**, as described below. These measurements come from different modes and runs.

| Stage | Median processing time | Median inference time |
| --- | --- | --- |
| LiDAR detector node | 10.1 ms | 5.39 ms |
| Camera detector, before publication | 11.0 ms | 1.91 ms |
| Camera/LiDAR association | 0.34 ms | — |

The observed scene contained 3–6 LiDAR car predictions per scan and camera car/truck labels, with zero accepted camera matches. Native points remained visible while matched outputs were empty. A 20 Hz output rate therefore does not imply 20 successful associations per second. No live person detection was observed in this measurement.

The native detector [replay](evaluation/lidar_vehicle_detector_replay_004.json) passed 14/14 checks, including trained pedestrian inference on a KITTI reference scan. Association replays passed 23/23 checks in both [retain-unmatched mode](evaluation/camera_lidar_boxes_replay_002.json) and [require-camera-match mode](evaluation/camera_lidar_boxes_replay_003.json). These verify software behavior and geometry preservation. Physical Ouster detection, dimensions and camera association accuracy remain unvalidated; the short timing sample does not establish sustained or worst-case performance.

## Build

Use the installed ROS 2 Jazzy and JetPack-compatible CUDA/TensorRT environment:

```bash
cd /home/agxthor/SingleCameraBev/camera_lidar_bev
source /opt/ros/jazzy/setup.bash
source /home/agxthor/sensors_ws/install/setup.bash
export PATH=/usr/local/cuda/bin:$PATH
colcon build --base-paths src --packages-up-to bev_bringup --symlink-install --cmake-args \
  -DPython3_EXECUTABLE=/usr/bin/python3 -DCMAKE_BUILD_TYPE=Release
```

Building the packages does not generate the model engines. See [camera object detection](docs/camera_objects.md), [LiDAR detection](docs/lidar_vehicle_detection.md), [road/lane segmentation](docs/road_lane_detection.md) and [first steps](docs/first_steps.md) for model preparation and checks.

## Current implementation

The project provides live sensor inputs and recording, camera-colored LiDAR, stationary ground/occupancy processing, camera object labels, learned LiDAR car/person detection, LiDAR–IMU mapping and experimental localization against a GPS-aligned saved map.

- `bev_core`: dependency-free C++ grid coordinates and a cell representation for occupancy, semantic labels, height, confidence, and observation timestamps. The future pipeline will derive observation age from those timestamps.
- `bev_sensor_bridge`: a ROS 2 C++ front-camera bridge publishing paired images and camera information, plus an input probe for topic reception, message timestamps, frames, point-cloud fields, and sensor freshness.
- `bev_bringup`: launch/configuration for the camera, input probe, RGB cloud, ground processor, detectors, passive GPS bridge, mapping and RViz views.
- `bev_visualization`: C++ camera-to-LiDAR RGB association, native TensorRT camera object detection, visible-point association for observed object extents, and class-aware camera matching of learned LiDAR boxes.
- `bev_geometry`: C++ supported-ground fitting, obstacle/unknown classification, a measured vehicle-body mask, and conservative observed occupancy, with ROS point-cloud, grid and image outputs.
- `bev_lidar_detection`: native C++/TensorRT PointPillars car/person detection, predicting full dimensions and yaw for a flat BEV footprint display. KITTI-to-Ouster accuracy remains provisional; see [the LiDAR detector guide](docs/lidar_vehicle_detection.md).
- `fast_lio`: the vendored C++ FAST-LIO2 backend estimates local motion and deskews scans using LiDAR and the Ouster IMU. Its GPL-2.0 license and upstream revision are retained; see [local mapping](docs/lidar_imu_mapping.md).
- `bev_mapping`: a Python ROS adapter checks IMU initialization, coverage and original Ouster point timing, converts estimator poses to the sensor frame, and exports a point-cloud map and source-stamped trajectory.
- `bev_path_tracking`: a C++ recorded-route monitor and Pure Pursuit diagnostic target calculator with a source-paired overlay in the flat BEV. A 10-second chart compares desired curvature with vehicle curvature estimated from localized rear-axle motion; the Nissan LEAF mounting measurements enable diagnostic targets. See [path tracking](docs/path_tracking.md).
- [GPS recording](docs/camera_lidar_recording.md#record-10-hz-lidar-with-gps): a passive Septentrio SBF bridge publishes position, receiver status, covariance and raw blocks. [Offline alignment](docs/lidar_imu_mapping.md#gps-alignment-of-a-saved-map) anchors a saved map to ENU; GPS is not fused into FAST-LIO2.
- [Saved-map localization](docs/lidar_imu_mapping.md#compare-live-gps-with-lidar-localization): an experimental NumPy/SciPy scan matcher estimates new poses against a frozen map, with coarse GPS aiding and rejection/freshness checks. Its live path uses no recorded trajectory poses. [The localized display](docs/combined_bev_display.md#live-vehicle-and-objects-on-the-saved-map) places fresh camera-matched LiDAR boxes in ENU.
- Python checkerboard capture and offline intrinsic fitting, with held-out checks and rejection of folded radial lens models. The [second calibration review](evaluation/front_camera_002_review.md) records candidate intrinsics applied provisionally after the user's straight-edge check, verified live CameraInfo, and the remaining accuracy checks. A live viewer compares raw images with candidate undistortion.
- [Stationary camera–LiDAR capture](docs/camera_lidar_capture.md) with raw point-cloud preservation and separate camera/range previews. The first step checks board visibility in both sensors; extrinsic fitting is pending.
- [Imported calibration review](docs/imported_calibration.md): native 1024 × 768 camera intrinsics and a supplied LiDAR-to-camera transform. The user selected B (`os_sensor`) for the live diagnostic; independent extrinsic accuracy remains unconfirmed.
- [Live LiDAR BEV view](config/rviz/live_bev.rviz): the current `/points` cloud viewed from above in `os_sensor`, with white points on black. See [the viewer command](docs/lidar_bringup.md#live-top-down-view).
- [Camera-colored BEV](docs/camera_bev.md): a C++ node associates native front-camera RGB with visible LiDAR returns using candidate B, with a live top-down viewer and camera pane. Other returns remain white; alignment remains provisional.
- [Stationary ground and occupancy](docs/ground_bev.md): green ground, red obstacles and gray unknown evidence, with a separate live occupancy window covering 40 m forward × 30 m wide at 0.20 m per cell. It uses `os_sensor`, the approximate 1.8 m mounting-height prior, and the user's measured body footprint; mirrors are excluded from the mask. Physical accuracy, vehicle-frame and moving-scene checks remain pending.
- [Camera object labels and observed extents](docs/camera_objects.md): native C++/TensorRT YOLO11n labels people and vehicles, with consistent camera/BEV colors and boxes enclosing accepted visible LiDAR returns. Bicycle labeling is available in the detector configuration. This association path does not infer complete 3D dimensions or heading.
- [Camera labels on learned LiDAR boxes](docs/camera_lidar_boxes.md): camera-matched car/person predictions with unchanged LiDAR dimensions, yaw and score, native points for context, and a labeled camera pane beside the flat BEV.
- [Combined image/BEV display](docs/combined_bev_display.md): camera 2D labels, projected LiDAR 3D boxes and image road/lane masks, with live and recorded-data entry points.
- [CenterPoint 3D detection](docs/live_3d_planning.md#centerpoint-3d-detection): CenterPoint-PointPillar (nuScenes weights, 10 classes, 360 degrees, -32..70.4 m ahead and +-51.2 m to the sides) in native C++/TensorRT with 3 merged sweeps placed by localization poses and the Ouster gyro (`model:=centerpoint`). Ouster-domain accuracy remains unvalidated.
- [Fine-tuned CenterPoint](docs/live_3d_planning.md#fine-tuned-centerpoint-option) (`run_bev_3d.sh --detector centerpoint_ft`): fine-tuned on this rig, +-76.8 m, 10 sweeps, map road heights; on the 2026-10-10 drive surer far boxes than the default model.
- [TransFusion-L / BEVFusion-L offline comparison](docs/lidar_transfusion.md): both nuScenes checkpoints of the sparse-voxel transformer detector run on the Thor (spconv built for CUDA 13 / compute 11.0) and are compared with CenterPoint on a recorded drive ([full analysis](docs/lidar_detector_comparison.md)): much steadier boxes and far fewer apparent false people, but about 200 ms per scan in PyTorch. Not live.
- [Mapped stop signs, traffic lights and stop lines](docs/live_3d_planning.md#stop-signs-traffic-lights-and-stop-lines-on-the-map): camera detections located with LiDAR during a drive, reviewed on a local page (`tools/review_landmarks.py`), and shown in RViz; stop lines are estimated at the route point nearest each sign, not detected paint.
- [Route planner and drive recording](docs/live_3d_planning.md#route-planner-shadow-mode-and-drive-recording): a shadow-mode speed/path planner along the mapped route with stops at kept stop lines, IDM car following on tracked objects, yielding to crossing / cutting-in objects, live measured-vs-planned charts, and per-drive CSV / plan / MCAP recordings. No vehicle commands. A ROS-free [traffic simulation](docs/live_3d_planning.md#traffic-simulation-safety-test) tests it in ten randomized scenarios (no avoidable collisions in 400 episodes at 10 mph).
- [Object tracking and prediction](docs/live_3d_planning.md#object-tracking-and-prediction): map-frame Kalman/IMM tracking of CenterPoint boxes with 4-5 s predictions, vehicles following the aligned HD map's lanes (rule-based: lane match, turn branch, stop lines), a replay benchmark on two drives, and a ROS-free [development setup](docs/prediction_development.md).
- [3D BEV view and launcher](docs/live_3d_planning.md#the-3d-view): `tools/run_bev_3d.sh` and `config/rviz/bev_planning_3d.rviz`.
- Documentation, an intentionally incomplete calibration example, and a first-recording checklist.

Stationary ground classification, conservative observed occupancy, camera object association, trained LiDAR car/person detection, camera road/lane segmentation, FAST-LIO2 deskew/odometry and experimental saved-map localization are implemented. Mapping deskew does not automatically deskew the native detector or stationary occupancy inputs. Map-frame object tracking with short-term prediction and a shadow-mode route planner now exist as experimental tools (above). Vehicle-frame rolling occupancy, dense semantic fusion, Ouster-domain detector accuracy validation, a dedicated BEV feature exporter, an obstacle-avoiding planner and any closed-loop use of the planner remain outstanding. Short live checks measured approximately 20 Hz LiDAR and camera-colored cloud reception in `1024x20` mode; dense `2048x10` mapping/localization and combined-view timing are documented separately below.

After building and sourcing the overlay, start the front camera with:

```bash
ros2 launch bev_bringup front_camera.launch.py
```

It publishes `/camera/front/image_raw` and `/camera/front/camera_info` using the parent's front-mid V4L2 device path. The current session uses the imported native **1024 × 768** camera calibration; use [its explicit restart command](docs/imported_calibration.md) to retain those dimensions and intrinsics. The default command above starts uncalibrated at 640 × 480. Image timestamps are host ROS time immediately after capture returns; they are not hardware exposure timestamps. Numerical intrinsic accuracy, camera–LiDAR alignment, and time alignment remain unverified. See [camera_bridge.md](docs/camera_bridge.md) for device overrides, calibration, diagnostics, and synthetic validation.

## Initial map contract

| Property | Initial value |
| --- | --- |
| Vehicle frame | `base_link`: x forward, y left, z up |
| Forward extent | `[0, 40)` m |
| Lateral extent | `[-15, 15)` m |
| Cell size | 0.20 m |
| Grid shape | 200 forward cells × 150 lateral cells |
| Memory layout | Row-major, index = forward index × 150 + lateral index |
| Empty evidence | Unknown occupancy and unknown semantic label |
| Planned publication | 20 Hz, with observation age reported separately |

This table describes the planned vehicle-frame contract; the current stationary output uses `os_sensor` until the sensor-to-vehicle transform is measured. The 40 m occupancy grid is separate from the 60 m RViz object profiles and the 80 m combined display. Forward index increases away from the sensor, and lateral index increases from right to left. This storage order differs from ROS `nav_msgs/OccupancyGrid`; `bev_geometry` explicitly converts it to x-fastest rows. Its occupancy image shows forward upward and left leftward. A semantic label and geometric occupancy are separate fields. An unobserved cell must not be declared free.

This convention differs from the parent camera pipeline's lateral/right and forward axes. Its class matrix and legacy tracker cannot be consumed without explicit conversion; the legacy matrix tracker also assumes a different map size and resolution.

## Sensor inputs and recordings

Keep reproducible sensor recordings with documented rates, fields, frames, timestamp sources, and missing inputs. Follow [first_steps.md](docs/first_steps.md) and fill in [first_recording.md](evaluation/first_recording.md).

The separate legacy Ouster configuration uses `xyzir`, omitting per-point timing. The project's explicit [LiDAR launcher](docs/lidar_bringup.md) uses `original`, with verified UINT32 `t` fields and ROS reception-derived timestamps. The usual live profile is `1024x20`; [its rate check](evaluation/lidar_20hz_001.json) measured approximately 20 Hz with 131,072 returns per scan. Dense recording, mapping and the localized runner use `2048x10`, with 262,144 returns per scan. FAST-LIO2 now supplies local odometry and mapping deskew; physical shared-clock alignment, sensor-to-vehicle calibration and independent trajectory accuracy remain unverified. The [earlier transport validation report](evaluation/lidar_bringup_validation.md) is historical; see [the mapping guide](docs/lidar_imu_mapping.md) for current operation and evidence.

A 10 Hz LiDAR can support a 20 Hz publication loop with motion updates between scans, but that does not produce 20 fresh complete scans per second. The desired freshness requirement remains an explicit hardware and performance decision.

The current parent camera configuration estimates roughly 65° horizontal FOV. The source plan assumes 43°. Measure the selected lens at its actual operating resolution instead of copying either estimate into calibration.

## Development boundaries

The native sensor bridge, geometry, detectors and camera association use C++. The current mapping adapter, combined display and experimental scan matcher use Python. Keep future frequent point-cloud processing, grid updates, fusion, tracking and publication in C++ where practical; use Python/PyTorch for calibration, dataset export, training and evaluation. Keep algorithms independently testable behind ROS adapters.

Use the installed JetPack-compatible CUDA and TensorRT versions when adding inference. Record exact software versions and model provenance; do not upgrade TensorRT independently as a bring-up step.

The parent `bev_depth/`, `bef-tracking-kf-*`, and `/home/agxthor/sensors_ws` remain separate. Their parsers, tracker behavior, and tests are useful references. The BEV display startup commands can launch sensors with the saved project profile; they do not modify the parent configuration or launch vehicle actuation. The optional sibling DBW bridge has its own explicit hardware mode and engagement procedure.

## BEV features and planning-model training (planned)

Recorded-route monitoring and diagnostic Pure Pursuit targets are now implemented separately; see [path tracking](docs/path_tracking.md). This does not train a model or generate an obstacle-aware route.

The next proposed milestone is an offline dataset exporter for BEV features and future-trajectory targets. There is currently no dedicated BEV training-sample exporter or trained trajectory/planning model. PointPillars already computes learned internal features for detection; the live viewer displays points and predicted boxes rather than exporting a planner's feature tensor.

| Representation | Contents | Training needed |
| --- | --- | --- |
| Raw LiDAR points | Per-return XYZ, reflectivity, timing and ring fields | No; these are sensor measurements |
| Numerical LiDAR BEV | Top-down channels for point density, height, intensity and observed/unknown evidence | No; deterministic grid construction |
| Learned BEV features | Encoder-produced channels describing geometry and semantics | Use a pretrained encoder or train/fine-tune one |
| Planning model | BEV/history, ego state and navigation intent mapped to a future trajectory | Train the trajectory model; optionally train the encoder jointly |

BEV tensors typically have shape `[C, H, W]`: channels, forward cells and lateral cells under an explicit axis convention. Store metric bounds, cell size, frame, timestamps and masks with every sample. Training-grid dimensions must be chosen explicitly; the existing stationary occupancy grid and 80 m display do not define a training format. Empty point bins remain unknown unless geometric observation/free-space evidence supports a stronger label. A single front camera supplies semantics only within its visible coverage.

Start with **raw LiDAR → numerical BEV grid → small trajectory model**. Grid generation needs no encoder training. Later, compare a pretrained or fine-tuned camera–LiDAR encoder against that baseline. Candidate tools are [NVIDIA TAO BEVFusion](https://docs.nvidia.com/tao/tao-toolkit/latest/text/cv_finetuning/pytorch/bevfusion.html), [MMDetection3D BEVFusion](https://github.com/open-mmlab/mmdetection3d/tree/main/projects/BEVFusion) and [NAVSIM/TransFuser's feature/target interface](https://github.com/autonomousvision/navsim/blob/main/docs/agents.md). TAO documents a one-view configuration with person detection as its default task; NAVSIM's standard TransFuser uses three front cameras. Dataset, camera coverage, classes and model configuration need adaptation to this rig.

The proposed exporter should preserve paired raw images/scans, calibration, source timestamps and pairing offsets; use per-point timing and ego poses for deskew and causal history alignment; and provide BEV channels with observation and camera-visibility masks. Include valid raw LiDAR evidence beyond the camera-matched object subset. The recorded LiDAR–IMU poses can supply provisional future trajectories in the current ego frame, with validity masks; they are estimated supervision, not independent ground truth. Detector boxes are confidence-tagged pseudo-labels.

A nominal planar sensor-to-rear-axle transform is configured for Pure Pursuit using the user's Nissan LEAF mounting measurements; a surveyed sensor-to-vehicle transform, useful ego velocity/acceleration and navigation intent still need a training input contract. The current map-localizer `Odometry` publishes pose and leaves `twist` unset; its default zeros are not measured vehicle speed. Existing recordings contain no vehicle CAN/control or route-command supervision. Calibration snapshots and host timestamps also do not establish physical sensor synchronization.

Use only current/past sensor observations as inputs and future poses as targets. Split datasets by independent drive, and keep a whole-recording accumulated map out of per-frame sensor features because it contains future observations. If map features are needed, use a separately acquired prior map. Retain raw samples: cached learned embeddings support a frozen encoder plus downstream-head training, while joint end-to-end training requires running and updating the encoders.

Rule-based planning is also a proposed path. [Autoware's planning stack](https://docs.autoware.org/main/design/autoware-architecture-v1/components/planning/) is the preferred ROS 2 reference for lane following and obstacle stopping. A Lanelet2 driving corridor, vehicle-state adapters, tracking/prediction and conservative obstacle inputs would be needed first. Initial planner outputs should be inspected in saved-drive replay as a path, stopping point, target speed and decision reason over the flat BEV.

## Planned gates

The next implementation milestone is the offline BEV/training-sample exporter above. Calibration and timing checks remain necessary for trustworthy samples. FAST-LIO2 deskew and odometry are implemented with provisional accuracy; integrating motion compensation into detector/grid inputs, measured vehicle-frame rolling occupancy and planner inputs remains future work.

1. **Inputs and replay:** measured sensor rates, timestamp conventions, data loss, and replay behavior.
2. **Calibration:** independently checked camera intrinsics, camera–LiDAR and sensor–vehicle transforms, and time alignment.
3. **Training samples:** paired raw inputs, numerical BEV channels, causal motion history, provisional future-trajectory targets and drive-level train/validation/test splits.
4. **Moving BEV and semantics:** integrate deskew, ground and free/occupied/unknown evidence with rolling motion and age decay; add visibility-aware camera features.
5. **Objects and planners:** validate detection geometry, add persistent tracking/prediction, then compare a small trajectory model, learned BEV fusion and rule-based planning in replay. Measure sustained latency/freshness and evaluate on held-out drives.

Large bags, datasets, build outputs, TensorRT engines and full captured evaluation artifacts remain local and are excluded from source control. The repository includes source, configuration, documentation, model provenance, JSON validation reports and the selected [visual results](docs/results.md) under `docs/media/`. Other captured evidence requires the local artifacts. The supplied [source plan](docs/BEV_README.md) is retained verbatim as a requirements reference; its component suggestions are candidates awaiting compatibility and accuracy checks.

## Local LiDAR–IMU mapping

[FAST-LIO2 local mapping](docs/lidar_imu_mapping.md) adds scan deskew, local odometry, a point-cloud map and trajectory export. To build a new map from the dense 10 Hz bag, run:

```bash
bash tools/run_mapping.sh \
  --bag bags/camera_lidar_20261010T221427_088256Z --domain 90 --rate 0.5 \
  --max-map-voxels 8000000 --map-publish-period 600
```

For the same map behind the existing image/BEV replay, add `--mapping` to `bash tools/replay_combined_bev.sh <bag>` and press `9` to toggle it. Mapping runs once and saves under `maps/local_<UTC timestamp>/`; it waits for a two-second low-motion initialization interval. The estimator produces a local map with provisional timing/accuracy; GPS alignment is a separate offline step and GPS is not fused into the estimator. Loop closure and HD-map lane annotations remain unimplemented. The [guide](docs/lidar_imu_mapping.md) covers build dependencies, a later initialization attempt and live operation in domain 1.

To collect the next map dataset with GPS, run `ROS_DOMAIN_ID=1 bash tools/collect_camera_lidar.sh --lidar-mode 2048x10 --gps --duration 300 --scene '10hz_gps_mapping'`. Keep the rig still for about 10 seconds after recording starts, then collect the route. The [GPS recording guide](docs/camera_lidar_recording.md#record-10-hz-lidar-with-gps) covers the passive receiver stream, required fresh fix and saved covariance/status. Recorded GPS now supports a separate offline anchor of a saved map; the LiDAR–IMU estimator does not fuse it.

The latest saved map and its GPS anchor can replay beside the camera and flat BEV without rebuilding the map:

```bash
bash tools/replay_combined_bev.sh --saved-map maps/local_gps_recording_002 \
  --no-road-lanes --max-points 300000 --range-m 80
```

The helper checks the original source recording and detects `gps_alignment/` automatically. Press `9` to toggle the saved map/route or `q` to stop. See [GPS alignment and saved-map replay](docs/lidar_imu_mapping.md#gps-alignment-of-a-saved-map) for the ENU outputs, source timing and approximate geographic anchor. This display uses recorded trajectory poses.

A separate experimental view compares live GPS with new LiDAR poses matched against the frozen map:

```bash
bash tools/run_localization_compare.sh --live --start-sensors --max-rate 10
```

Orange is GPS; cyan is the independently estimated LiDAR sensor pose and heading. The stationary live test measured about 10 Hz for both methods, with median callback/scan processing of 0.62 ms and 76.6 ms respectively. New-drive accuracy remains unmeasured. See [live GPS and LiDAR localization](docs/lidar_imu_mapping.md#compare-live-gps-with-lidar-localization) for replay commands, startup/processing costs, rejection states and comparison evidence.

To use this live position with the camera image, flat 80 m BEV and detected objects on the saved map:

```bash
bash tools/run_localized_bev.sh --map maps/local_gps_recording_002
```

This runs dense `2048x10` LiDAR localization and the existing camera/LiDAR detectors together. The north-up inset shows the live trajectory and object footprints; camera-matched LiDAR boxes are also published in ENU. It starts no recording, keeps the map unchanged and omits road/lane inference by default. See [the live map display](docs/combined_bev_display.md#live-vehicle-and-objects-on-the-saved-map). The new-drive localization session sustained 9.96 Hz with median processing of 77.1 ms and no tracking failures after startup; absolute position accuracy remains unmeasured.

## Route tracking and optional DBW bridge

Add Pure Pursuit to the live localized display:

```bash
bash tools/run_localized_bev.sh --map maps/local_gps_recording_002 --pure-pursuit
```

The side panel shows 10 seconds of desired curvature, vehicle curvature estimated from localized rear-axle motion, and target speed. The nominal LEAF transform uses the user's measured 1.25 m forward LiDAR offset, inferred 0.01 m left offset and nominal zero mounting yaw. The current tracker ceiling is **4.4704 m/s = 10 mph ≈ 16.09 km/h**; curvature and endpoint limits can lower it. The separate DBW bridge defaults to a lower **6 mph** command cap. The tracker publishes diagnostics, not vehicle commands. See [path tracking](docs/path_tracking.md) and [PID integration signals](docs/pid_integration_summary.md).

To supervise the localized view and optional bridge without opening the DBW serial port, run from the repository root:

```bash
cd /home/agxthor/SingleCameraBev
bash bev_bridge/run_all.sh --dry-run --max-speed-mph 6
```

The launcher and standalone bridge default to 6 mph; current validation permits values up to 10 mph. The command above explicitly retains 6 mph. Hardware mode requires an explicit configuration and manual release/engagement; the launcher never publishes engagement. Stale inputs, missed heartbeats or disengagement after commands latch a stop that requires a restart. The [bridge README](../bev_bridge/README.md) documents configuration, startup, logs and the operator-managed external-safety profile. Host command transmission, dry-run checks and replay checks do not independently verify vehicle braking or closed-loop control. The [issue history](docs/issues_and_solutions.md#6-dbw-bridge-review-fixes-and-engagement-behavior) explains the corrected bridge faults, the stale maximum in CLI help text and why the two-second heartbeat test stopped.

The current external hardware profile has a startup blocker: it requests +/-300 steering-wheel degrees while its validation mode permits +/-90. The 2026-10-15 focused bridge check passed 31 of 32 tests, with that configuration error. The dry-run command above uses no hardware profile; hardware startup needs the mismatch resolved first.
