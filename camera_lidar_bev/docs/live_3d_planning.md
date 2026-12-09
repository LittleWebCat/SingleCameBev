# Live 3D BEV: detection, landmarks, prediction and planning

One 3D view of the localized car with CenterPoint boxes, predicted paths of moving vehicles and
pedestrians, the mapped route ("navtraj"), the kept stop signs and stop lines, and a planned trajectory.
Everything here **plans, displays and records only**: no tool publishes a vehicle command or talks to the
[DBW bridge](../../bev_bridge/README.md). Connecting the planner to the bridge is a separate step that has
not been done.

## Start

Start the 20 Hz LiDAR first, in its own terminal, and leave it running:

```bash
cd /home/agxthor/SingleCameraBev/camera_lidar_bev
source /opt/ros/jazzy/setup.bash && source /home/agxthor/sensors_ws/install/setup.bash && source install/setup.bash
export ROS_DOMAIN_ID=1 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp CYCLONEDDS_URI=file://$PWD/config/transport/cyclonedds_large_clouds.xml
/usr/bin/python3 tools/start_lidar.py --params-file config/sensors/ouster_baseline.yaml --startup-timeout 90
```

Then, in a second terminal:

```bash
bash /home/agxthor/SingleCameraBev/camera_lidar_bev/tools/run_bev_3d.sh
```

[`run_bev_3d.sh`](../tools/run_bev_3d.sh) starts, in order, and reuses anything already running:

| Step | Part | Tool |
| --- | --- | --- |
| 1 | Ouster LiDAR, 1024x20 (if not already running) | `tools/start_lidar.py` |
| 2 | Saved-map localization; waits up to 2 min for `localized` | `tools/run_localization_compare.sh --live --start-sensors --max-rate 20` |
| 3 | CenterPoint 3D detection, 3 sweeps | `ros2 launch bev_bringup lidar_vehicle_detector.launch.py model:=centerpoint` |
| 4 | TF `enu -> os_sensor`, route, kept landmarks | `tools/localization_rviz_bridge.py` |
| 5 | Object tracking and 4-5 s prediction | `tools/object_prediction.py` |
| 6 | Route planner and drive recording | `tools/route_planner.py` |
| 7 | Measured-vs-planned charts | `tools/planner_plots.py` |
| 8 | 3D BEV scene and RViz | `tools/bev_scene_markers.py`, `config/rviz/bev_planning_3d.rviz` |

Options: `--plots` (the measured-vs-planned charts) and `--map-view` (the GPS vs LiDAR localization window), both
off by default; RViz and the speed monitor ([`tools/speed_monitor.py`](../tools/speed_monitor.py), read-only) open by
default, `--no-speed-monitor` leaves the monitor out; `--lanes` (route-following prediction instead of the HD map lanes), `--map`, and
`--tracker`: also start the Pure Pursuit path tracker on the localization poses (`bev_path_tracking`,
[`config/tracking/pure_pursuit.yaml`](../config/tracking/pure_pursuit.yaml), see [path tracking](path_tracking.md)). It
publishes `/camera_lidar_bev/path_tracking/status` (`steering_rad` road-wheel angle, `target_speed_mps`), the input the
DBW bridge reads (`bev_bridge/mila_run.py`, branch `bridge-actuation`); the tracker itself commands nothing. Checked
on 2026-11-27 with a simulated drive: 16.8 Hz, accepted by the bridge's input checks while tracking and rejected as
`localization_stale` once poses stopped. Its target speed only slows for curves and the route end: it does not
include the planner's stops for cars ahead, stop lines or crossings (not wired to the bridge yet). Ctrl+C stops only
what the script started; each part logs to `data/bev3d_<UTC>/`, and a part that exits prints its last log lines.

**Start the LiDAR before localization.** `run_localization_compare.sh --start-sensors` starts the Ouster in
**2048x10 (10 Hz)** when no driver is running; it reuses an existing driver, so starting
`start_lidar.py` with `ouster_baseline.yaml` first gives 1024x20. Measured on 2026-11-24 with all parts
running: LiDAR 20.0 Hz, localization 17.9 Hz, CenterPoint boxes 17.2 Hz.

## The 3D view

`config/rviz/bev_planning_3d.rviz` (fixed frame `os_sensor`, orbit view behind the car), fed by
[`bev_scene_markers.py`](../tools/bev_scene_markers.py):

- **Objects:** see-through 3D boxes with a heading tick, labelled with class and distance. Vehicles (car,
  truck, bus) violet, pedestrians amber, cyclists/motorcycles pink, other classes (barrier, cone) grey.
  Objects inside the planned path are drawn brighter and marked `in path`, or `LEAD` for the vehicle the
  planner follows.
- **Predicted paths** ([below](#object-tracking-and-prediction)): a fading line in the object's colour,
  2-sigma discs every second, a see-through box at the end of the horizon, `#id speed` or `parked` / `still`.
- **Planned trajectory:** a ribbon wider than the route, coloured by planned speed (green full speed,
  through yellow, to red stopping), with a tick every second.
- **Route (navtraj):** a thin blue-grey line on the road.
- **Stop signs and stop lines:** a red octagon on a pole and a white bar on the road for each kept stop
  sign; the stop line the planner is heading for gets a see-through red wall, `STOP 18 m (armed)` or `HOLD`.
- **Traffic lights are not drawn** in this view.
- Planner status text behind the car, e.g. `CRUISE 5.3->4.5 m/s (3 s)`.

Limits: RViz spaces out 3D text on this machine; a stopped plan has no ribbon (all points coincide).

The older live view `config/rviz/lidar_boxes_3d.rviz` remains: raw scan, CenterPoint boxes, route, kept
landmarks and the planner's own speed-coloured band (1.8 m wide). The driven path is a toggle there.
`config/rviz/landmarks_map.rviz` is a map-fixed (`enu`) overview of the whole route with the saved map,
route and enlarged landmarks; it needs only the RViz bridge.

## HD map in the 3D view

The HD map of 2026-11-25 (`hdmap_20261125_125612_20261125_1820`, its own LiDAR frame, no GPS) is aligned to the
saved map's `enu` frame by `tools/align_hdmap.py` (route ICP, then paint-to-paint 6-DoF ICP; median residual 0.22 m),
written to `maps/local_gps_recording_002/hdmap/hdmap3d_enu.json`. `tools/hdmap_publisher.py` (started by
`run_bev_3d.sh` when that file exists) publishes it latched on `/camera_lidar_bev/hdmap/markers`: kerbs red, lane
centres green (mapped drive direction) / orange (against it) / magenta (intersection turns), lane lines white /
yellow, crosswalks, stop lines and intersection outlines. Display "HD map" in `bev_planning_3d.rviz`; it follows the
car through the localization TF. `--layers` picks layers (`lane_boundary` is off by default). Known gap: stop sign
#40 is 21.7 m from the nearest HD-map stop line.

## CenterPoint 3D detection

`model:=centerpoint` runs CenterPoint-PointPillar (OpenPCDet, nuScenes weights, 10 classes) from
raw Ouster scans in native C++/TensorRT FP16 ([configuration](../config/perception/lidar_centerpoint_detector.yaml)).
It merges the last **3 sweeps** with the nuScenes time-lag feature, placing older sweeps with localization
poses; the newest sweep's rotation comes from the Ouster gyro (bias estimated online) because localization
arrives after the scan. Per-class score thresholds start higher for rare classes.

[Offline on the 2026-10-10 drive](../evaluation/centerpoint_multisweep_replay_001.txt) (no ground truth;
consistency proxies), 1 vs 3 sweeps: boxes present in the previous and next scan 47.3 % -> 55.8 %,
isolated boxes 28.3 % -> 21.2 %, vehicle position jitter 0.146 -> 0.125 m, detector time 16.3 -> 40.4 ms
median. Ouster-domain accuracy, distant recall and size/yaw accuracy remain unvalidated.

The model also regresses a per-box velocity (`vx, vy`, channels 8-9 of the head), which the detector
currently ignores; see [prediction](#what-limits-prediction-and-next-steps).

### Detection window: -32 to 70 m ahead

The model was trained on a 102.4 m square around the sensor (+-51.2 m). The detector now moves that window
**19.2 m forward**: **-32 to 70.4 m ahead**, +-51.2 m to the sides. It uses the same 512 x 512 pillar grid, so it
costs the same (about 11-17 ms per scan).
- **Fall back:** `bash tools/run_bev_3d.sh --lidar-window centered` (or `window:=centered` on the launch file)
  gives back +-51.2 m.
- **Settings:** in the [configuration](../config/perception/lidar_centerpoint_detector.yaml), `forward_shift_m`
  19.2, `shift_features` false and `compress_from_m` 32.
- **How the shifted grid works:**
  - The shift is a multiple of 1.6 m, the backbone's coarsest stride. With an 18.8 m shift, 11-26 % of the boxes
    near the car changed, even with true coordinates.
  - Pillars keep their true coordinates, so boxes up to about 32 m are the same as with the centred window
    (5,688 of 5,699 vehicles and people from -10 to 30 m on the 2026-10-10 drive).
  - Only the forward-coordinate input feature is compressed beyond 32 m, so the window's far edge reads 51.2 m as
    in training. Without this compression, far recall drops by about a third.

[Offline on the 2026-10-10 drive](../evaluation/centerpoint_front_window_001.txt) (1,680 scans, 3 sweeps, vehicles
within 30 m to the side; no ground truth). Far boxes are checked against the centred model once the car is 10-40 m
from the same place:

| Window | Found at 51-60 / 60-70 m | Confirmed 51-60 / 60-70 m | Boxes at 0-30 m |
|---|---|---|---|
| Centred +-51.2 m | — | — | — |
| **Moved, compressed (default)** | 56 % / 46 % | 61 % / 52 % | same as centred |
| Moved, true coordinates | 41 % / 31 % | 52 % / 43 % | same as centred |
| Scene moved back | 61 % / 50 % | 65 % / 54 % | about 40 % change |

- **Found:** in what share of scans a vehicle that was later seen close up was detected at that range.
- **Confirmed:** what share of the far boxes the centred model confirms close up. At 30-51 m both rise slightly:
  found 67 % to 71 %, confirmed 73 % to 75 %.
- Behind the car the window now ends at 32 m instead of 51 m.

### Fine-tuned CenterPoint (option)

`bash tools/run_bev_3d.sh --detector centerpoint_ft` runs CenterPoint-PointPillars fine-tuned on this rig instead of
the model above. The weights come from the 2026-11-25 drive and are averaged 50/50 with the nuScenes weights
(`models/centerpoint_pillar_ft`, README there).
- **Model:** +-76.8 m in every direction, 10 sweeps (0.5 s), nuScenes classes, score threshold 0.5.
- **Node:** [`tools/centerpoint_ft_detector.py`](../tools/centerpoint_ft_detector.py), with TensorRT engines built once
  on first use. It publishes the same topic as the C++ detector, so only one of the two may run.
- **Road heights:** the model was trained on point heights above the local road. Live, these come from the saved map's
  road-height grid ([`tools/build_ground_grid.py`](../tools/build_ground_grid.py), `MAP/ground_z_enu.npz`, built by
  `run_bev_3d.sh` if missing) and the localization pose.

On the package's sample clip (184 confident reference boxes):

| Road heights | Found | Extra |
|---|---|---|
| The clip's own | 183 | — |
| This map's grid | 162 | 8 |
| Map grid, pose one scan late (as in the car) | 155 | 14 |
| None (raw z) | 139 | 14 |

- **Speed at 20 Hz on the Thor:** 15 ms from receiving a scan to its boxes (p95 17), with the clocks locked by
  `sudo jetson_clocks`; 41-43 ms before the changes below.
  - **Clocks:** by default the CPU cores mostly run at 972 MHz of 2.6 GHz and the GPU clock varies. Locked, they
    took 27-30 ms down to 19 ms. `jetson_clocks` lasts until the next reboot.
  - **Parsing on the GPU:** the cloud's bytes are copied once (CPU and GPU share the Thor's memory), and a Triton
    kernel unpacks the fields and drops invalid and own-car points. It gives the same points as the CPU parser and
    takes 0.6 instead of 5.5 ms for a 131k-point cloud. The CPU parser remains for other layouts and `--no-triton`.
  - **Triton kernels** ([`tools/centerpoint_ft_kernels.py`](../tools/centerpoint_ft_kernels.py)):
    - The input points and pillars, bit-identical to the package's PyTorch code, take 2.7 instead of 9 ms.
    - The pillar encoder and the scatter into the bird's-eye-view canvas run in one pass in registers: 1.5 instead
      of 14 ms. The TensorRT encoder wrote a ~370 MB intermediate through the Thor's shared CPU/GPU memory.
  - **Canvas layout:** FP16 channel-last, the 2D network's own input layout (engine `rpn_fp16_hwc8.engine`, built
    once in ~5 min). Each pillar is one 128-byte write and the engine no longer reformats its input: 6.2 instead of
    7.5 ms.
  - **Priority:** the detector runs on the GPU's highest-priority stream.
  - **Accuracy:** on the 2026-10-10 drive 99.9 % of the boxes are within 1 cm of the TensorRT encoder's.
  - **Fallback:** `--no-triton` uses PyTorch, the TensorRT encoder and the FP32 canvas.
  - **Decoding all boxes at once:** heatmap cells above the threshold are gathered on the GPU in one pass, then
    circle NMS and the conversion to the sensor frame are vectorised. The box lists are identical to the package's
    decode in 100 of 100 drive scans, and it takes about 1 ms for ~20 boxes (6.6 ms in the package), whatever the box
    count. On the car (22-33 boxes per scan) decoding had taken 6-7 ms.
  - **Live per scan:** parse and place 2, input 1, pillars 2, encoder 1, 2D network 5, decode 1-3 ms.
  - **Without locked clocks** (after every reboot until `sudo jetson_clocks` is run again) the same test takes
    19-20 ms.
  - **Biggest remaining part:** the 2D network. INT8/FP8 on the tensor cores would need calibration and an accuracy
    check.
- **GPU load:** `--ft-max-rate 10` runs the network on every other scan and halves its GPU use; every scan still
  enters the sweeps.
- **Speed with these settings:** 18 ms per scan at a 0.5 threshold. It was 37 ms before the GPU kernels, with
  99.9 % of the boxes within 1 cm.

[On the 2026-10-10 drive](../evaluation/centerpoint_ft_vs_default_001.txt) (1,680 scans; the same no-ground-truth
checks as the window comparison above; vehicles within 30 m to the side):
- **Setup:** 5 sweeps, because these scans are 10 Hz, keeping the trained 0.5 s span. Poses come from the map's
  trajectory, taken to ENU for the road heights.
- **Compared with:** the default model with its moved window.

| | Detected at 30-51 / 51-60 / 60-70 m | Confirmed up close 30-51 / 51-60 / 60-70 m | In the scans before and after |
|---|---|---|---|
| Default (front window) | 71 / 56 / 46 % | 75 / 61 / 52 % | 54-76 % |
| Fine-tuned, score 0.5 | 67 / 45 / 35 % | 85 / 79 / 75 % | 70-89 % |
| Fine-tuned, score 0.3 (car; same class thresholds as the default) | 74 / 58 / 49 % | 74 / 68 / 64 % | 78-87 % |

- **Same thresholds:** the fine-tuned model detects more vehicles at every range (10-30 m: 77 against 73 %). At least
  as many of its far boxes are confirmed.
- **Its own 0.5 threshold:** fewer but much surer boxes.
- **Bias:** both checks use the default model's close-up boxes as the reference, which favours the default model.
- **Behind and to the sides:** it also covers 32-77 m behind, where the front window sees nothing.
- **Threshold:** `--ft-score 0.3` gives the score-0.3 row; the default stays at the model's 0.5.

## Stop signs, traffic lights and stop lines on the map

1. **Mapping drive:** with cameras running YOLO and localization, [`tools/map_landmarks.py`](../tools/map_landmarks.py)
   locates each camera `stop sign` / `traffic light` box in 3D from the LiDAR points inside it, converts it
   to the map frame, and merges sightings within 2.5 m. A landmark is confirmed after 3 sightings. Output:
   `maps/<map>/landmarks/landmarks.json`. One loop on 2026-11-24: 1,095 detections, 45 landmarks.
2. **Review:** [`tools/review_landmarks.py`](../tools/review_landmarks.py) serves a page on
   `http://127.0.0.1:8090/` (this machine only) with the landmarks on a top-down LiDAR map; click or tick
   to keep / drop, then **Save** writes `landmarks_reviewed.json` (the original is never changed). Kept for
   `local_gps_recording_002`: **stop signs #0 and #40, traffic lights #2, #3, #24, #25, #33**.
3. **Use:** the RViz bridge, planner and BEV view read only the kept entries.

**Stop lines are estimated**, not detected paint: a line across the road at the mapped-route point nearest
each stop sign. Treat them as approximate until checked against the painted line.

## Front-camera traffic-light check

[`tools/traffic_light_camera_view.py`](../tools/traffic_light_camera_view.py) (run with `../.venv/bin/python`)
runs `models/traffic_light_state_fp32.engine` (YOLO that detects a signal head and classifies red / yellow
/ green in one pass) on `/camera/front_wide/image_raw`, projects the kept mapped lights into the image, and
logs `data/traffic_light_eval_<UTC>/frames.jsonl` and `summary.json` (`--record` saves video).

About 2.5 minutes of driving on 2026-11-24 (front-wide, 1920x1080, 30 fps, model 8 ms median):

| Mapped light distance | Detected with a colour when in view |
| --- | --- |
| 0-20 m | 88 % (106/120 frames) |
| 20-40 m | 34 % (163/475) |
| 40-60 m | 20 % (206/1,051) |
| 60-100 m | < 2 % |

Only 14 % of the generic COCO `traffic light` boxes got a colour. The model sees the whole frame
downscaled to 640 px, so a typical 55 px signal head shrinks to about 18 px. Running it on full-resolution
tiles of the upper image, or inside the COCO boxes, is the likely fix (not done). "In view" ignores
occlusion and lights facing cross traffic, so the rates are a lower bound. The narrow front camera
(41 degrees, port 4.1.3.2), better suited to traffic lights, was not detected on USB on 2026-11-24.
**The planner does not use traffic lights.**

## Route planner (shadow mode) and drive recording

[`tools/route_planner.py`](../tools/route_planner.py) re-plans on every localization pose (~18 Hz) from
the measured state, over 8 s at 0.1 s:

- **Path:** the saved route, starting at the car and blending onto the route over max(8 m, 2 s of travel).
- **Speed:** min(cap, sqrt(lateral-acceleration limit / curvature)), reachable with comfortable braking. Curves at
  1.0 m/s^2 sideways (`--lateral-accel-mps2`); in turns (route radius under 30 m, `--turn-radius-m`) the limit rises
  to 1.5 m/s^2 at 15 m radius and tighter (`--turn-lateral-accel-mps2`), so the speed still falls as a turn
  tightens: 8.4 mph at 9.4 m, 10 mph at 13 m, 12 mph at 29 m. Until 2026-11-29 every turn was a flat 2.0 m/s /
  4.5 mph; you drove the same turns at 9-16 mph (1.5-1.8 m/s^2 median, `compare_drive_vs_plan.py`).
  `--turn-speed-mps N` caps every turn at N: **2.0117 m/s (4.5 mph) by default (2026-12-04)**, so all the route's
  turns are taken at 4.5 mph (0 = off, the curve rule only). The cap is the tracker's
  **4.4704 m/s (10 mph)** (`--max-speed-mps`, or `run_bev_3d.sh --max-speed-mph`).
- **Stop lines:** a full stop with the front bumper 0.5 m before each kept stop line, held 2 s, then released;
  re-armed when far behind it again. Driving through without stopping is logged as `passed`.
- **Front vehicle:** CenterPoint objects are tracked (constant-velocity Kalman filter; a track counts after
  detections in consecutive frames and is kept through dropouts of up to 1 s). The closest track in the lane
  corridor ahead (1.6 m half-width around the route) is followed with IDM: 4 m standstill gap plus 1.8 s time
  gap, its speed from the track (minus one standard deviation, so a new or uncertain track counts as slower).
- **Crossing and cutting in:** a moving object whose predicted path (constant velocity, 4 s; pedestrians 3 s)
  enters the corridor ahead is yielded to as if stopped where it enters, unless the car is through 1 s before it
  arrives. It must move across the lane clearly faster than its velocity uncertainty (0.5 m/s, pedestrians 0.4),
  for 0.4 s (pedestrians, cyclists) or 0.1 s (vehicles). The status line shows `yield: <class> entering lane in <t> s`.
- **Braking:** comfortable (1.5 m/s^2) for the cap and curves; up to 4 m/s^2 for stop lines and the lead
  vehicle, and up to 6.5 m/s^2 (`--emergency-decel-mps2`) only when 4 m/s^2 cannot stop in time.
  Acceleration limit 1 m/s^2. `--no-track-objects` restores the first version (raw detections, no tracking,
  no yielding).
- **Kinematics:** vehicle frame at the rear axle (1.25 m behind the LiDAR); planned vy is 0 (no slip),
  planned ay = v^2 x curvature. Measured values: linear fit of the last 0.5 s of localized rear-axle positions
  for velocity, quadratic over 1 s for acceleration, plus the Ouster IMU with gravity removed (0.2 s low-pass).

The decisions (stop lines, front vehicle, yielding, speed plan) are in
[`tools/planner_core.py`](../tools/planner_core.py) without ROS, so the simulation below runs the same code as
the car. About 5 ms per plan on the Thor.

### Smooth driving (2026-11-27)

The plan used to aim at the allowed speed one 0.1 s step ahead and brake on a fixed 1.5 m/s^2 curve at the last moment:
speed-measurement noise flipped the planned acceleration by more than 0.5 m/s^2 2,184 times on one simulated loop, and
stops ended at full braking. Now ([`planner_core.py`](../tools/planner_core.py), `PlannerConfig`):

- **Braking** for anything slower ahead (stop sign, red light, stopped or slower car, curve, turn, your zone) follows the
  constant deceleration that just reaches the most demanding of them, and starts as soon as that needs 0.5 m/s^2
  (`brake_start_decel_mps2`): early and gentle instead of late and firm. The last part of a stop is at most 0.8 m/s^2
  (`final_decel_mps2`, kept above the start value). A stop sign from 10 mph: braking from 19 m, about 8 s; from
  25 mph 43-73 m, 11-15 s. Until 2026-11-29 it was 0.3 / 0.5: 50-86 m and 15-21 s from 25 mph, against your 18-48 m
  and 6-10 s.
- **Acceleration changes** at most 1 m/s^3 (`jerk_mps3`), also across planning cycles. Braking that needs more than
  comfort, or for a car ahead with under 4 s to collision, is never delayed.
- **Curves**: the curve / turn speed holds until the rear of the car (4 m behind the LiDAR, `curve_back_m`) has left the
  bend; then the speed builds back up within the jerk limit, towards the allowed speed over 1 s (`speed_lookahead_s`).
- **Car ahead**: the following model's free-road term now uses the cap; against the stop-line speed it had asked
  -15 m/s^2 at 0.2 m/s.

Simulated (`tools/simulate_planner.py`, closed loop; `free_drive` is the whole loop without traffic), peak jerk / flips:

| Case | Before | Now |
| --- | --- | --- |
| Free drive around the loop | 12.7 m/s^3 / 2,184 | 2.1 m/s^3 / 0 |
| Red light | 7-10 m/s^3 / 246-392 | 1.7 (5.4 when the light is seen late) / 0-1 |
| Slower car ahead | 11.8 m/s^3 / 46 | 2.2 m/s^3 / 0 |
| Stop behind a stopped car | 2.8 m/s^3 / 0-1 | 0.6-1.3 m/s^3 / 0 |

Safety unchanged at 10 mph: 0 avoidable collisions in 400 traffic episodes, 0 red-light runs in 200 light episodes
(front bumper 0.5 m before the line), stops at both stop signs. At 20 mph 7 avoidable collisions (all cut-ins / pull-outs
that end up beside the car, partly from a 1.4 s tracking gap of the cutting-in car), against 3 before. A first version
that only added the jerk limit ran red lights (8-31 per scenario): late braking cannot be smoothed. See
[planner_smooth_free_drive.png](../evaluation/planner_smooth_free_drive.png).

### Compare your driving with the planner

Drive a loop yourself with the planner in shadow mode (no `--dbw`; every plan starts from your speed). Give it a cap
near your own speed, or the cap dominates the comparison:

```bash
bash tools/run_bev_3d.sh --max-speed-mph 25      # drive the loop, then Ctrl+C
/usr/bin/python3 tools/compare_drive_vs_plan.py  # newest data/drive_<UTC>; or give the folder
```

[`tools/compare_drive_vs_plan.py`](../tools/compare_drive_vs_plan.py) writes `compare.png` and `compare.json` into the
drive folder: your speed against the planner's target 1 s ahead and against the speed the current planner settings
allow there (cap, curves, turns, your zones), the difference along the route, accelerations, and per stop sign
(where each started braking, peak braking, where you stopped), per turn (your speed in / through vs what the planner
allows), following gap and comfort. In shadow mode the planner's braking numbers mean "if it took over from your speed
here", so a stop approached faster than it would shows hard planned braking.

### Roadside clutter: not stopping for what you drive past (2026-11-29)

On three loops the planner wanted to stop at route 420-440 and 660-740 m for 'people', 'bicycles', 'barriers' and
'cones' you drove through at 10-15 mph. Two kinds, found in the recorded detections:

- **Floating boxes** in the lane (tree canopy over the road): box bottom about 0.65 m above the road, where people
  and cars stand at 0. Small objects (person, bicycle, motorcycle, cone, barrier) whose box bottom is more than
  0.5 m up (`float_max_m`, road = LiDAR - 1.9 m `lidar_height_m`) are not obstacles.
- **Still objects at the road edge**, 1.7-2.0 m right of the route, mostly called 'person': mapped poles / posts, and
  bins or signs placed after the map was made. A still small object whose inner edge is at least 0.3 m beyond the
  car's side (`edge_margin_m`) and that has not moved towards the path in the last 1 s is
  - ignored when it is on fixed structure of the prior map (points 0.3-2.0 m above the road) or on a learned
    clutter spot (below);
  - otherwise, for a bicycle, cone or barrier, passed at 2.5 m/s + 8 x (clearance - 0.3 m) (8.7 mph at 0.47 m,
    16 mph at 0.9 m; mode `pass_by`, shown as "pass bicycle 12 m, 0.5 m clear @ 9 mph");
  - a **person** is still stopped for (`edge_pass_person_mps` 0): passing one even at 4.5 mph, a simulated person
    stepping out hit the car in 20 of 200 passes at 10 mph, against 2 when stopping (`edge_ped_steps_out`).
  Anything nearer the path, or moving towards it, is an obstacle as before.

Learn the clutter you pass from your drives (a spot: a still small object beside the path on >= 2 drives that you
drove past at >= 6 mph), then check the printed spots:

```bash
source /opt/ros/jazzy/setup.bash && source install/setup.bash
/usr/bin/python3 tools/learn_roadside_clutter.py     # newest 5 drives, or give data/drive_<UTC> folders
```

It writes `MAP/roadside_clutter.json`, read by the live planner at start. From the 2026-11-28/29 loops: route
684.5 m (1.7 m right), 697.5, 716.0 and 732.4 m (1.9 m right), all 'person'. On those loops the frames where the
planner wanted to stop for something you drove past went from 169 / 105 / 146 to 83 / 23 / 50 (the rest: a barrier
box 0.2 m beyond the car's side, kept a stop, and objects seen on one loop only). Detections have no box height in
the simulator, so the floating test only acts on the car and on recorded drives.

### No sudden stops for still small objects (2026-12-02)

Between the last traffic light (route 621 m) and the last stop sign (763 m), the plan braked at 4-6.5 m/s^2 for false
`person` / cone boxes 0.1-0.5 m beside the car's side, between it and the parked cars. The operator has the e-stop, so:
- **Still small objects in the path** (cones, barriers, bikes, people standing still) are braked for at most
  `still_small_max_decel_mps2` (1.5 m/s^2), never with the 4 m/s^2 follow braking or the 6.5 m/s^2 emergency braking.
  "Still" means within `still_small_moved_m` (1 m) of where the object was first seen and slower than
  `still_small_speed_mps` (1 m/s). Seen early, the car eases to a stop; seen too late for that, it does not stop.
  Vehicles, anything moving, and crossing or cut-in objects keep full braking. `--still-small-max-decel-mps2 0` turns
  this off.
- **Slowing to the pass speed** of roadside clutter beside the path is comfortable too (at most 1.5 m/s^2), like
  curves and speed zones.

Replay of the recorded drives (open loop, 621-763 m), plans braking harder than 2.5 m/s^2: 118 -> 6, 165 -> 73 and
30 -> 26. Simulation, 40
episodes each: a person standing beside the path, hard-brake episodes 6 -> 0; **a person stepping out in front of the
car, collisions 2 -> 5** (1 avoidable). This is the cost of relying on the operator's e-stop. Cones and people stopping
in the lane are still stopped for (0 collisions).
- **Oncoming vehicles passing beside the path** are not obstacles: moving towards the car along the road faster than
  `oncoming_min_mps` (1 m/s), not heading for the path, inner edge at least `oncoming_margin_m` (0.1 m) beyond the
  car's side. Big vehicles' boxes are 0.3-0.6 m too wide close by; a bus read 3.2 m. In the narrow street at
  644-684 m, oncoming buses, trucks and cars 2.4-2.8 m left of the route had counted as stopped objects and braked the
  plan at 6.5 m/s^2. Head-on in the car's own path, or turning across it, is still a stop.
  - **Replay, 2026-12-02 18:54 drive, 621-763 m:** hard-brake plans 145 -> 21, the hardest 6.5 -> 4.0 m/s^2.
  - **Simulation:** identical results in all 8 vehicle scenarios.
  - `--oncoming-min-mps 0` turns it off.

### T-junction at stop sign 0: wait for the main road both ways (2026-12-02)

After stop sign 0 (route 122 m) the route turns left onto the main road. The left-turn yield there only watched lane
167 (cars turning into your road), from a point 14 m past the stop line. Now, for the stops in `stop_yield_stops`
(default: stop 0):
- **Full stop, then wait:** after the full stop (`stop_dwell_s`), the car stays at the line while a vehicle on any
  lane of the junction that does not go its own way is in or next to its crossing, or will reach it within the time
  the car needs to get through from a standstill (about 10 s here). That covers the main road from the left (lanes
  168, 169), from the right (166, the lane you join) and cars turning in (167).
- **Go:** once those lanes have been clear for `left_turn_clear_s` (1 s).
- **A car seen only after it went:** stops it at the last safe place before the first crossing (the old waiting
  point, 136 m), never in the crossing lanes. Past that point it is committed.

Simulation, new scenario `intersection_cross_traffic` (a main-road car at 15-30 mph from either side, 40 episodes):
collisions 5 -> **0**, waited for the car 1 -> 21 times, 95th-percentile braking 5.7 -> 3.2 m/s^2. The oncoming
intersection scenarios still have 0 collisions.

Limits:
- **Detection range:** the car only waits for what is detected. The simulation sees 60 m and the fine-tuned detector
  76.8 m, so a car faster than about 30 mph can still appear only after the car went; it then stops before the first
  crossing.
- **Parked cars:** a vehicle parked on the main road within 12 m before its crossing counts as blocking, as for left
  turns.
- **Turning it off:** `--stop-yield-stops=` (empty) gives back the old behaviour.

### Left turns across oncoming traffic

The route turns left across oncoming lanes at intersections 0 (stop sign #0), 2 and 3 (traffic lights); at 1 and 4 it
goes straight and oncoming traffic passes in its own lane. `planner_core.load_left_turns` finds these from the HD map
(oncoming lanes whose chain crosses the route inside the intersection, extended straight back to 80 m where the map's
lane links stop) and puts a waiting point 2 m before the first crossing. While approaching, a tracked vehicle on one of
those lanes that will reach its crossing within the gap, is stopped within 12 m of it, or is in it (until its rear is
7 m past) makes the plan wait there (mode `yield_left_turn`, status `left turn: wait, oncoming car 38 m from the
crossing, 6.7 s`). The gap is at least 5 s (`left_turn_gap_s`), or the time this car needs until its rear is past the
far crossing + 2 s: from a standstill, 1 s to get going (`left_turn_start_s`), then 1 m/s^2 up to the turn's speed
(6.9 s at the waiting point of intersection 0, 9.4 s 10 m before it). An oncoming vehicle within 50 m that has been
braking for at least 1 s (>= 0.5 m/s^2 and >= 1 m/s slower) hard enough to stop 5 m or more before the crossing does not
block: it is stopping or turning off (`left_turn_brake_mps2`, `left_turn_stop_margin_m`). The lanes must stay clear 1 s
before it turns. This holds on green and on yellow; once the front is past the waiting point it completes the turn
(never stops in the oncoming lane).

Until 2026-11-29 the time to clear assumed 2 m/s all the way + 1.5 s (12 s 10 m before intersection 0) and ignored
braking: on the 18:59 drive it waited 5.5 s after the stop sign for a truck coming at 13 mph from 42 m away that was
braking to a stop 19 m before the crossing; now 3.3 s (it lets go once the braking is clear). Counting on the car's own
speed when rolling was tried and dropped: it decided to go late, then slowed for the turn and had to yield past the
waiting point (1.35 s post-encroachment time in simulation). Simulated with `intersection_oncoming_stops` (the oncoming
car brakes to a stop 6-15 m before the crossing) and `intersection_oncoming_slows_goes` (slows to 1-2 m/s 3-8 m before
it, then goes on: a rolling stop), 150 each at 10 and 20 mph, old -> new: no new collisions, closest gaps unchanged
(2.7 s / 4.05 s for a car that does not yield), waits 84 -> 78 and 129 -> 127 for a stopping car. One collision in
`intersection_oncoming_stops` (seed 2122) with both: a car stopped 6 m before the crossing is cut by the corner of the
turn, beside the route line, so not in the corridor; not fixed yet.

Simulated (`--scenarios intersection_oncoming intersection_oncoming_yellow`, 60 each): an oncoming car on its HD-map lane
that does not yield, timed to meet the ego. Green: 0 collisions in 34 crossing episodes (2 before the rule, which waited
in only 4), it waited in 29, closest post-encroachment time 3.2 s (0.4 s before); 26 passing episodes, 0 collisions.
Yellow (the light turns yellow 1-4 s before the ego reaches it, the oncoming car keeps coming): 0 collisions, the car
went first in all 60, closest 4.4 s. Other scenarios unchanged. Watch it: `bash tools/run_sim_live.sh --scenarios
intersection_oncoming_yellow intersection_oncoming`.

### Your own speed limits per stretch of road

```bash
/usr/bin/python3 tools/speed_zones.py      # then open http://127.0.0.1:8091/
```

[`tools/speed_zones.py`](../tools/speed_zones.py) shows the route on the top-down LiDAR map and as a speed profile
(grey: the automatic limit from cap, curves and turns; colour: with your zones), with the stop signs and signals.
Click two points on the route or the profile, or type the distances, enter the maximum speed in mph, Add, Save. It
writes `MAP/speed_zones.json` (`from_m` / `to_m`: metres along the route, `max_mph`). The planner loads it at start
and reloads it within a second of every save, also while driving (a file it cannot read keeps the previous zones and
logs an error). Zones only lower the speed: the plan takes the lowest of cap, curve, turn and zone, slows before a
zone with the comfort deceleration, and shows mode `zone` when a zone is what holds it back; the DBW bridge follows
the plan. Overlapping zones: the lower limit wins. `--list` prints the saved zones; `drive.csv` `speed_limit_mps`
records the limit in force at the car.

### Traffic simulation (safety test)

[`tools/simulate_planner.py`](../tools/simulate_planner.py) drives the mapped route closed loop: the planner runs
at 20 Hz, the car follows the plan's acceleration with a 0.3 s lag, and simulated road users are seen with 0.1 s
latency, 0.15 m noise, 10 % missed frames and occasional 0.2-1 s losses (occlusion). Ten scenarios with random
parameters along the whole route: slower lead, lead braking hard (3-8 m/s^2), stopped car, cut-in, parked car
pulling out, crossing pedestrian, crossing car, oncoming and parked cars (no braking wanted), stop-and-go lead, and
all at once; plus `replay`, the recorded traffic of a drive. A collision is **avoidable** if, when the object first
got in front of the car, stopping relative to it after 0.3 s needed at most 6.5 m/s^2; the others are cut-ins and
pull-outs right beside or a few metres ahead that braking cannot prevent.

```bash
python3 tools/simulate_planner.py --episodes 40                       # all scenarios, ~30 s on the Thor
python3 tools/simulate_planner.py --max-speed-mps 8.94 --label 20mph   # faster cap
python3 tools/simulate_planner.py --track-objects false --label old   # first version, for comparison
python3 tools/simulate_planner.py --scenarios cut_in --episode-seed 3021 --trace trace.csv   # replay one episode
```

400 episodes (40 per scenario), results in `evaluation/planner_sim_*.json`:

| | 10 mph cap, first version | **10 mph, tracked (live default)** | 20 mph, first version | 20 mph, tracked |
| --- | --- | --- | --- | --- |
| Collisions (all / avoidable) | 50 / 7 | **20 / 0** | 69 / 9 | 29 / 3 |
| Lead brakes hard / stopped car: collisions, time to collision < 1.5 s | 3, 14 | **0, 0** | 3, 25 | 0, 0 |
| Crossing pedestrian / car collisions | 12 / 11 | **1 / 0** | 9 / 18 | 1 / 1 |
| Cut-in / pull-out collisions (tracked: none avoidable at 10 mph) | 10 / 9 | 10 / 9 | 12 / 17 | 11 / 15 |
| With 5 % ghost detections: episodes with hard braking (> 3 m/s^2), oncoming + stop-and-go | 0 | 4 | | |

What the simulation found in the first version and what changed:

- **A missed detection forgot the car ahead.** One missed frame (CenterPoint misses some) set the lead to none and
  the plan accelerated, even towards a stopped car seen 0.1 s before; it reached it after a few flickers.
  Tracks now coast through dropouts.
- **A newly seen car counted as stopped** (its speed came from differencing two frames), so every cut-in caused
  hard braking; the speed now comes from the track.
- **Crossing objects counted only once inside the lane**, too late at the crossing; they are now yielded to from
  their predicted path.
- **Braking was capped at 4 m/s^2** even when that could not stop in time; harder braking is now allowed then.
- Scattered false detections chained into a "confirmed" obstacle in the first tracker version (hard
  braking, 31 of 80 episodes): tracks now need consecutive frames and young tracks expire after 0.3 s.

On the real 20-minute drive `drive_20261126T013444Z` (replayed open loop, the car where it really drove) the
tracked planner had a lead in 2,261 frames (first version 1,703) and yielded 22 times (219 frames), 9 of them to
objects that did enter the lane within 5 s; the other 13 were mostly pedestrians and two-wheelers near the
road that did not (precision 41 %, after tightening from 11 of 51). Closed-loop `replay` of real traffic is only
a progress / false-braking check (the replayed cars do not react, and cars that were following the recording car
end up in front of a slower simulated car): both versions made the same progress (106 m per 30 s).

### Traffic lights (simulation)

The planner knows the three signalized intersections on the route: the five kept traffic lights grouped by the
nearest HD-map intersection (`planner_core.load_signals`), each with a stop point at the HD stop line the route
crosses, else 1 m before the route enters the intersection: intersection 1 (lights #2, #3) at route 263 m,
2 (#24, #25, the far-side heads 20 m off the route) at 400 m, 3 (#33) at 625 m. Rules: a colour is accepted after two
alike in 0.5 s (one wrong frame is ignored) and held 2 s; **red** is a stop target (front bumper 0.5 m before the
line); **yellow** stops if 3 m/s^2 is enough (`--yellow-max-decel-mps2`), else goes through, decided once per
yellow; **green** goes; a light **not seen** is a stop within 30 m (`--unknown-light stop`, the default since
2026-11-29), or ignored with `go`; a green accepted in the last 8 s stands within 10 m of the stop point when the
light goes out of view there (`light_green_carry_m` / `_s`). Live colours come from `bash tools/run_traffic_lights.sh`
(narrow front camera, TLNet, `tools/traffic_light_mapper.py`: per signal on `/camera_lidar_bev/traffic_lights/mapped`,
read by `route_planner.py`); the status line shows `signal <id> <distance> m: <colour>`.

**Light colours flickered** red / green on the 2026-11-29 drives (signal 2 read red on green in half the frames
while pulling away): its own weak green box dropped out and the mapper took the neighbouring head's red box 130 px
away; at 100-120 m the same ~16 px box was classified red and green in turn. The mapper now (`LightMapper`) finds
one image offset per frame for all lights (the projections are off together by ~40 px: pose and calibration) and
matches only within a tight window around it, ignores boxes called 'other', changes a light's colour after 3 alike
readings, and gives no colour beyond 90 m (`--max-range-m`; from 25 mph a gentle stop needs about 60 m;
`--legacy-matching` for the old way). Replayed on four drives with `tools/eval_light_mapping.py`: colour changes 129
(79 that cannot be real: back within 1 s, or green -> red) -> 6 (2); a colour in 88-100 % of the frames within 60 m
(the mapped light matched in 100 / 99 / 93 / 96 % of frames at 0-20 / 20-40 / 40-60 / 60-90 m). Check new drives with
`/usr/bin/python3 tools/eval_light_mapping.py data/drive_<UTC> ...` (ROS sourced).

`python3 tools/simulate_planner.py --scenarios light_red light_green light_yellow light_cycle light_red_queue --duration-s 45`
simulates red then green, always green, yellow when the car is 0.5-6 s from the line, a random fixed-time cycle, and
red with 1-3 stopped cars queued at the line. Colours are seen like the measured front camera: 95 % per frame within
40 m, 90 % at 40-90 m (since 2026-11-29; the table below used the earlier 88 / 34 / 20 % at 0-20 / 20-40 / 40-60 m)
and 3 % wrong colour (`--light-perfect` for always right). With the new rates `stop` and `go` give the same results
(0 red-light runs, 80 episodes per scenario at 10 and 20 mph): an unseen light only matters when the camera fails. 200 episodes per row
(40 per scenario), results in `evaluation/planner_sim_lights_*.json`, example episodes in
[planner_sim_lights.png](../evaluation/planner_sim_lights.png):

| | Red-light runs | Yellow: stopped / went through | Stops on green | Hard braking episodes |
| --- | --- | --- | --- | --- |
| 10 mph, unseen = go | 0 | 56 / 7 | 1 | 2 |
| 10 mph, unseen = stop | 0 | 56 / 7 | 1 | 2 |
| 20 mph, unseen = go | **3** | 38 / 12 (1 ran red) | 2 | 42 |
| 20 mph, unseen = stop | 0 | 40 / 11 | 2 | 11 |
| 20 mph, colours always seen | 0 | 42 / 9 | 2 | 14 |

Stopped at red: front bumper 0.3 m before the line (median); moves 1.5 s after green (colour filter + 0.3 s
actuator lag); in a queue it stops about 9.5 m back behind the cars and leaves 4.4 s after green. All three red
runs were at intersection 2, whose lights are far-side heads 20 m off the route: from 20 mph the camera recognised
red only about 12 m before the line, too late to stop comfortably, so the car stopped about 1 m past it. Treating an
unseen light as a stop removes them and also halves hard braking at 20 mph, for slightly less progress; at 10 mph
the camera range is enough either way. Before using lights live: publish the front-camera colour per signal, and use
`--unknown-light stop`.

**Watch it live:** `bash tools/run_sim_live.sh [--scenarios light_yellow light_red light_red_queue light_cycle]
[--max-speed-mps 8.94] [--unknown-light stop] [--rate 2]` plays the same simulated episodes in real time in the 3D view
with predictions and charts (own ROS domain 78, [`tools/sim_live.py`](../tools/sim_live.py)): each signal as a pole
with its true colour (big lamp) and what the planner believes (small lamp, grey = not seen), its stop line red when
the plan stops for it and green when it goes, `STOP` / `GO` with the distance, the true road users as thin outlines
over the detected boxes, and a status line (scenario, light, decision, crossing colour, collisions). Each episode's
result is printed in the terminal. Any traffic scenario works too (`--scenarios cut_in crossing_ped ...`).

**Replay a recorded drive through the current planner** (3D view and charts, own ROS domain 77, nothing from the
car's domain): `bash tools/run_planner_replay.sh [--bag data/drive_<UTC>/bag] [--start-s 870] [--duration-s 300]`
(`--old-planner` for the first version). Without ROS, `python3 tools/compare_planner_replay.py` runs both versions
over a whole exported drive and writes `evaluation/planner_replay_<drive>.json` and a speed / gap / mode chart. On
`drive_20261126T013444Z`: sudden one-frame plan drops (a flickering detection) 36 -> 11, plan jumps > 2 m/s 161 -> 72,
14 yield events (196 frames), same planned speed against driven (median +1.0 m/s: you drove above the 10 mph cap).

Limits: the simulated traffic does not react, there is no lateral planning (the plan only brakes), and
the car model is a speed lag, not vehicle dynamics. Nothing here has been run with the planner in control of the
car.

**Charts** ([`tools/planner_plots.py`](../tools/planner_plots.py)): last 30 s of vx, vy, ax, ay, measured
(localization cyan, IMU magenta) against the plan's target (yellow, speed 1 s ahead), and the newest plan's
speed / ax / ay over its horizon.

**Recording:** every planner run writes `data/drive_<UTC>/`:

| File | Contents |
| --- | --- |
| `drive.csv` | one row per cycle: pose, route progress, lateral / heading error, measured vx vy ax ay and yaw rate, IMU ax ay, planned speed / acceleration now, +1 s, +3 s, mode, stop-line distance and state, lead class / gap / speed / desired gap, plan time |
| `plans.jsonl` | every full 8 s plan (t, x, y, v, ax, ay) |
| `metadata.json` | parameters, map, stop lines, vehicle geometry, git commit |
| `bag/` | MCAP: localization odometry and status, `/imu`, `/tf`, 3D detections, planner trajectory and state, object predictions; `--bag-points` adds raw `/points` (large). About 20 MB per minute without points. |

## Object tracking and prediction

[`tools/object_prediction.py`](../tools/object_prediction.py) places each CenterPoint box in the map frame with
the localization pose of the same scan (removing the car's motion), tracks it, and predicts **5 s for
vehicles and cyclists, 4 s for pedestrians**. Models are in [`tools/prediction_models.py`](../tools/prediction_models.py):

- **Vehicles:** IMM filter (straight + coordinated turn) on position, speed, heading and turn rate, also
  using CenterPoint's box heading; predicted turns stop after 90 degrees.
- **Cyclists and pedestrians:** constant-velocity Kalman filter (the box heading made cyclists worse).
- Association by Mahalanobis gate + Hungarian per class group; confirmed after 3 matches, dropped after 1 s.
- Tracks slower than 1.5 (vehicle), 1.0 (cyclist), 0.5 (pedestrian) m/s are shown as parked / still.
- **Vehicles follow the HD map lanes** (rule-based, [`tools/hdmap_lanes.py`](../tools/hdmap_lanes.py); on by
  default when `MAP/hdmap/hdmap3d_enu.json` exists, `--lanes route` for the older mapped-route following,
  `--no-lanes` for the filter alone): the lane is matched by position, heading and whether its turn over the
  next 15 m fits the car's turn rate; at forks the branch matching the turn rate is taken; mapped stop lines give
  a stop (braking from 1.5 m/s^2 needed, 1.5 s wait, then 1.5 m/s^2 away), and the offset from the lane centre fades
  out over 1.5 s. A curve speed limit made predictions worse on both drives and is off.
- Publishes `/camera_lidar_bev/prediction/markers` and `/camera_lidar_bev/prediction/objects` (JSON).

**Benchmark** ([`tools/eval_prediction.py`](../tools/eval_prediction.py)) on the recorded 24-minute drive
`data/drive_20261124T213905Z` (28,135 frames): ground truth is where each object was actually detected
afterwards (one reference tracker for all methods). First half for tuning, second half held out.
Median error in metres (moving objects):

| Object (held-out second half unless noted) | cv (first version) | **imm (live default)** | imm + lanes |
| --- | --- | --- | --- |
| Vehicle, straight, 3 s | 1.92 | **1.54** | 1.77 |
| Vehicle, all, 5 s | 3.69 | **2.36** | 2.85 |
| Vehicle, average over 5 s (ADE) | 1.28 | **1.15** | 1.17 |
| Vehicle, turning, 3 s (first half; 50-54 samples) | 6.70 | 6.62 | 5.82 |
| Vehicle, straight, 3 s (first half) | 3.95 | 3.65 | 3.70 |
| Cyclist, 3 s | 0.87 | 0.87 | 0.87 |
| Pedestrian, 3 s / 4 s | 0.40 / 0.55 | 0.40 / 0.55 | 0.40 / 0.55 |

Moving vehicles predicted to stay put: 13 % (first half), 5 % (second half); parked vehicles predicted to move:
about 1 %. Full numbers: [prediction_benchmark_drive_20261124T213905Z.json](../evaluation/prediction_benchmark_drive_20261124T213905Z.json).
The first half has more moving traffic and larger errors than the second. On a synthetic steady turn
(6 m/s, 0.2 rad/s) IMM is 2.2 m off at 3 s, against about 5 m for a straight-line guess. The replay data, the
benchmark and the models run on any PC without ROS: see [prediction development](prediction_development.md).

**HD map rules** (`imm+hd`, vehicles only; cyclists keep `imm`, the lane centre made them worse), median vehicle
error in metres on both recorded drives (first half / second half):

| Drive, half | 3 s straight, imm | 3 s straight, **imm+hd** | 5 s all, imm | 5 s all, **imm+hd** | turning 3 s, imm / imm+hd |
| --- | --- | --- | --- | --- | --- |
| 2026-11-24, first (busy, 54 turns) | 3.65 | **3.58** | 7.97 | **7.51** | 6.62 / **5.93** |
| 2026-11-24, second | **1.54** | 2.02 | **2.36** | 2.93 | 3 samples |
| 2026-11-26, first | 2.64 | 2.64 | **4.97** | 5.04 | 1 sample |
| 2026-11-26, second | 3.07 | **2.91** | 4.69 | **4.16** (mean 6.94 vs 8.30) | - |

Better in the busy and turning cases and on the new drive's held-out half, worse on the quiet second half of the
first drive. The error is still mostly speed (along the lane, about 2.1 m at 3 s against 0.4 m sideways), which a
map cannot fix. Building it found and fixed: matching a car that had passed a lane's end to that lane (3 m short),
putting cars going straight on the turn lane that starts at the same place (27-42 m off), the zigzag in the mapped
centre lines (shortened paths and fake curvature), and stop lines attached to lanes that only pass near them.
Diagnose with `python3 tools/eval_prediction.py --dataset datasets/prediction/drive_20261126T013444Z.npz`.

### What limits prediction and next steps

On moving vehicles at 3 s the error is almost all **along the direction of travel** (median 3.4 m) rather than
sideways (0.35 m):

- **New tracks:** in a track's first 10 updates (~0.5 s) the speed error is 2.7 m/s and the 3 s error 8 m,
  because a new track starts at zero speed. Decoding CenterPoint's own velocity output would give a speed
  from the first frame.
- **Braking / accelerating:** about +-5.3 m along-track at 3 s; a constant-speed model cannot anticipate it.
- Steady speed: 2.3 m median at 3 s. Turning vehicles are few in this drive (about 50 samples).

Lane markings mainly help turns and lane assignment, not the speed error. A learned predictor needs more
recorded drives (the recordings label themselves: the real future is in the later frames) and is not started.

## Lane markings on the map (in progress)

[`tools/extract_lane_markings.py`](../tools/extract_lane_markings.py) finds road paint in the saved map from
its LiDAR intensity (paint is retro-reflective) and writes
`maps/local_gps_recording_002/lane_markings/lane_markings.json` and a preview image. First pass: 264
markings, about 1.4 km (lane, edge and centre lines, crosswalk stripes, stop-line candidates). Centre lines
and crosswalks look good; short lane/edge fragments and most stop-line candidates are noise. Cleanup and an
RViz publisher are being finished; the markings are not in the 3D view yet.

## Tree removal (optional, off)

[`tools/remove_map_trees.py`](../tools/remove_map_trees.py) marks map voxels whose points scatter through a
volume (leaves) rather than forming surfaces, more than 1 m above the local ground, keeping columns around
kept landmarks (39 % of the saved map's points). `localization_rviz_bridge.py --remove-trees` then publishes
the map and live scans without trees. The live views show the raw scan; localization and detection always
use the full data.
