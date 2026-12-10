# Test plan: cameras for far vehicles at intersections

**Goal.** Before the planner turns or crosses at an intersection, it must know about vehicles approaching on the
other roads early enough to wait for them. The LiDAR detector (CenterPoint, grid +-51.2 m) does not reach far
enough. This plan tests whether the cameras close that gap:

- **T-junction, waiting on the side road (the stem):** the **side cameras** watch both directions of the road
  being joined (`front_left` for traffic from the left, `front_right` from the right).
- **Four-way intersection (and passing a T on the main road):** the **narrow camera** watches the **opposite lane**
  for oncoming traffic, which matters most when turning left across it.

Status: plan. The coverage analysis and the inference timing below are done; the tools marked *to build* are not.
Real-time inference comes first: every design choice below keeps the cameras at full rate within a 100 ms budget.

## Why: what each sensor can see

[`tools/intersection_camera_coverage.py`](../tools/intersection_camera_coverage.py) (calibration rig_20261125, HD
map roads extended straight for 120 m, a 1.5 m tall car in the inbound lane counted as visible at >= 10 px at the
640 px detector input). Farthest visible distance **from the intersection centre**, in m
([`evaluation/intersection_camera_coverage.json`](../evaluation/intersection_camera_coverage.json)):

| Intersection (route position, what the route does) | Approach | narrow | wide | left | right | LiDAR grid |
| --- | --- | --- | --- | --- | --- | --- |
| 0 (125 m, 4-way, left turn) | opposite | **117** | 11 | 9 | - | 33 |
| | left / right | - / 15 | 19 / 40 | **60** / - | - / **75** | 42 / 59 |
| 1 (264 m, T, straight on the main road) | opposite | **119** | 14 | - | - | 35 |
| | side road (left) | - | 17 | **61** | - | 43 |
| 1, waiting on the side road (stem) | left / right | - | 18 / 22 | **71** / - | - / **70** | 51 / 51 |
| 2 (401 m, 4-way, left turn) | opposite | **114** | 8 | - | - | 30 |
| | left / right | - / 9 | 36 / 34 | **63** / - | - / **69** | 49 / 52 |
| 3 (625 m, 4-way, left turn) | opposite | **119** | 14 | - | - | 35 |
| | left / right | - / 9 | 21 / 30 | **64** / - | - / **73** | 47 / 55 |
| 4 (768 m, T, straight on the main road) | opposite | **120** | 15 | - | - | 36 |
| | side road (left) | - | 17 | **64** | - | 45 |
| 4, waiting on the side road (stem) | left / right | - | 18 / 21 | **71** / - | - / **71** | 51 / 51 |

The cameras point: narrow straight ahead (39 deg wide), wide straight ahead (117 deg), left 56 deg left (74 deg wide),
right 54 deg right (73 deg wide). The side cameras' views meet the cross roads squarely from a stem; the narrow
camera's 39 deg covers the opposite lane to 114-120 m. The wide camera sees everything but shrinks it 3x, so a car
is too small beyond about 30 m from the car.

**How far is needed** (distance from the centre an approaching car must be seen at, so the car can wait for it):
the time to clear the conflict times the other car's speed. Turning left across the opposite lane from a stop takes
about 5.5 s; turning from a T stem into the road about 7.5 s (US design guidance for intersection sight distance).

| Other car's speed | Left turn across opposite lane (5.5 s) | Joining from a T stem (7.5 s) |
| --- | --- | --- |
| 25 mph (11.2 m/s) | 62 m | 84 m |
| 30 mph (13.4 m/s) | 74 m | 101 m |
| 35 mph (15.6 m/s) | 86 m | 117 m |

So: the **narrow camera covers left turns up to 35 mph** of oncoming traffic, while the LiDAR (30-36 m) covers
only slow traffic. The **side cameras (60-75 m) cover cross traffic up to about 20 mph for joining from a stem**
(the LiDAR, 51 m, less): enough for these residential streets, short of 25 mph. These are predictions; the test
below measures them.

## Real-time first: inference speed

Real-time inference is the first requirement: a far vehicle seen late is no better than one not seen. Budget,
from the camera exposure to the vehicle being in the planner's tracker: **<= 100 ms (95th percentile)**, every camera
at its full rate, and the LiDAR detector and localization keeping 17 / 18 Hz.

**Measured on the Thor GPU (2026-11-27, trtexec, engines as deployed):**

| Engine | Alone, median | All together at real rates (4 cameras x 30 Hz + LiDAR 20 Hz): median / 99th percentile |
| --- | --- | --- |
| YOLO11n camera detector, 640 px, FP16 | 1.27 ms (800 / s) | 1.2-1.3 ms / 3.7-4.1 ms |
| CenterPoint backbone + head, FP16 | 4.5 ms | 3.7 ms / 7.0 ms |

The GPU was about 6 % busy with all five running at their real rates. Only when every engine runs as fast as it
can does contention appear (YOLO 10.6 ms, CenterPoint 24 ms median), which the car never does. **So the network
is not the bottleneck; everything around it is.** Measured earlier on this car: the lane detector took 230-300 ms
until each camera got its own process, the resize moved to the GPU and only the newest image was kept (then
17-40 ms); CenterPoint with 3 scans took about 47 ms, of which the network was 4-5 ms: the rest was merging the
scans and grouping points on the CPU (16 ms) and a slow pillar feature kernel (17 ms). Moving both to the GPU
(2026-11-28) brought it to 9.9 ms. The risks for the far-vehicle cameras are the same:

| Stage | Risk | Design rule |
| --- | --- | --- |
| Capture and MJPG decode | 1600x1200 MJPG at 30 fps decoded on the CPU, twice for the side cameras | decode on the Thor's hardware JPEG decoder (nvJPEG / NVJPG); or capture the side cameras at 15 fps, enough at an intersection wait |
| Image transport | a raw 1600x1200 image is 5.8 MB; through DDS between processes it costs copies and queueing | run the detector in the camera process (or ROS intra-process / shared memory); publish boxes, not images |
| Pre-processing | CPU resize / letterbox | resize and normalise on the GPU (as the lane node does) |
| Queues | stale images processed in order | keep only the newest image (queue depth 1); drop, never queue |
| Work | four cameras all the time | run the side cameras' detector only near an intersection (HD map: within 60 m of one, or stopped on a stem); the narrow camera always (it also serves car following) |
| Far-vehicle placement and fusion | Python per box | numpy-vectorised per frame; HD-lane lookup with a prebuilt index; target < 2 ms per frame |
| Engines | the YOLO engine was built on another device (TensorRT warns) | rebuild all engines on the Thor before measuring |

Options that keep the speed while seeing farther: crop the side cameras to the road band (1280x384 at the detector
instead of the whole 1600x1200 shrunk to 640: objects 2x larger for about 1.2x the network time, i.e. about 1.6 ms),
and the narrow camera's centre band at full resolution. The CenterPoint grid shifted forward (640x512) costs about
1.25x the network time (about 5.7 ms).

**Measured in every test run** (logged per frame with stamps): exposure to image received, decode, pre-processing,
network, placement, publish to tracker input; per camera the output rate; CenterPoint and localization rates;
GPU and CPU load. The run passes only if the budget holds over the whole run, not on average.

## What to build (*to build*)

1. **Calibration:** the side-camera launch (`front_side_cameras.launch.py`) still loads rig_20261124; switch the
   four cameras to rig_20261125.
2. **`tools/far_vehicle_camera.py`** (live and offline): for each camera's YOLO boxes (car, truck, bus, motorcycle;
   the existing YOLO11n detector, `/camera_lidar_bev/<camera>/detections_2d`) place the vehicle on the road: the ray
   through the box's bottom centre meets the HD-map road surface; keep it only if it lands in an **inbound lane of a
   relevant approach** (opposite lane for the narrow camera, the cross roads for the side cameras), and cross-check
   the range from the box width (car about 1.8 m wide, 4.5 m long when seen side-on). Publish the vehicles in the map
   frame (`/camera_lidar_bev/far_vehicles`) with range, lane and camera.
3. **Fusion into tracking:** the planner tracker takes far camera vehicles as detections of their own type (lower
   position weight along the lane), so a car seen by the camera at 100 m continues as the same track when the LiDAR
   picks it up at 50 m.
4. **`tools/eval_far_vehicles.py`** (offline, on the recordings below): the metrics.

## Recording

For each run: the full stack (`bash camera_lidar_bev/tools/run_bev_3d.sh`), the four cameras with YOLO, and a bag
with the **raw LiDAR scan** (planner `--bag-points`, about 1 GB per minute), all `detections_2d` topics, camera info,
and each camera's image throttled to 2 Hz (for checking and labelling; full-rate images do not fit).

| Run | Where | Repeat | Purpose |
| --- | --- | --- | --- |
| A | The loop as driven (intersections 0-4), normal traffic | 5 loops, 2 of them at busy times | narrow camera on the opposite lane at 0-4, side cameras on the side roads at 1 and 4 |
| B | Into the side roads at intersections 1 and 4, stop on the stem, wait 30 s per side, then join | 10 stops each | side cameras both directions from a stem |
| C | As A at dusk or in low sun | 2 loops | glare and exposure (the narrow camera saturated in sun at manual exposure 300) |
| D | Staged: a second car driven by a helper, approaching on the opposite lane and on a cross road at a steady 20 / 25 mph, from 150 m | 5 passes each | ground truth with known speed; distance by the helper car's GPS log if available |

Stop at each intersection for at least 5 s even where the route does not require it, so the cameras get a steady
view of the approaches.

## Ground truth

There are no labels, so the truth comes from where the vehicle later is:

1. **Back-extrapolated LiDAR track (main):** a vehicle the LiDAR tracks reliably inside 40 m on an approach lane is
   followed back in time along its HD-map lane at its measured speed. That gives where it was when it was 60-120 m
   out. A camera detection at that time matches if it is on the same lane within max(5 m, 10 %) along the lane.
   Only vehicles with steady speed (speed change < 1.5 m/s over its last 3 s) are used.
2. **Helper car (run D):** its speed is known and steady; its GPS track gives the true distance if logged.
3. **Hand check:** about 300 sampled camera vehicles (from the 2 Hz images, balanced over cameras and distance) checked
   on a review page like `tools/review_landmarks.py`: real vehicle on that approach, yes or no.

## Metrics, per camera and approach type (opposite lane / cross road from stem / side road from main road)

| Metric | Definition |
| --- | --- |
| First-detection distance | distance from the intersection centre when an approaching vehicle is first confirmed (2 of 3 frames); median and 10th percentile; per sensor: LiDAR alone, camera alone, fused |
| Detection rate by distance | share of frames a truth vehicle is detected, in 20 m bins out to 120 m |
| Along-lane distance error | camera range vs truth at 60-80, 80-100, 100-120 m (median, 90th percentile) |
| Speed error | from the camera track before the LiDAR sees it |
| False vehicles | camera vehicles on a relevant lane with no truth vehicle, per intersection stop |
| Missed while turning | truth vehicles inside the needed sight distance when the planner would start the turn, and not seen |
| Speed (first) | per stage and end-to-end latency (exposure to tracker input) median and 95th percentile, each camera's output rate, CenterPoint and localization rates, GPU and CPU load |

## Pass criteria

- **Narrow camera, opposite lane:** 10th-percentile first-detection distance >= 90 m from the centre (35 mph left turns);
  detected in >= 80 % of frames at 60-100 m; along-lane error <= 10 % at 100 m.
- **Side cameras, from a stem:** 10th-percentile first-detection distance >= 60 m each way; >= 80 % of frames at
  40-60 m; along-lane error <= 10 % at 60 m.
- **Speed (checked first; failing it fails the run):** exposure to tracker input <= 100 ms at the 95th percentile;
  narrow camera at 30 Hz and side cameras at >= 15 Hz with no dropped-frame backlog; CenterPoint >= 16 Hz and
  localization >= 17 Hz with all cameras running.
- **Both:** <= 1 false vehicle per 10 intersection stops on a relevant lane; no truth vehicle missed inside the
  needed sight distance at 25 mph.

If the side cameras fall short of 84 m for 25 mph joining traffic, the fallbacks are a higher detector input size
for the side cameras only (crop the road band, 1280 px wide), or treating the side roads' speed as 20 mph and
creeping forward from the stem for a better view.

## Decisions it answers

1. Does the narrow camera's reach hold on the road (glare, exposure), and is its exposure setting usable as is?
2. Are the side cameras enough to join from a T stem on these streets, or is a higher detector resolution needed?
3. Should the planner's crossing check use camera vehicles (with the fusion above) before the LiDAR sees them?
