# HD map: recording 20261125_125612, version 20261125_1820

Lane-level HD map of a ~1 km loop around one block, labelled from the 7 cameras and the Ouster OS1-128
LiDAR of recording `20261125_125612`. It was auto-labelled, then reviewed and corrected by hand in the review tool,
and last saved 2026-11-25 18:20.

## What is in this zip

| path | content |
|---|---|
| `hdmap3d.json` | every map element as a 3D polyline or polygon, grouped into layers, with ids, attributes and an RGB colour |
| `hdmap3d.ply` | the same lines as a PLY line set with coloured edges. Opens directly in Open3D (`read_line_set`), CloudCompare, MeshLab |
| `poses.csv` | vehicle LiDAR pose for each of the 4373 scans, used to put the map into the LiDAR frame of any scan |
| `hdmap_overlay.py` | Python loader for the map and poses, needs only numpy (Open3D optional) |
| `av2/log_map_archive_20261125_125612.json` | the map in **Argoverse 2** vector-map format: lane segments, pedestrian crossings, drivable areas |
| `av2/extras_20261125_125612.json` | what AV2 has no slot for: stop lines, intersections (outline + turn lanes), painted lines and curbs |
| `source/hdmap_edit.json` | the editable source map, in the review tool's own schema |
| `source/qa_report.json` | automatic QA of this version |
| `preview/overview.jpg` | the whole map from above |
| `preview/lidar_overlay_check.jpg` | the map drawn over 3 raw LiDAR scans, to check alignment |

## Contents

| element | count |
|---|---|
| lanes | 131 (52 of them are turn lanes inside intersections, 1 parking) |
| painted lane lines | 39 |
| curbs / road edges | 54 |
| crosswalks | 22 |
| stop lines | 8 |
| intersections (outline + turn lanes) | 6 |
| AV2 lane segments | 130 |
| AV2 drivable areas | 8 |

QA: **0 errors, 4 warnings**. Warnings: lane_line 102 DOUBLE_SOLID_YELLOW has paint support 50%; lane_line 103 DOUBLE_SOLID_YELLOW has paint support 0%; lane 68 right kink 11 deg/m; lane 68 center kink 9 deg/m. Info items are lanes that end at the edge of the mapped area.

## Coordinate frames

All coordinates are in metres.

* **map**: the frame everything is stored in. It is the Ouster *calibration* frame (x forward, y left, z up) of
  LiDAR scan 0, at the start of the drive. z is the road-surface height. The map is **not georeferenced**, because the
  recording has no GPS.
* **calib**: the calibration frame of LiDAR scan *k*. `X_map = T_map_from_calib[k] @ X_calib`, taken from `poses.csv`.
  The poses are LiDAR odometry with a loop closure; consecutive scans agree to about 3 cm.
* **os_lidar**: the frame of the raw `.pcd` points. `X_calib = T_calib_from_os_lidar @ X_os_lidar`, where

```
T_calib_from_os_lidar =
  [-1.000000,  0.000000,  0.000000,  0.000000]
  [ 0.000000, -1.000000,  0.000000,  0.000000]
  [ 0.000000,  0.000000,  1.000000,  0.038195]
  [ 0.000000,  0.000000,  0.000000,  1.000000]
```

(a 180° turn about z plus 0.038 m in z). It is also stored in `hdmap3d.json`.

## Formats

### `hdmap3d.json`

```
{ "version", "frame", "lidar_frames", "T_calib_from_os_lidar", "counts",
  "layers": {
     "lane_line":       [{id, kind, mark_type, color, points:[[x,y,z],...]}],
     "curb":            [{id, mark_type: CURB | VIRTUAL_EDGE, color, points}],
     "parking_edge":    [...],
     "lane_centerline": [{id, lane_type, direction, is_intersection, intersection_id, successors, predecessors,
                          left_neighbor_id, right_neighbor_id, width_m, color, points}],
     "lane_boundary":   [{id (= lane id), side: left|right, mark_type, is_intersection, color, points}],
     "crosswalk":       [{id, closed: true, points (4 corners), edge1, edge2}],
     "stop_line":       [{id, points}],
     "intersection":    [{id, closed: true, points (outline), lane_ids, crosswalk_ids, stop_line_ids}] } }
```

`mark_type` uses the Argoverse 2 names: SOLID_WHITE, DASHED_WHITE, DOUBLE_SOLID_YELLOW, … and NONE for an unpainted
edge. Lane topology (successors, predecessors, neighbours) uses the lane ids. Turn lanes inside an intersection have
`is_intersection: true` and the intersection's id. `color` is RGB from 0 to 255:

* white and yellow paint
* curb: red
* lane centre line: green with the drive direction, orange against it
* turn lane: magenta
* crosswalk: magenta
* stop line: red
* intersection outline: cyan

### `poses.csv`

`scan_index, ros_stamp_ns, wall_time_ns, T00 … T33`, where T is `T_map_from_calib` (4×4, row-major).
`ros_stamp_ns` is the LiDAR message stamp, and `wall_time_ns` is the logger's clock (the same clock as `cameras.csv`).

### Argoverse 2 (`av2/`)

Follows the standard AV2 `log_map_archive_*.json` layout (`lane_segments`, `pedestrian_crossings`, `drivable_areas`)
that `av2.map.map_api.ArgoverseStaticMap.from_json(Path("av2/log_map_archive_20261125_125612.json"))` reads. (Not tested with the
`av2` package itself, which is not installed on the labelling machine; the structure and links were checked.) Crossing ids are
offset by 100000 and drivable-area ids by 200000, so they can't collide with lane ids.

## Quick start

```python
from hdmap_overlay import HDMapOverlay
m = HDMapOverlay("path/to/unzipped/folder")

# map in the LiDAR frame of scan 1000 (raw .pcd frame), only elements within 80 m
for pl in m.polylines(frame="os_lidar", scan=1000, max_range=80):
    print(pl["layer"], pl["id"], pl["color"], pl["points"].shape)

# or by timestamp (pose interpolated between scans)
pls = m.polylines(frame="os_lidar", ros_ns=1795632972214716611)

# Open3D
import open3d as o3d
o3d.visualization.draw_geometries([m.line_set(frame="os_lidar", scan=1000),
                                   o3d.io.read_point_cloud("<recording>/lidar/001000.pcd")])
```

Command-line check: `python3 hdmap_overlay.py --scan 1000 --pcd <recording>/lidar/001000.pcd --show`

### RViz 2

Publish each polyline as a `visualization_msgs/Marker` (type `LINE_STRIP`, one namespace per layer) in a fixed frame
such as `hdmap`. For every scan you display, also publish the TF `os_lidar → hdmap`, which is
`inv(T_map_from_calib[k] @ T_calib_from_os_lidar)`, i.e. `m.T_from_map("os_lidar", scan=k)`. The map then follows
the point cloud. Alternatively, publish `m.polylines(frame="os_lidar", ...)` directly with `frame_id: os_lidar`.

## Limitations

* **Replay only.** The poses exist only for this drive. On a new drive the car first has to be localised in this map
  frame, e.g. by registering live LiDAR scans against this drive's point clouds.
* **Side-street lanes at I2 and I3** were inferred from crosswalk widths, because the car never drove those streets.
  They are short stubs about 8 m past the crosswalk, and their lane counts are estimates.
* The **parking-lot access road at I0** (where the drive starts) is mapped as **one-way, outbound**, based on a
  ONE WAY sign and on the car driving down the middle of it.
* No connector exists for the straight-across move at I0 from the east street onto the access road, which is
  consistent with that road being one-way.
* The **hand-drawn double yellow lines** on the I0 east and south streets have little paint evidence in the LiDAR.

## Provenance

Built with `hdmap_labeling/` in the recording folder:

1. LiDAR odometry and loop closure
2. ground and paint maps from LiDAR reflectivity, plus camera colour and YOLOPv2 lane detection
3. line, curb, crosswalk and stop-line extraction
4. lane and intersection assembly
5. manual review in the editor
6. `s9_refine.py`, which rebuilds the dependent lanes, turn lanes and intersection outlines
7. `s6_export.py` (AV2), `s10_export_3d.py` (3D) and `s11_package.py` (this zip)
