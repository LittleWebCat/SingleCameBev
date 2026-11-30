# CenterPoint-PointPillars, fine-tuned for the Ouster OS1-128 rig — Thor test package

A LiDAR 3D object detector exported for the NVIDIA Jetson AGX Thor (TensorRT) and any other CUDA GPU (PyTorch).
The package is self-contained: model code, weights, ONNX files, a 1-second sample clip from the recording,
reference boxes and a script that runs everything, checks the boxes and times every stage.

**Model.** CenterPoint with a PointPillars backbone (0.2 m pillars), nuScenes classes, BEV range widened to
±76.8 m. It was fine-tuned on drive `20261125_125612` with LION pseudo-labels, then its weights were averaged 50/50
with the original nuScenes weights (WiSE-FT), which keeps rare large vehicles the short drive does not cover.
**Use a score threshold of 0.5.**

**Held-out accuracy** (5 intersections, each scored by a model that never trained there; camera reference):

| | stock nuScenes model, range/ground fixes @0.4 | this model @0.5 |
|---|---|---|
| boxes confirmed by the camera (precision) | 89.3% | 89.0% |
| recall, all travel lanes + inside | 84.4% | 85.7% |
| recall, vehicles 50 m+ | 50.7% | **73.9%** |
| recall, 4-way oncoming far leg | 62.6% | **76.8%** |
| recall, T-junction lanes | 91.1% | **99.1%** |

## Contents

| file | what |
|---|---|
| `centerpoint_pillar.py` | the model in plain PyTorch (no mmcv / mmdet3d): input building, voxelisation, network, decoding, circle NMS, box conversion |
| `run.py` | runs the clip with PyTorch or TensorRT, checks against the reference, times each stage |
| `export_onnx.py` | re-creates `onnx/` from the weights and checks it with onnxruntime |
| `weights/centerpoint_pillar_ft_wise05.pth` | weights (plain state_dict, mmdet3d key names); `model_info.json` = training facts |
| `onnx/pfn.onnx` | pillar encoder: voxels → pillar features (dynamic number of pillars) |
| `onnx/rpn.onnx` | 2D network: BEV image → head maps (static 768 × 768 input) |
| `samples/clip.npz` | 29 raw scans (20 target scans + 9 earlier sweeps) at intersection 3, with poses and stamps |
| `samples/reference_mmdet3d.jsonl` | boxes from the original mmdet3d model on exactly these 20 inputs |
| `samples/dev_rtx4080/` | `run.py` summaries from the development PC (RTX 4080 SUPER), for comparison |

## Quick start on the Jetson AGX Thor

Needs JetPack 7 (CUDA 13, TensorRT 10.13 or newer). pip has no reliable PyTorch for Thor yet. NVIDIA's JetPack 7
notes recommend the NGC PyTorch container, which also includes TensorRT. Copy this folder to the Thor, then:

```bash
sudo nvpmodel -q              # optional, for stable timing: check the power mode,
sudo jetson_clocks            # pick MAXN with `sudo nvpmodel -m <id>`, then lock the clocks
docker run --rm -it --runtime nvidia --ipc host -v "$PWD":/work -w /work nvcr.io/nvidia/pytorch:25.08-py3
```

Inside the container:

```bash
python3 run.py --backend torch                       # 1. PyTorch FP32: proves the port and the GPU
python3 run.py --backend trt                         # 2. TensorRT: pillar encoder FP32, 2D network FP16
python3 run.py --backend trt --rpn-precision fp32    # 3. optional: TensorRT all FP32
python3 run.py --backend torch --rpn-precision fp16  #    optional: PyTorch FP16 (fallback if TensorRT fails)
```

The first TensorRT run builds `engines/pfn_fp32.engine` and `engines/rpn_fp16.engine`, which takes a few minutes.
Later runs load them. Engines only work with the TensorRT version and GPU that built them, so use `--rebuild`
after a JetPack update. Each run prints a table like this (from the RTX 4080 SUPER, PyTorch, FP16 2D network):

```
stage       median ms   p90 ms
input             1.0      1.1     10 sweeps moved into the current scan's frame (GPU)
voxelize          0.8      0.8     points -> pillars (GPU)
pfn               4.1      5.8     pillar encoder
scatter           0.5      0.5     pillars -> BEV image
rpn               7.3      7.3     2D network
decode            2.7      2.8     top-k, circle NMS (CPU), box assembly
total            16.4     18.1

reference check over 20 scans:
  all boxes (score >= 0.1): 1186/1194 found (same class, centre within 10 cm)
  confident boxes (score >= 0.5): 184/184 found, 0 not in the reference
  score difference: median 0.0004, max 0.0036; centre difference max 0.5 cm
```

**What counts as a pass:** all or nearly all **confident boxes** found, with score differences around 0.01 or
less. A few low-score boxes (near 0.1) can come and go with GPU rounding. FP16 shifts scores by a few thousandths.
Results are written to `out/dets_<backend>.jsonl` and `out/summary_<backend>.json`. Please send back the summary
files.

### Network-only benchmark with trtexec (no Python needed)

```bash
TRTEXEC=/usr/src/tensorrt/bin/trtexec
$TRTEXEC --onnx=onnx/rpn.onnx --fp16 --saveEngine=engines/rpn_fp16.engine
$TRTEXEC --onnx=onnx/pfn.onnx --saveEngine=engines/pfn_fp32.engine \
  --minShapes=voxels:1x20x5,num_points:1,coors:1x4 \
  --optShapes=voxels:70000x20x5,num_points:70000,coors:70000x4 \
  --maxShapes=voxels:200000x20x5,num_points:200000,coors:200000x4
```

`run.py` loads engines with these names, so engines built here are used as they are. The sample scans have
60–72 k pillars.

## How the model is fed and what it returns

```
raw scans + poses ─ build_input ─> points [N, 5] ─ Voxelizer ─> voxels [P,20,5], num_points [P], coors [P,4]
   ─ pfn.onnx ─> features [P,64] ─ scatter ─> BEV [1,64,768,768] ─ rpn.onnx ─> 6 head maps [1,C,192,192]
   ─ decode + circle NMS ─> boxes ─ to_sensor_frame ─> list of dicts (sensor frame)
```

**1. Input points** (`build_input` / `build_input_torch`). For scan *k*, take scans *k … k−9* (10 sweeps, 0.5 s
at 20 Hz). Each raw scan is in the sensor frame used everywhere in this project: x forward, y left, z up, in metres.
That is the Ouster `os_lidar` frame turned 180° about z. Returns from the ego car are removed (the box x −1.8…0.7,
|y| < 0.9, z −0.7…0.2). Each older sweep is moved into scan *k*'s frame with the poses
(`inv(pose_k) @ pose_j`). Each point becomes `[−y, x, z' + z_shift, intensity, lag]`, which is nuScenes axes
(x right, y forward):

- `intensity` is the Ouster reflectivity channel, 0–255, as recorded.
- `lag` is the sweep's age in seconds (0 for scan *k*).
- `z_shift = −1.84 − road_z`. The value is −0.09 m for this rig, where the road is about 1.75 m below the sensor.
  It puts the road where the nuScenes sensor saw it (1.84 m below).
- Points are kept for |x|, |y| < 76.8 m and −5 < z < 3 m.

**2. Ground normalisation — read this before integrating.** The model was fine-tuned with `z'` = height of the
point above the *local* road plus the ego road height (the clip's `z_norm`). That value comes from the drive's
road-height map (`hdmap_labeling/output/bev/ground_z.npy`), so far roads that sit 1 m above or below the ego road
look flat to the model. The sample clip carries `z_norm`, so the test is exact. A car with no such map has two
options:

- Use `--no-ground-normalize` (raw z). This works, but it is **not evaluated**, and far-range recall is likely
  lower on sloped roads.
- Estimate the road height online, for example from a coarse grid of the lowest LiDAR returns. This is a planned
  next step.

**3. Pillars** (`Voxelizer`). The grid is 0.2 × 0.2 m, 768 × 768 cells. Pillars are numbered in order of their
first point. At most 20 points are kept per pillar (the first 20 in input order) and at most 200 000 pillars. This
matches mmcv's hard voxelisation, so point order matters: current scan first, then older sweeps.

**4. Tensors.**

| tensor | shape / type | notes |
|---|---|---|
| `voxels` | [P, 20, 5] float32 | zero-padded |
| `num_points` | [P] int32 | 1–20 |
| `coors` | [P, 4] int32 | (batch=0, z=0, y index, x index) |
| `pillar_features` | [P, 64] float32 | pfn.onnx output |
| `bev` | [1, 64, 768, 768] float32 | row = y index, column = x index |
| `heatmap` | [1, 10, 192, 192] | sigmoid scores, classes in the order below |
| `reg` / `height` / `dim` / `rot` / `vel` | [1, 12/6/18/12/12, 192, 192] | per task: sub-cell offset (2), centre z (1), **log** size (3), sin/cos of yaw (2), velocity (2) |

Tasks (channel blocks, in order): `car` | `truck, construction_vehicle` | `bus, trailer` | `barrier` |
`motorcycle, bicycle` | `pedestrian, traffic_cone`.

**5. Decoding** (`decode`). This follows mmdet3d's CenterPointBBoxCoder:

1. Take the top 500 cells per task, then keep scores > 0.1 with centres within ±86.8 m.
2. Run circle NMS per task. The thresholds are squared centre distances: 4, 12, 10, 1, 0.85, 0.175 m². At most 83
   boxes are kept per task.

**6. Output** (`to_sensor_frame`). Boxes are in the sensor frame (x forward, y left, z up), sorted by score:

```json
{"label": "car", "score": 0.83, "center": [31.2, -4.1, -0.95], "size": [4.6, 1.9, 1.6],
 "yaw": 1.57, "vel": [0.1, 8.3]}
```

- `center` is the box centre.
- `size` is [length, width, height] in metres.
- `yaw` is the heading in radians, 0 = +x, counter-clockwise.
- `vel` is [vx, vy] in m/s. It is absolute, from the sweeps' motion.

With ground normalisation, `center[2]` is in the normalised frame: the box centre's height above the *local*
road, minus 1.75 m (the ego road height). To get the sensor-frame z, add (local road z in the sensor frame + 1.75).

Classes: `car, truck, construction_vehicle, bus, trailer, barrier, motorcycle, bicycle, pedestrian, traffic_cone`.

## Using it from your own code

```python
import torch, centerpoint_pillar as CP
net = CP.CenterPointPillar().load("weights/centerpoint_pillar_ft_wise05.pth").cuda()
vox = CP.Voxelizer()
pts = torch.from_numpy(points_n5).cuda()            # [N, 5] built as in section 1
with torch.no_grad():
    v, n, c = vox(pts)
    outs = net(v, n, c)                             # or: pfn engine -> CP.scatter -> rpn engine (see run.py)
    dets = CP.to_sensor_frame(*CP.decode(outs), z_shift=-0.09)
dets = [d for d in dets if d["score"] >= 0.5]
```

## How it was checked (development PC, RTX 4080 SUPER)

- **Plain PyTorch vs the original mmdet3d 0.17 model** on the 20 clip scans: 1194/1194 boxes match, with identical
  scores, centres and sizes within 1 mm and head maps within 2e-6 (relative). The only difference is one perfectly
  square pedestrian box, whose length axis is arbitrary.
- **ONNX (onnxruntime, CPU) vs PyTorch:** 1194/1194 boxes identical, largest score difference 2e-5.
- **PyTorch on the GPU:** the FP32 and FP16 results are in the table above and in `samples/dev_rtx4080/`.
- **TensorRT has not been run.** There is no TensorRT on the development PC. The ONNX files use only standard ops
  (Conv, ConvTranspose, BatchNormalization, MatMul, ReduceMax, Range, …; opset 17, IR 8, no ScatterND), and the
  scatter runs in PyTorch between the two engines. Thor is the first TensorRT test.

## Known limitations

- **One drive:** trained and evaluated on a single 3.6-minute drive. A new recording is the real test.
- **Ground normalisation:** needs a road-height source; see section 2.
- **Weak spots on held-out intersections:**
  - Cyclists score lower, so near 0.5 they flicker.
  - Objects 0–20 m away inside an intersection: about 95% vs 100% for the stock model.
  - A long crossing flatbed truck scored 0.14–0.64.
- **Poses:** the 10-sweep input needs ego poses at scan rate. Here they come from the offline loop-closed
  trajectory; a car would use its odometry.

## Rebuilding

- `python3 export_onnx.py` re-exports `onnx/` and checks it. It needs torch ≥ 1.9 and onnx, plus onnxruntime for
  the check.
- Weights, clip and reference come from `lidar_det_test/make_thor_package.py` in the project. That script needs
  the `open-mmlab` env and the recording, and it also re-runs the PyTorch-vs-mmdet3d check.

## Troubleshooting

- **`import tensorrt` fails:** use a newer NGC PyTorch tag, or check engine building and speed with trtexec (above)
  on the host.
- **`no kernel image is available` (PyTorch):** that PyTorch build lacks Thor's GPU (sm_110). Use the NGC
  container instead of a pip wheel.
- **Deprecation warnings for the FP16 flag** on new TensorRT versions are harmless.
- **The engine will not load** after a JetPack or TensorRT update: run with `--rebuild`.
