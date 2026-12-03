#!/usr/bin/env python3
"""Live 3D objects with the fine-tuned CenterPoint-PointPillars (models/centerpoint_pillar_ft, TensorRT).

A drop-in alternative to the C++ CenterPoint (bev_lidar_detection): same input (/points), same output
(/camera_lidar_bev/lidar_detections_3d, vision_msgs/Detection3DArray in os_sensor, the scan's header stamp, the
project's class names), so tracking, prediction, the planner and the 3D view work with either. The model (README in
the package): CenterPoint with 0.2 m pillars, nuScenes classes, +-76.8 m, fine-tuned on this rig (drive 20261125_125612)
and averaged 50/50 with the nuScenes weights; score threshold 0.5.

Per scan, as the package's run.py: the cloud is put in os_sensor (from os_lidar: x, y negated, z + 0.038 m), the
car's own returns removed, and up to --sweeps scans (0.5 s at 20 Hz) are moved into the newest scan's frame with
the localization poses at each scan's end (/camera_lidar_bev/localization/odometry; predicted at constant velocity
for at most 0.3 s while the pose is late; one sweep without poses). Heights are ground-normalised as in training:
the point's height above the road under it, from the saved map's road-height grid (MAP/ground_z_enu.npz,
tools/build_ground_grid.py) and the localization pose, minus 1.75 m; without a pose or grid the raw z is used (the
README's untested fallback). The cloud is parsed on the GPU: its bytes are copied once (CPU and GPU share the Thor's
memory) and a Triton kernel unpacks the fields and drops invalid and own-car points (the same points as parse_cpu, which
remains for other layouts; 0.6 instead of 5.5 ms for a 131k-point cloud). Triton kernels also make the input points and pillars
(bit-identical to the package's build_input_torch + Voxelizer, 2.7 instead of 9 ms) and run the pillar encoder with the
BEV scatter in one pass in registers (FP32 math, 1.5 instead of 14 ms: the TensorRT encoder wrote a ~370 MB intermediate
through the Thor's shared memory). The canvas is FP16 channel-last, the 2D network's own input layout (its engine
rpn_fp16_hwc8.engine is built once, ~5 min): 128-byte writes per pillar, no reformat in the engine (6.2 instead of
7.5 ms). --no-triton: PyTorch, the TensorRT encoder and the FP32 canvas. The detector runs on the GPU's highest-priority
stream. Boxes are decoded all at once: heatmap cells above the score threshold are gathered on the GPU in one
pass, then circle NMS and the conversion to the sensor frame are vectorised (decode_boxes: the same boxes as the
package's decode + to_sensor_frame, 1 instead of 6.6 ms with ~20 boxes). Box heights are
returned to the sensor frame. Every received scan enters the sweep buffer; the network runs on the newest one (at most
--max-rate per second), so a slow scan does not leave a gap in the sweeps.

On the sample clip (models/centerpoint_pillar_ft/samples), confident reference boxes: with the clip's own road heights
183 / 184, with this map's grid 162 / 184 (8 extra; 155 / 184, 14 extra, with the pose one scan late as in the car:
the newest sweep is then placed with a predicted pose), with raw z 139 / 184 (14 extra; with the fused encoder 7 instead
of 8 extra with the map grid). On the Thor, offline 16 ms per scan (input 1, pillars 2, pillar encoder + scatter 1.5,
2D network 6, decode 2.5 ms; 18 ms on the 2026-10-10 drive, where 99.9 % of the boxes are within 1 cm of the TensorRT
encoder's); played over ROS at 20 Hz with the clocks locked (sudo jetson_clocks), 15 ms from receiving a scan to its
boxes (p95 17; 41-43 ms before the GPU kernels and GPU parsing); --max-rate 10 halves the GPU use.

  source /opt/ros/jazzy/setup.bash && source install/setup.bash
  ../.venv/bin/python tools/centerpoint_ft_detector.py [--score 0.5] [--sweeps 10] [--no-ground] [--max-rate 20]
  (or: bash tools/run_bev_3d.sh --detector centerpoint_ft)
"""
import argparse
from collections import deque
import math
import os
from pathlib import Path
import sys
import threading
import time

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2
import torch
from vision_msgs.msg import Detection3D, Detection3DArray, ObjectHypothesisWithPose
try:
    import centerpoint_ft_kernels as kernels  # Triton: input points and pillars in two fused passes
except Exception as e:  # noqa: BLE001 (any import problem: the PyTorch path below)
    kernels, KERNELS_ERROR = None, f'{type(e).__name__}: {e}'

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT.parent / 'models/centerpoint_pillar_ft'
OUT_NAMES = ('heatmap', 'reg', 'height', 'dim', 'rot', 'vel')
WEIGHTS = 'weights/centerpoint_pillar_ft_wise05.pth'  # in the model package (the fused pillar encoder's weights)
NAMES = {'pedestrian': 'person'}  # nuScenes name -> the project's (others are the same)
EGO_BOX = ((-1.8, 0.7), (-0.9, 0.9), (-0.7, 0.2))  # the car's own returns (sensor frame), as in the package
LIDAR_TO_SENSOR_Z = 0.038195
ROAD_BELOW = 1.75  # the normalised road height below the sensor used in training (clip ground_z)
NP_TYPES = {1: np.int8, 2: np.uint8, 3: np.int16, 4: np.uint16, 5: np.int32, 6: np.uint32, 7: np.float32, 8: np.float64}


def cloud_arrays(msg, intensity_field):
    """xyz [n, 3] float32, intensity [n] float32 (0-255), per-point time offset [n] ns (or None) from a PointCloud2,
    read through one structured view of the buffer (per-field copies of the byte matrix take ~4x longer)."""
    fields = {f.name: f for f in msg.fields}
    end = '>' if msg.is_bigendian else '<'
    names = [n for n in ('x', 'y', 'z', intensity_field, 't') if n in fields]
    dt = np.dtype({'names': names, 'offsets': [fields[n].offset for n in names], 'itemsize': msg.point_step,
                   'formats': [np.dtype(NP_TYPES[fields[n].datatype]).newbyteorder(end) for n in names]})
    a = np.frombuffer(msg.data, dt, count=msg.width * msg.height)
    xyz = np.empty((len(a), 3), np.float32)
    xyz[:, 0], xyz[:, 1], xyz[:, 2] = a['x'], a['y'], a['z']
    inten = (np.minimum(a[intensity_field], 255).astype(np.float32) if intensity_field in fields  # 0-255 as trained
             else np.zeros(len(a), np.float32))
    t = a['t'].astype(np.int64) if 't' in fields else None
    return xyz, inten, t


def quat_matrix(q):
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class Poses:
    """Localization poses (os_sensor in enu) by time: measured, or extrapolated a little ahead."""

    def __init__(self):
        self.items = deque(maxlen=400)

    def add(self, t, T):
        self.items.append((t, T))

    def at(self, t, tol=0.03):
        best = min(self.items, key=lambda p: abs(p[0] - t), default=None)
        return (best[1], True) if best is not None and abs(best[0] - t) <= tol else (None, False)

    def predict(self, t, horizon=0.3):
        if len(self.items) < 2:
            return None
        (t0, A), (t1, B) = self.items[-2], self.items[-1]
        if not 0 < t - t1 <= horizon or t1 - t0 <= 0:
            return None
        k = (t - t1) / (t1 - t0)
        dyaw = math.atan2(B[1, 0], B[0, 0]) - math.atan2(A[1, 0], A[0, 0])
        dyaw = (dyaw + math.pi) % (2 * math.pi) - math.pi
        c, s = math.cos(dyaw * k), math.sin(dyaw * k)
        T = B.copy()
        T[:3, :3] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ B[:3, :3]
        T[:3, 3] = B[:3, 3] + (B[:3, 3] - A[:3, 3]) * k
        return T


class Ground:
    """Road height (enu) on the GPU from MAP/ground_z_enu.npz."""

    def __init__(self, path, device):
        g = np.load(path)
        self.origin, self.cell = [float(v) for v in g['origin']], float(g['cell'])
        self.z_np = g['z'].astype(np.float32)  # (a CPU copy for the few box centres)
        self.z = torch.from_numpy(self.z_np).to(device)

    def __call__(self, x, y):
        i = ((y - self.origin[1]) / self.cell).long().clamp(0, self.z.shape[0] - 1)
        j = ((x - self.origin[0]) / self.cell).long().clamp(0, self.z.shape[1] - 1)
        return self.z[i, j]

    def at(self, x, y):
        """The same lookup on the CPU (numpy)."""
        i = np.clip(((y - self.origin[1]) / self.cell).astype(np.int64), 0, self.z_np.shape[0] - 1)
        j = np.clip(((x - self.origin[0]) / self.cell).astype(np.int64), 0, self.z_np.shape[1] - 1)
        return self.z_np[i, j]


def decode_boxes(CP, outs, thr, z_shift):
    """CP.decode + CP.to_sensor_frame for the boxes scoring above thr, all at once (the same dicts, in the same
    order): heatmap cells above thr and their regression values are gathered on the GPU into one [M, 12] array and
    copied once; circle NMS per task uses a distance matrix (the same greedy result as CP.circle_nms), and the boxes go
    to the sensor frame together (CP.to_sensor_frame's corner arithmetic, vectorised). The same boxes as CP.decode when
    fewer than CP.MAX_NUM per task pass thr, which at 0.5 (and 0.3) is always."""
    hm, reg, hei, dim, rot, vel = [o.float()[0] for o in outs]
    cls, ys, xs = torch.nonzero(hm > thr, as_tuple=True)
    if len(cls) == 0:
        return []
    task_of = torch.tensor([t for t, names in enumerate(CP.TASKS) for _ in names], device=hm.device)
    t = task_of[cls]
    g = lambda m, ch: m[ch, ys, xs]  # noqa: E731
    bx = (xs.float() + g(reg, 2 * t)) * CP.OUT_STRIDE * CP.VOXEL[0] - CP.HALF_RANGE
    by = (ys.float() + g(reg, 2 * t + 1)) * CP.OUT_STRIDE * CP.VOXEL[1] - CP.HALF_RANGE
    rows = torch.stack([bx, by, g(hei, t), torch.exp(g(dim, 3 * t)), torch.exp(g(dim, 3 * t + 1)),
                        torch.exp(g(dim, 3 * t + 2)), torch.atan2(g(rot, 2 * t), g(rot, 2 * t + 1)), g(vel, 2 * t),
                        g(vel, 2 * t + 1), hm[cls, ys, xs], cls.float(), t.float()], 1).cpu().numpy()
    box, score, cls, t = rows[:, :9], rows[:, 9], rows[:, 10].astype(np.int64), rows[:, 11].astype(np.int64)
    lim = np.array(CP.POST_CENTER_RANGE, np.float32)
    m = (box[:, :3] >= lim[:3]).all(1) & (box[:, :3] <= lim[3:]).all(1)
    box, score, cls, t = box[m], score[m], cls[m], t[m]
    keep = []
    for k in range(len(CP.TASKS)):  # circle NMS per task: greedy by score, a kept box removes later ones within thresh
        idx = np.nonzero(t == k)[0]
        if not len(idx):
            continue
        order = score[idx].argsort()[::-1]
        xy = box[idx[order], :2]
        near = (xy[:, None, 0] - xy[None, :, 0]) ** 2 + (xy[:, None, 1] - xy[None, :, 1]) ** 2 <= CP.CIRCLE_NMS[k]
        sup = np.zeros(len(order), bool)
        kept = 0
        for i in range(len(order)):
            if sup[i]:
                continue
            keep.append(idx[order[i]])
            kept += 1
            if kept >= CP.POST_MAX:
                break
            sup[i + 1:] |= near[i, i + 1:]
    keep = np.array(keep, np.int64)
    box, score, cls = box[keep], score[keep], cls[keep]
    box[:, 2] -= box[:, 5] * 0.5
    # to the sensor frame (x forward, y left): CP.to_sensor_frame for all boxes at once
    b = box.astype(np.float64)
    cn = CP._corners(b)
    cc = np.stack([cn[..., 1], -cn[..., 0], cn[..., 2] - z_shift], -1)
    ex, ey = cc[:, 4] - cc[:, 0], cc[:, 3] - cc[:, 0]
    lx, ly, h = np.linalg.norm(ex, axis=1), np.linalg.norm(ey, axis=1), np.linalg.norm(cc[:, 1] - cc[:, 0], axis=1)
    longer = lx >= ly
    ax = np.where(longer[:, None], ex, ey)
    L, W = np.where(longer, lx, ly), np.where(longer, ly, lx)
    v = np.stack([b[:, 8], -b[:, 7]], 1)
    flip = (np.linalg.norm(v, axis=1) > 1.0) & ((v * ax[:, :2]).sum(1) < 0)  # point the heading along the motion
    yaw = np.where(flip, np.arctan2(-ax[:, 1], -ax[:, 0]), np.arctan2(ax[:, 1], ax[:, 0]))
    centre, vel = np.round(cc.mean(1), 3), np.round(v, 3)
    return [dict(label=CP.CLASSES[cls[i]], score=round(float(score[i]), 4), center=centre[i].tolist(),
                 size=[round(float(L[i]), 3), round(float(W[i]), 3), round(float(h[i]), 3)], yaw=round(float(yaw[i]), 4),
                 vel=vel[i].tolist())
            for i in np.argsort(-score, kind='stable') if score[i] >= thr]


def voxelize_fast(CP, pts, mask):
    """CP.Voxelizer()(pts[mask]) with the same result (checked bit for bit): pillars numbered by their first point,
    the first CP.MAX_POINTS points of each in input order, at most CP.MAX_PILLARS. Faster: the input range mask and
    the grid check in one pass, a stable 32-bit sort instead of a 64-bit composite-key argsort, the voxels filled
    through one flat index (dropped points go to a spare row) and the counts from the group starts.
    Returns voxels [P, MAX_POINTS, 5], num_points [P], coors [P, 4] (0, z, y, x) and the number of points used."""
    dev, M = pts.device, CP.MAX_POINTS
    vmin = torch.tensor([-CP.HALF_RANGE, -CP.HALF_RANGE, CP.Z_RANGE[0]], dtype=torch.float32, device=dev)
    c = torch.floor((pts[:, :3] - vmin) / torch.tensor(CP.VOXEL, dtype=torch.float32, device=dev)).long()
    ok = mask & (c[:, 0] >= 0) & (c[:, 0] < CP.GRID) & (c[:, 1] >= 0) & (c[:, 1] < CP.GRID) & (c[:, 2] == 0)
    idx = torch.nonzero(ok).squeeze(1)
    pts, c = pts[idx], c[idx]
    n = len(idx)
    sk, perm = torch.sort((c[:, 1] * CP.GRID + c[:, 0]).int(), stable=True)  # by pillar, then input order
    new = torch.ones(n, dtype=torch.bool, device=dev)
    new[1:] = sk[1:] != sk[:-1]
    starts = torch.nonzero(new).squeeze(1)
    P = len(starts)
    grp = torch.cumsum(new, 0) - 1
    first = perm[starts]                                   # first point of each pillar
    order = torch.argsort(first)                           # pillars by first appearance
    rank = torch.empty_like(order)
    rank[order] = torch.arange(P, device=dev)
    vid = rank[grp]
    pos = torch.arange(n, device=dev) - starts[grp]
    nv = min(P, CP.MAX_PILLARS)
    slot = torch.where((pos < M) & (vid < CP.MAX_PILLARS), vid * M + pos, nv * M)
    vox = pts.new_zeros((nv * M + 1, pts.shape[1]))
    vox.index_copy_(0, slot, pts[perm])
    cnt = torch.diff(starts, append=starts.new_tensor([n]))[order[:nv]].clamp(max=M).int()
    vc = c[first[order[:nv]]]
    coors = torch.stack([torch.zeros_like(vc[:, 0]), vc[:, 2], vc[:, 1], vc[:, 0]], 1).int()
    return vox[:-1].view(nv, M, -1), cnt, coors, n


def build_rpn_hwc8(onnx_path, engine_path):
    """The 2D network as an FP16 engine whose input is FP16 channel-last (HWC8), the layout its first convolution uses
    anyway: no input reformat inside the engine, and the fused pillar kernel writes each pillar's 64 features as one
    128-byte row (as trtexec --fp16 --inputIOFormats=fp16:hwc8)."""
    import tensorrt as trt
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(Path(onnx_path).read_bytes()):
        raise RuntimeError('ONNX parse failed: ' + '; '.join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    inp = network.get_input(0)
    inp.dtype = trt.float16
    inp.allowed_formats = 1 << int(trt.TensorFormat.HWC8)
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    config.set_flag(trt.BuilderFlag.FP16)
    ser = builder.build_serialized_network(network, config)
    if ser is None:
        raise RuntimeError(f'TensorRT could not build {engine_path}')
    engine_path = Path(engine_path)
    engine_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = engine_path.with_suffix('.partial')
    tmp.write_bytes(bytes(ser))
    tmp.replace(engine_path)  # complete or absent, never half-written


class CenterPointFT:
    """The network side, ROS-free: engines, road heights, the sweep buffer. detect() takes one scan (os_sensor,
    ego returns removed), its scan-end time and pose (or None) and returns sensor-frame boxes plus stage times."""
    STAGES = ('input', 'voxelize', 'pfn', 'scatter', 'rpn', 'decode')

    def __init__(self, model_dir=MODEL_DIR, ground_file=None, score=0.5, sweeps=10, z_shift=-0.09, rpn_precision='fp16',
                 log=print, triton=True):
        sys.path.insert(0, str(model_dir))
        import centerpoint_pillar as CP
        from run import TRTModule, build_engine
        self.CP = CP
        CP.SCORE_THR = score  # NMS over the kept boxes only: lower boxes never remove higher ones, so the same result
        self.score, self.z_shift, self.dev = score, z_shift, torch.device('cuda')
        self.kernels = kernels if triton else None
        if triton and kernels is None:
            log(f'Triton kernels unavailable ({KERNELS_ERROR}): PyTorch input and pillars, TensorRT pillar encoder '
                '(~17 ms slower)')
        weights = Path(model_dir) / WEIGHTS
        fused = self.kernels is not None and weights.exists()  # pillar encoder + scatter in one Triton kernel
        nhwc = fused and rpn_precision == 'fp16'  # its output in the 2D network's own FP16 channel-last layout
        eng = Path(model_dir) / 'engines'
        rpn_e = eng / ('rpn_fp16_hwc8.engine' if nhwc else f'rpn_{rpn_precision}.engine')
        if not rpn_e.exists() or rpn_e.stat().st_size == 0:
            log(f'building {rpn_e} (once, a few minutes)')
            if nhwc:
                build_rpn_hwc8(Path(model_dir) / 'onnx/rpn.onnx', rpn_e)
            else:
                build_engine(str(Path(model_dir) / 'onnx/rpn.onnx'), str(rpn_e), rpn_precision == 'fp16')
        self.rpn = TRTModule(str(rpn_e))
        self.pfn = None
        if fused:
            self.pfn_w, self.pfn_b = self.kernels.fold_pfn(CP, weights, self.dev)
        else:
            pfn_e = eng / 'pfn_fp32.engine'
            if not pfn_e.exists():
                log(f'building {pfn_e} (once)')
                P = CP.MAX_PILLARS
                build_engine(str(Path(model_dir) / 'onnx/pfn.onnx'), str(pfn_e), False, profile={
                    'voxels': ((1, 20, 5), (70000, 20, 5), (P, 20, 5)), 'num_points': ((1,), (70000,), (P,)),
                    'coors': ((1, 4), (70000, 4), (P, 4))})
            self.pfn = TRTModule(str(pfn_e))
        self.ground = Ground(ground_file, self.dev) if ground_file is not None else None
        # Its own stream at the GPU's highest priority: the scheduler serves this detector's kernels before other
        # processes' (the traffic-light network runs at the lowest), and nothing waits on the default stream.
        self.stream = torch.cuda.Stream(priority=torch.cuda.Stream.priority_range()[1])
        # BEV canvas: FP16 channel-last [GRID * GRID, 64] (HWC8 engine) or FP32 channel-first [64, GRID * GRID]
        self.canvas = (torch.zeros(CP.GRID * CP.GRID * 64, dtype=torch.float16, device=self.dev) if nhwc
                       else torch.zeros(64, CP.GRID * CP.GRID, device=self.dev))
        self.sweeps = deque(maxlen=sweeps)
        self.staging = None  # pinned host buffer for the raw clouds (parse)
        self.mode = ('Triton input / pillars / encoder, FP16 channel-last BEV' if nhwc else
                     'Triton input / pillars / encoder' if fused else
                     'Triton input / pillars, TensorRT encoder' if self.kernels is not None else 'PyTorch + TensorRT')
        if self.kernels is not None:
            with torch.cuda.stream(self.stream):
                self.kernels.warmup(CP, self.dev, (self.canvas, self.pfn_w, self.pfn_b) if fused else None)

    def close(self):
        """Free the TensorRT engines before the interpreter exits (CUDA may be gone by then)."""
        torch.cuda.synchronize()
        self.sweeps.clear()
        self.pfn = self.rpn = self.canvas = None

    def z_norm(self, xyz, T):
        """Height above the road under each point minus ROAD_BELOW (the training input), or the raw z."""
        if self.ground is None or T is None:
            return xyz[:, 2].clone()
        R = torch.as_tensor(T[:3, :3], dtype=torch.float32, device=self.dev)
        w = xyz @ R.t() + torch.as_tensor(T[:3, 3], dtype=torch.float32, device=self.dev)
        return w[:, 2] - self.ground(w[:, 0], w[:, 1]) - ROAD_BELOW

    def detect(self, xyz, intensity, end, T, measured, lookup=None):
        """add_sweep() then infer()."""
        self.add_sweep(xyz, intensity, end, T, measured)
        return self.infer(lookup)

    def parse(self, msg, intensity_field):
        """parse_cpu() on the GPU: the message's bytes are copied once (CPU and GPU share the Thor's memory) and one
        kernel unpacks the fields, converts os_lidar to os_sensor and drops invalid and own-car points (the same
        points and order). Returns GPU tensors, or None for layouts it does not handle (then parse_cpu)."""
        f = {p.name: p for p in msg.fields}
        it_type = f[intensity_field].datatype if intensity_field in f else 0
        n, step = msg.width * msg.height, msg.point_step
        if (self.kernels is None or msg.is_bigendian or n == 0 or len(msg.data) < n * step
                or any(k not in f or f[k].datatype != 7 for k in 'xyz') or ('t' in f and f['t'].datatype != 6)
                or (it_type and it_type not in self.kernels.INTENSITY_TYPES)):
            return None
        with torch.cuda.stream(self.stream), torch.no_grad():
            raw = torch.frombuffer(msg.data, dtype=torch.uint8, count=n * step)
            if self.staging is None or len(self.staging) < len(raw):  # pinned host buffer: an asynchronous copy
                self.staging = torch.empty(len(raw) + len(raw) // 4, dtype=torch.uint8, pin_memory=True)
            self.stream.synchronize()  # (the previous copy out of the staging buffer is done)
            self.staging[:len(raw)].copy_(raw)
            dev_raw = self.staging[:len(raw)].to(self.dev, non_blocking=True)
            return self.kernels.unpack(
                dev_raw, n, step, (f['x'].offset, f['y'].offset, f['z'].offset, f[intensity_field].offset if it_type else 0,
                                   f['t'].offset if 't' in f else 0),
                it_type, 't' in f, msg.header.frame_id == 'os_lidar', EGO_BOX, LIDAR_TO_SENSOR_Z)

    def add_sweep(self, xyz, intensity, end, T, measured):
        """One scan into the sweep buffer: xyz [n, 3] / intensity [n] numpy or GPU tensors (os_sensor, ego returns
        removed), end = scan end (s), T = os_sensor -> enu at end or None, measured = T is a measured (not predicted)
        pose."""
        with torch.cuda.stream(self.stream), torch.no_grad():
            p = xyz if torch.is_tensor(xyz) else torch.from_numpy(xyz).to(self.dev, non_blocking=True)
            it = intensity if torch.is_tensor(intensity) else torch.from_numpy(intensity).to(self.dev, non_blocking=True)
            sw = self.sweeps
            if T is None or (sw and (end - sw[-1]['end'] > 0.25 or end <= sw[-1]['end'] or sw[-1]['pose'] is None)):
                sw.clear()  # no pose, a gap or time going back: start over (one sweep)
            sw.append(self.place({'xyz': p, 'intensity': it, 'end': end, 'measured': measured, 'stamp_ns': int(end * 1e9)}, T))

    def place(self, s, T):
        """A sweep's pose T (None: identity) and its normalised heights (frame-independent)."""
        s['pose'] = T
        s['z_norm'] = self.z_norm(s['xyz'], T)
        return s

    def infer(self, lookup=None):
        """Boxes for the newest sweep from the buffered sweeps; lookup(t) -> measured pose or None first refines
        older sweeps that were placed with a predicted pose."""
        CP, dev, sync = self.CP, self.dev, self.stream.synchronize
        t = [time.perf_counter()]
        with torch.cuda.stream(self.stream), torch.no_grad():
            sw = self.sweeps
            T = sw[-1]['pose']
            if lookup is not None:
                for s in sw:  # older sweeps placed with a predicted pose: the measured one once it is in
                    if not s['measured'] and s['pose'] is not None:
                        Tm = lookup(s['end'])
                        if Tm is not None:
                            s['measured'] = True
                            self.place(s, Tm)
            T = sw[-1]['pose']
            scans = list(sw)
            ground = self.ground is not None and T is not None
            if self.kernels is not None:
                pts, key = self.kernels.prepare(CP, scans[::-1], ground, self.z_shift)  # newest first, as CP.build_input
                sync(); t.append(time.perf_counter())
                v, n, c, n_pts = self.kernels.group(CP, pts, key)
            else:
                P = np.stack([s['pose'] if s['pose'] is not None else np.eye(4) for s in scans])
                pts = CP.build_input_torch(scans, P, np.array([s['stamp_ns'] for s in scans]), len(scans) - 1, self.z_shift,
                                           len(scans), ground)
                sync(); t.append(time.perf_counter())
                v, n, c, n_pts = voxelize_fast(CP, pts, torch.ones(len(pts), dtype=torch.bool, device=dev))
            sync(); t.append(time.perf_counter())
            if self.pfn is None:  # fused: pillar encoder + scatter (the 'scatter' stage is then empty)
                self.canvas.zero_()
                self.kernels.pfn_scatter(CP, v, n, c, self.pfn_w, self.pfn_b, self.canvas)
                sync(); t.append(time.perf_counter())
            else:
                f = self.pfn(voxels=v, num_points=n, coors=c)['pillar_features']
                sync(); t.append(time.perf_counter())
                self.canvas.zero_()  # (clearing only the last scan's cells is slower: strided writes)
                self.canvas.index_copy_(1, c[:, 2].long() * CP.GRID + c[:, 3].long(), f.float().t().contiguous())
            sync(); t.append(time.perf_counter())
            o = self.rpn(bev=self.canvas.view(1, 64, CP.GRID, CP.GRID))
            sync(); t.append(time.perf_counter())
            dets = decode_boxes(CP, tuple(o[k] for k in OUT_NAMES), self.score, self.z_shift)
            if dets and self.ground is not None and T is not None:  # box heights back from the normalised frame
                w = np.array([d['center'] for d in dets], np.float32) @ T[:3, :3].T.astype(np.float32) + T[:3, 3].astype(np.float32)
                road = self.ground.at(w[:, 0], w[:, 1]) - np.float32(T[2, 3])
                for d, r in zip(dets, road):
                    d['center'][2] = d['center'][2] + float(r) + ROAD_BELOW
            t.append(time.perf_counter())
        info = {k: (b - a) * 1000 for k, a, b in zip(self.STAGES, t, t[1:])}
        info.update(sweeps=len(scans), pillars=len(v), points=int(n_pts))
        return dets, info


def ego_and_valid(xyz):
    ok = np.isfinite(xyz).all(1) & (np.abs(xyz).sum(1) > 0.1)
    (x0, x1), (y0, y1), (zl, zh) = EGO_BOX
    ego = (xyz[:, 0] > x0) & (xyz[:, 0] < x1) & (xyz[:, 1] > y0) & (xyz[:, 1] < y1) & (xyz[:, 2] > zl) & (xyz[:, 2] < zh)
    return ok, ok & ~ego


def parse_cpu(msg, intensity_field):
    """PointCloud2 -> kept points xyz [k, 3] (os_sensor), intensity [k] (numpy) and the largest time offset (ns) of
    the valid points (0 without)."""
    xyz, inten, toff = cloud_arrays(msg, intensity_field)
    if msg.header.frame_id == 'os_lidar':
        xyz[:, 0], xyz[:, 1] = -xyz[:, 0], -xyz[:, 1]
        xyz[:, 2] += LIDAR_TO_SENSOR_Z
    ok, keep = ego_and_valid(xyz)
    tmax = int(toff[ok].max()) if toff is not None and ok.any() else 0
    return np.ascontiguousarray(xyz[keep]), np.ascontiguousarray(inten[keep]), tmax


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model-dir', type=Path, default=MODEL_DIR)
    parser.add_argument('--map', type=Path, default=ROOT / 'maps/local_gps_recording_002')
    parser.add_argument('--points-topic', default='/points')
    parser.add_argument('--odometry-topic', default='/camera_lidar_bev/localization/odometry')
    parser.add_argument('--detections-topic', default='/camera_lidar_bev/lidar_detections_3d')
    parser.add_argument('--score', type=float, default=0.5, help='score threshold (the package recommends 0.5)')
    parser.add_argument('--sweeps', type=int, default=10)
    parser.add_argument('--z-shift', type=float, default=-0.09, help='-1.84 - road z below the sensor (package value)')
    parser.add_argument('--no-ground', action='store_true', help='raw z instead of the map road heights (untested)')
    parser.add_argument('--intensity-field', default='reflectivity')
    parser.add_argument('--rpn-precision', choices=('fp16', 'fp32'), default='fp16')
    parser.add_argument('--no-triton', action='store_true', help='PyTorch input and pillars instead of the Triton kernels')
    parser.add_argument('--max-rate', type=float, default=20.0,
                        help='network runs per second at most (every scan still enters the sweep buffer)')
    args = parser.parse_args()

    rclpy.init()
    node = rclpy.create_node('centerpoint_ft_detector')
    log = node.get_logger()
    grid_file = args.map / 'ground_z_enu.npz'
    if not args.no_ground and not grid_file.exists():
        log.warn(f'no {grid_file} (tools/build_ground_grid.py): raw z, as with --no-ground')
    net = CenterPointFT(args.model_dir, grid_file if not args.no_ground and grid_file.exists() else None, args.score,
                        args.sweeps, args.z_shift, args.rpn_precision, log=log.info, triton=not args.no_triton)
    pub = node.create_publisher(Detection3DArray, args.detections_topic, 5)
    poses = Poses()
    pending = deque(maxlen=6)  # scans not yet in the sweep buffer (0.3 s at 20 Hz)
    cond = threading.Condition()
    last_infer = [0.0]

    def fresh_stats():
        return {'n': 0, 'boxes': 0, 'buffered': 0, 't': time.monotonic(), 'pose': {'measured': 0, 'predicted': 0, 'none': 0},
                'ms': [], 'lat': [], 'held': [], 'parse': [], 'stages': {k: [] for k in CenterPointFT.STAGES}, 'sweeps': [], 'pillars': []}
    stats = fresh_stats()

    def on_odometry(m):
        if m.child_frame_id != 'os_sensor':
            return
        T = np.eye(4)
        T[:3, :3] = quat_matrix(m.pose.pose.orientation)
        p = m.pose.pose.position
        T[:3, 3] = (p.x, p.y, p.z)
        poses.add(m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, T)

    def on_points(m):
        with cond:
            pending.append((m, time.monotonic()))
            cond.notify()

    def buffer(msg):
        """Parse one scan, place it with the localization pose and add it to the sweep buffer."""
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        got = net.parse(msg, args.intensity_field)  # on the GPU (None: a layout it does not handle)
        xyz, inten, tmax = got if got is not None else parse_cpu(msg, args.intensity_field)
        end = stamp + tmax * 1e-9
        T, measured = poses.at(end)
        if T is None:
            T = poses.predict(end)
        stats['pose']['measured' if measured else 'predicted' if T is not None else 'none'] += 1
        net.add_sweep(xyz, inten, end, T, measured)
        stats['buffered'] += 1

    def process(msgs):
        """Every pending scan into the buffer, then (rate permitting) the network on the newest."""
        t0 = time.perf_counter()
        for m, _ in msgs:
            buffer(m)
        msg, receipt = msgs[-1]
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if time.monotonic() - last_infer[0] < 0.7 / args.max_rate:  # (slack: scans arrive unevenly)
            return
        last_infer[0] = time.monotonic()
        t1 = time.perf_counter()
        dets, info = net.infer(lambda t: poses.at(t)[0])
        out = Detection3DArray()
        out.header = msg.header
        out.header.frame_id = 'os_sensor'
        for d in dets:
            m = Detection3D()
            m.header = out.header
            m.bbox.center.position.x, m.bbox.center.position.y, m.bbox.center.position.z = (float(v) for v in d['center'])
            m.bbox.center.orientation.z, m.bbox.center.orientation.w = math.sin(d['yaw'] / 2), math.cos(d['yaw'] / 2)
            m.bbox.size.x, m.bbox.size.y, m.bbox.size.z = (float(v) for v in d['size'])
            h = ObjectHypothesisWithPose()
            h.hypothesis.class_id, h.hypothesis.score = NAMES.get(d['label'], d['label']), float(d['score'])
            m.results.append(h)
            out.detections.append(m)
        pub.publish(out)
        stats['n'] += 1
        stats['boxes'] += len(dets)
        stats['ms'].append((time.perf_counter() - t0) * 1000)
        stats['parse'].append((t1 - t0) * 1000)
        stats['lat'].append((node.get_clock().now().nanoseconds * 1e-9 - stamp) * 1000)
        stats['held'].append((time.monotonic() - receipt) * 1000)
        for k in CenterPointFT.STAGES:
            stats['stages'][k].append(info[k])
        stats['sweeps'].append(info['sweeps'])
        stats['pillars'].append(info['pillars'])

    stop = threading.Event()

    def report():
        nonlocal stats
        dt = time.monotonic() - stats['t']
        if dt < 5.0 or not stats['n']:
            return
        med = lambda v: float(np.median(v))  # noqa: E731
        stages = ' '.join(f'{k} {med(v):.0f}' for k, v in stats['stages'].items())
        log.info(f"{stats['n'] / dt:.1f} scans/s ({stats['buffered'] / dt:.1f} into the sweeps), {med(stats['ms']):.0f} ms per scan (p95 {np.percentile(stats['ms'], 95):.0f}: "
                 f"parse {med(stats['parse']):.0f} {stages}), received->boxes {med(stats['held']):.0f} ms, scan stamp->boxes {med(stats['lat']):.0f} ms, "
                 f"{stats['boxes'] / stats['n']:.1f} boxes/scan, {med(stats['sweeps']):.0f} sweeps, "
                 f"{med(stats['pillars']) / 1000:.0f} k pillars, poses {stats['pose']}, "
                 f"ground {'map' if net.ground is not None else 'raw z'}")
        stats = fresh_stats()

    def worker():
        while not stop.is_set():
            with cond:
                while not pending and not stop.is_set():
                    cond.wait(0.5)
                msgs = list(pending)
                pending.clear()
            if not msgs:
                continue
            try:
                process(msgs)
            except Exception as e:  # keep running; say what failed
                log.error(f'scan skipped: {type(e).__name__}: {e}', throttle_duration_sec=5.0)
            report()

    node.create_subscription(Odometry, args.odometry_topic, on_odometry, QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE))
    node.create_subscription(PointCloud2, args.points_topic, on_points, qos_profile_sensor_data)
    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    log.info(f'CenterPoint-FT ({args.model_dir.name}, rpn {args.rpn_precision}, {net.mode}) on {args.points_topic}: '
             f'up to {args.sweeps} sweeps, '
             f'score >= {args.score}, ground {"map " + grid_file.name if net.ground is not None else "raw z"} -> {args.detections_topic}')
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.2)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        stop.set()
        with cond:
            cond.notify()
        thread.join(timeout=5)
        net.close()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
