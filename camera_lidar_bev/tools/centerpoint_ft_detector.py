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
README's untested fallback). Pillars, the pillar encoder (FP32 engine), the BEV scatter, the 2D network (FP16 engine)
and the decoding run on the GPU; circle NMS on the CPU, only for boxes above the score threshold (the same boxes as
NMS over everything, faster). Box heights are returned to the sensor frame.

On the sample clip (models/centerpoint_pillar_ft/samples): with the clip's own road heights 183 / 184 confident
reference boxes, with this map's grid 163 / 184 (8 extra), with raw z 139 / 184 (14 extra).

  source /opt/ros/jazzy/setup.bash && source install/setup.bash
  ../.venv/bin/python tools/centerpoint_ft_detector.py [--score 0.5] [--sweeps 10] [--no-ground]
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

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT.parent / 'models/centerpoint_pillar_ft'
NAMES = {'pedestrian': 'person'}  # nuScenes name -> the project's (others are the same)
EGO_BOX = ((-1.8, 0.7), (-0.9, 0.9), (-0.7, 0.2))  # the car's own returns (sensor frame), as in the package
LIDAR_TO_SENSOR_Z = 0.038195
ROAD_BELOW = 1.75  # the normalised road height below the sensor used in training (clip ground_z)
NP_TYPES = {1: np.int8, 2: np.uint8, 3: np.int16, 4: np.uint16, 5: np.int32, 6: np.uint32, 7: np.float32, 8: np.float64}


def cloud_arrays(msg, intensity_field):
    """xyz [n, 3] float32, intensity [n] float32, per-point time offset [n] ns (or None) from a PointCloud2."""
    fields = {f.name: f for f in msg.fields}
    raw = np.frombuffer(msg.data, np.uint8).reshape(-1, msg.point_step)

    def col(name):
        f = fields[name]
        dt = np.dtype(NP_TYPES[f.datatype]).newbyteorder('>' if msg.is_bigendian else '<')
        return raw[:, f.offset:f.offset + dt.itemsize].copy().view(dt).reshape(-1)
    xyz = np.stack([col('x'), col('y'), col('z')], 1).astype(np.float32)
    inten = (np.minimum(col(intensity_field), 255).astype(np.float32) if intensity_field in fields  # 0-255 as trained
             else np.zeros(len(xyz), np.float32))
    t = col('t').astype(np.int64) if 't' in fields else None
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
        self.z = torch.from_numpy(g['z'].astype(np.float32)).to(device)

    def __call__(self, x, y):
        i = ((y - self.origin[1]) / self.cell).long().clamp(0, self.z.shape[0] - 1)
        j = ((x - self.origin[0]) / self.cell).long().clamp(0, self.z.shape[1] - 1)
        return self.z[i, j]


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
    args = parser.parse_args()

    sys.path.insert(0, str(args.model_dir))
    import centerpoint_pillar as CP
    from run import TRTModule, build_engine
    CP.SCORE_THR = args.score  # NMS over the kept boxes only: lower boxes never remove higher ones, so the same result
    dev = torch.device('cuda')
    eng = args.model_dir / 'engines'
    pfn_e, rpn_e = eng / 'pfn_fp32.engine', eng / f'rpn_{args.rpn_precision}.engine'
    if not pfn_e.exists():
        P = CP.MAX_PILLARS
        build_engine(str(args.model_dir / 'onnx/pfn.onnx'), str(pfn_e), False, profile={
            'voxels': ((1, 20, 5), (70000, 20, 5), (P, 20, 5)), 'num_points': ((1,), (70000,), (P,)), 'coors': ((1, 4), (70000, 4), (P, 4))})
    if not rpn_e.exists():
        build_engine(str(args.model_dir / 'onnx/rpn.onnx'), str(rpn_e), args.rpn_precision == 'fp16')
    pfn_m, rpn_m = TRTModule(str(pfn_e)), TRTModule(str(rpn_e))
    vox = CP.Voxelizer()
    out_names = ['heatmap', 'reg', 'height', 'dim', 'rot', 'vel']
    ground = None
    grid_file = args.map / 'ground_z_enu.npz'
    if not args.no_ground:
        if grid_file.exists():
            ground = Ground(grid_file, dev)
        else:
            print(f'no {grid_file} (tools/build_ground_grid.py): raw z, as with --no-ground', flush=True)
    stream = torch.cuda.Stream()  # TensorRT on a non-default stream (no extra synchronisations)
    canvas = torch.zeros(64, CP.GRID * CP.GRID, device=dev)

    rclpy.init()
    node = rclpy.create_node('centerpoint_ft_detector')
    log = node.get_logger()
    pub = node.create_publisher(Detection3DArray, args.detections_topic, 5)
    poses = Poses()
    latest = {'msg': None}
    cond = threading.Condition()
    sweeps = deque(maxlen=args.sweeps)
    stats = {'n': 0, 'ms': deque(maxlen=200), 'lat': deque(maxlen=200), 'boxes': 0, 'pose': {'measured': 0, 'predicted': 0, 'none': 0},
             'sweeps': deque(maxlen=200), 't': time.monotonic(), 'pillars': deque(maxlen=200)}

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
            latest['msg'] = m
            cond.notify()

    def z_norm_of(xyz, T):
        """Height above the road under each point minus ROAD_BELOW (the training input), or the raw z."""
        if ground is None or T is None:
            return xyz[:, 2].clone()
        R = torch.as_tensor(T[:3, :3], dtype=torch.float32, device=dev)
        w = xyz @ R.t() + torch.as_tensor(T[:3, 3], dtype=torch.float32, device=dev)
        return w[:, 2] - ground(w[:, 0], w[:, 1]) - ROAD_BELOW

    def process(msg):
        t0 = time.perf_counter()
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        xyz, inten, toff = cloud_arrays(msg, args.intensity_field)
        if msg.header.frame_id == 'os_lidar':
            xyz[:, 0], xyz[:, 1] = -xyz[:, 0], -xyz[:, 1]
            xyz[:, 2] += LIDAR_TO_SENSOR_Z
        ok = np.isfinite(xyz).all(1) & (np.abs(xyz).sum(1) > 0.1)
        (x0, x1), (y0, y1), (zl, zh) = EGO_BOX
        ego = (xyz[:, 0] > x0) & (xyz[:, 0] < x1) & (xyz[:, 1] > y0) & (xyz[:, 1] < y1) & (xyz[:, 2] > zl) & (xyz[:, 2] < zh)
        keep = ok & ~ego
        end = stamp + (float(toff[ok].max()) * 1e-9 if toff is not None and ok.any() else 0.0)
        T, measured = poses.at(end)
        if T is None:
            T = poses.predict(end)
        kind = 'measured' if measured else 'predicted' if T is not None else 'none'
        stats['pose'][kind] += 1
        with torch.cuda.stream(stream), torch.no_grad():
            p = torch.from_numpy(xyz[keep]).to(dev, non_blocking=True)
            it = torch.from_numpy(inten[keep]).to(dev, non_blocking=True)
            if T is None or (sweeps and (end - sweeps[-1]['end'] > 0.25 or sweeps[-1]['pose'] is None)):
                sweeps.clear()  # no pose, or a gap: start over (one sweep)
            for s in sweeps:  # older sweeps whose pose was predicted: use the measured one once it is in
                if not s['measured'] and s['pose'] is not None:
                    Tm, ok_m = poses.at(s['end'])
                    if ok_m:
                        s['pose'], s['measured'], s['z_norm'] = Tm, True, z_norm_of(s['xyz'], Tm)
            sweeps.append({'xyz': p, 'intensity': it, 'z_norm': z_norm_of(p, T), 'end': end, 'pose': T, 'measured': measured,
                           'stamp_ns': int(end * 1e9)})
            scans = list(sweeps)
            P = np.stack([s['pose'] if s['pose'] is not None else np.eye(4) for s in scans])
            pts = CP.build_input_torch(scans, P, np.array([s['stamp_ns'] for s in scans]), len(scans) - 1, args.z_shift,
                                       len(scans), ground is not None and T is not None)
            v, n, c = vox(pts)
            f = pfn_m(voxels=v, num_points=n, coors=c)['pillar_features']
            canvas.zero_()
            canvas[:, c[:, 2].long() * CP.GRID + c[:, 3].long()] = f.float().t()
            o = rpn_m(bev=canvas.view(1, 64, CP.GRID, CP.GRID))
            dets = CP.to_sensor_frame(*CP.decode(tuple(o[k] for k in out_names)), args.z_shift, min_score=args.score)
        stream.synchronize()
        if dets and ground is not None and T is not None:  # box heights back from the normalised frame
            ctr = torch.tensor([d['center'] for d in dets], dtype=torch.float32, device=dev)
            R = torch.as_tensor(T[:3, :3], dtype=torch.float32, device=dev)
            w = ctr @ R.t() + torch.as_tensor(T[:3, 3], dtype=torch.float32, device=dev)
            road = (ground(w[:, 0], w[:, 1]) - float(T[2, 3])).cpu().numpy()
            for d, r in zip(dets, road):
                d['center'][2] = d['center'][2] + float(r) + ROAD_BELOW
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
        stats['lat'].append((node.get_clock().now().nanoseconds * 1e-9 - stamp) * 1000)
        stats['sweeps'].append(len(scans))
        stats['pillars'].append(len(v))

    stop = threading.Event()

    def worker():
        while not stop.is_set():
            with cond:
                while latest['msg'] is None and not stop.is_set():
                    cond.wait(0.5)
                msg, latest['msg'] = latest['msg'], None
            if msg is None:
                continue
            try:
                process(msg)
            except Exception as e:  # keep running; say what failed
                log.error(f'scan skipped: {type(e).__name__}: {e}', throttle_duration_sec=5.0)
            dt = time.monotonic() - stats['t']
            if dt >= 5.0 and stats['n']:
                ms, lat = np.array(stats['ms']), np.array(stats['lat'])
                log.info(f"{stats['n'] / dt:.1f} scans/s, {np.median(ms):.0f} ms per scan (p95 {np.percentile(ms, 95):.0f}), "
                         f"scan->boxes {np.median(lat):.0f} ms, {stats['boxes'] / stats['n']:.1f} boxes/scan, "
                         f"{np.median(stats['sweeps']):.0f} sweeps, {np.median(stats['pillars']) / 1000:.0f} k pillars, "
                         f"poses {stats['pose']}, ground {'map' if ground is not None else 'raw z'}")
                stats.update(n=0, boxes=0, t=time.monotonic(), pose={'measured': 0, 'predicted': 0, 'none': 0})

    node.create_subscription(Odometry, args.odometry_topic, on_odometry, QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE))
    node.create_subscription(PointCloud2, args.points_topic, on_points, qos_profile_sensor_data)
    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    log.info(f'CenterPoint-FT ({args.model_dir.name}, rpn {args.rpn_precision}) on {args.points_topic}: up to {args.sweeps} sweeps, '
             f'score >= {args.score}, ground {"map " + grid_file.name if ground is not None else "raw z"} -> {args.detections_topic}')
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.2)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        stop.set()
        thread.join(timeout=2)
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
