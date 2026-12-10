"""Put the exported HD map (hdmap3d.json + poses.csv) into the LiDAR frame of any scan or timestamp.

numpy only; Open3D is optional (line_set(), and the --show demo).

    from hdmap_overlay import HDMapOverlay
    m = HDMapOverlay("/path/to/hdmap3d_<version>")
    for pl in m.polylines(frame="os_lidar", ros_ns=stamp_of_current_scan, max_range=80):
        draw_polyline(pl["points"], pl["color"])          # points: (N, 3) in the frame of that scan

Frames
    map       Ouster calibration frame of LiDAR scan 0 (x fwd, y left, z up). The map is stored in this frame.
    calib     Ouster calibration frame of a given scan          X_map   = T_map_from_calib(scan) @ X_calib
    os_lidar  frame of the raw .pcd points of a given scan      X_calib = T_calib_from_os_lidar @ X_os_lidar

Demo:  python3 hdmap_overlay.py --scan 1000 --pcd /path/to/lidar/001000.pcd --show
"""
import argparse
import csv
import json
import os

import numpy as np


def _quat(R):
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = np.copysign(np.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    q = np.array([w, x, y, z])
    return q / np.linalg.norm(q)


def _rot(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _interp(Ta, Tb, a):
    qa, qb = _quat(Ta[:3, :3]), _quat(Tb[:3, :3])
    if np.dot(qa, qb) < 0:
        qb = -qb
    d = np.clip(np.dot(qa, qb), -1, 1)
    th = np.arccos(d)
    q = qa if th < 1e-9 else (np.sin((1 - a) * th) * qa + np.sin(a * th) * qb) / np.sin(th)
    T = np.eye(4)
    T[:3, :3] = _rot(q / np.linalg.norm(q))
    T[:3, 3] = (1 - a) * Ta[:3, 3] + a * Tb[:3, 3]
    return T


class HDMapOverlay:
    def __init__(self, folder=None):
        folder = folder or os.path.dirname(os.path.abspath(__file__))
        self.doc = json.load(open(os.path.join(folder, "hdmap3d.json")))
        self.T_calib_from_os = np.array(self.doc["T_calib_from_os_lidar"], float)
        rows = list(csv.reader(open(os.path.join(folder, "poses.csv"))))[1:]
        self.scan = np.array([int(r[0]) for r in rows])
        self.ros_ns = np.array([int(r[1]) for r in rows], dtype=np.int64)
        self.wall_ns = np.array([int(r[2]) for r in rows], dtype=np.int64)
        self.T = np.array([[float(v) for v in r[3:]] for r in rows]).reshape(-1, 4, 4)
        self.items = [(layer, it) for layer, items in self.doc["layers"].items() for it in items]
        self.layers = list(self.doc["layers"].keys())

    def pose(self, scan=None, ros_ns=None, wall_ns=None):
        """T_map_from_calib for a scan index, or interpolated at a ROS / wall-clock timestamp (ns)."""
        if scan is not None:
            return self.T[int(np.searchsorted(self.scan, scan))]
        t, base = (ros_ns, self.ros_ns) if ros_ns is not None else (wall_ns, self.wall_ns)
        j = int(np.clip(np.searchsorted(base, t), 1, len(base) - 1))
        a = float(np.clip((t - base[j - 1]) / max(base[j] - base[j - 1], 1), 0, 1))
        return _interp(self.T[j - 1], self.T[j], a)

    def T_from_map(self, frame="os_lidar", **when):
        """4x4 transform taking map coordinates into `frame` ('map', 'calib' or 'os_lidar') at that scan / time."""
        if frame == "map":
            return np.eye(4)
        T_calib_from_map = np.linalg.inv(self.pose(**when))
        if frame == "calib":
            return T_calib_from_map
        if frame == "os_lidar":
            return np.linalg.inv(self.T_calib_from_os) @ T_calib_from_map
        raise ValueError(frame)

    def polylines(self, frame="os_lidar", layers=None, max_range=None, **when):
        """[{layer, id, color (r,g,b 0-255), points (N,3)}] in `frame`; closed polygons repeat their first point.
        layers: subset of self.layers, e.g. ["lane_line", "curb", "crosswalk", "stop_line"]."""
        M = self.T_from_map(frame, **when)
        out = []
        for layer, it in self.items:
            if layers and layer not in layers:
                continue
            P = np.asarray(it["points"], float)
            Q = P @ M[:3, :3].T + M[:3, 3]
            if it.get("closed"):
                Q = np.vstack([Q, Q[:1]])
            if max_range is not None and not (np.linalg.norm(Q[:, :2], axis=1) < max_range).any():
                continue
            out.append(dict(layer=layer, id=it["id"], color=tuple(it["color"]), points=Q))
        return out

    def line_set(self, **kw):
        """Open3D LineSet of polylines(**kw)."""
        import open3d as o3d
        V, E, C = [], [], []
        for pl in self.polylines(**kw):
            b = len(V)
            V += pl["points"].tolist()
            E += [[b + i, b + i + 1] for i in range(len(pl["points"]) - 1)]
            C += [[c / 255 for c in pl["color"]]] * (len(pl["points"]) - 1)
        ls = o3d.geometry.LineSet(o3d.utility.Vector3dVector(np.array(V)), o3d.utility.Vector2iVector(np.array(E)))
        ls.colors = o3d.utility.Vector3dVector(np.array(C))
        return ls


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scan", type=int, required=True, help="LiDAR scan index (row of poses.csv)")
    ap.add_argument("--pcd", help="that scan's .pcd file (os_lidar frame) to show under the map")
    ap.add_argument("--range", type=float, default=80.0)
    ap.add_argument("--show", action="store_true", help="open an Open3D window")
    a = ap.parse_args()
    m = HDMapOverlay()
    pls = m.polylines(frame="os_lidar", scan=a.scan, max_range=a.range)
    print(f"{len(pls)} map elements within {a.range} m of scan {a.scan}")
    if a.show:
        import open3d as o3d
        geo = [m.line_set(frame="os_lidar", scan=a.scan, max_range=a.range)]
        if a.pcd:
            geo.append(o3d.io.read_point_cloud(a.pcd))
        o3d.visualization.draw_geometries(geo)
