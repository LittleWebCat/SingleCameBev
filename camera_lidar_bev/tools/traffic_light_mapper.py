#!/usr/bin/env python3
"""Live colour of every mapped traffic light: camera detections (tools/traffic_light_detector.py) matched to the map.

For each detection frame (/camera_lidar_bev/traffic_lights/state, image stamp) the car pose at that stamp comes from
map localization (/camera_lidar_bev/localization/odometry, os_sensor in enu, nearest within --max-pose-gap-s). Every
kept mapped light (MAP/landmarks/landmarks_reviewed.json) within --max-range-m ahead is projected into the narrow camera
with the rig calibration (lens distortion included), and the projections are matched one-to-one (Hungarian) to the
detected boxes: a box matches when the projected point is within --match-px plus half the box height of it and the
box is 0.3-3x the size a 1 m signal head would have at that range. A matched light takes the box's colour (red /
yellow / green / other); the colour is held --hold-s through missed frames, then becomes 'unknown'.
Each signal on the route (planner_core.load_signals: the lights over the lane the route uses) gets a colour from its
lights: red if any says red, else yellow, else green, else unknown (a disagreement is resolved towards stopping).

Publishes /camera_lidar_bev/traffic_lights/mapped (JSON: per light colour, age, projected pixel, matched box, range;
per signal colour and lights) for the 3D view (tools/bev_scene_markers.py) and, later, the planner. --show draws the
projections on the detector's annotated image (yellow ring: a light the route obeys; grey: other lanes; filled when
matched). Read-only: it commands nothing.

  /usr/bin/python3 tools/traffic_light_mapper.py [--map maps/local_gps_recording_002] [--show]
"""
import argparse
from collections import deque
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
import yaml

from planner_core import PlannerConfig, assign_light_lanes, load_signals
from route_geometry import Route

ROOT = Path(__file__).resolve().parents[1]
PRIORITY = ('red', 'yellow', 'green')  # a signal's colour: the first of these any of its lights shows
DRAW = {'red': (40, 40, 255), 'yellow': (0, 210, 255), 'green': (60, 220, 60), 'other': (200, 200, 200), 'unknown': (120, 120, 120)}


def quat_matrix(q):
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class Camera:
    def __init__(self, rig, name, size):
        intr = yaml.safe_load((rig / f'{name}_{size}.yaml').read_text())
        extr = yaml.safe_load((rig / f'{name}_T_os_sensor.yaml').read_text())
        self.k = np.array(intr['camera_matrix']['data'], float).reshape(3, 3)
        self.d = np.array(intr['distortion_coefficients']['data'], float)
        self.t = np.array(extr['transforms']['T_camera_from_os_sensor']['matrix'], float)
        self.w, self.h = intr['image_width'], intr['image_height']

    def project(self, p_sensor):
        """(u, v) in the image, or None (behind the camera, outside the image)."""
        p = self.t[:3, :3] @ p_sensor + self.t[:3, 3]
        if p[2] < 1.0:
            return None
        u0, v0 = self.k[0, 0] * p[0] / p[2] + self.k[0, 2], self.k[1, 1] * p[1] / p[2] + self.k[1, 2]
        if not (-0.2 * self.w < u0 < 1.2 * self.w and -0.2 * self.h < v0 < 1.2 * self.h):
            return None  # far off-axis points can fold back into the image through the distortion terms
        uv, _ = cv2.projectPoints(p.reshape(1, 1, 3), np.zeros(3), np.zeros(3), self.k, self.d)
        u, v = (float(c) for c in uv.reshape(2))
        return (u, v) if 0 <= u < self.w and 0 <= v < self.h else None


def box_gap(box, u, v):
    return math.hypot(max(box[0] - u, 0.0, u - box[2]), max(box[1] - v, 0.0, v - box[3]))


class LightMapper:
    """Detections -> colour per mapped light and per route signal (ROS-free; tools/eval_light_mapping.py replays it).

    Each light is projected into the image and matched to a detected box. Since 2026-11-29 (signal 2 read red on green
    in half the frames: its own weak green box dropped out and the neighbour head's red box, 130 px away, was taken):
      * one image offset per frame for all lights (the projections are off together by tens of px: pose and
        calibration): the offset that puts the most mapped lights within tight_px + half a box height of a box,
        nearest to the previous offset on a tie (so with two heads close together it stays on the same one), then
        one-to-one matching within that tight window only; boxes the detector calls 'other' are not used;
      * colour hysteresis: a light changes colour only after change_frames alike readings within 0.6 s; a missed frame
        keeps its colour (hold_s, then unknown);
      * range: no colour beyond max_range_m 90 m (was 120: at 100-120 m the same ~16 px box was classified red and
        green in turn); from 25 mph a gentle stop needs about 60 m.
    'legacy=True' is the earlier behaviour (one-to-one nearest within match_px of the plain projection, the colour of
    the latest box, 120 m).
    """

    def __init__(self, cam, ids, pos, match_px=40.0, hold_s=1.0, max_range_m=90.0, head_m=1.0, legacy=False,
                 tight_px=14.0, max_offset_px=120.0, change_frames=3):
        self.cam, self.ids, self.pos = cam, list(ids), np.asarray(pos, float)
        self.match_px, self.hold_s, self.head_m, self.legacy = match_px, hold_s, head_m, legacy
        self.max_range_m = 120.0 if legacy else max_range_m
        self.tight_px, self.max_offset_px, self.change_frames = tight_px, max_offset_px, change_frames
        self.offset, self.offset_t = None, None  # (du, dv) of the last frame with matches
        self.state = {i: {'colour': 'unknown', 'seen_t': None, 'uv': None, 'box': None, 'range_m': None, 'stable': False,
                          'pending': []} for i in self.ids}

    def project(self, rot, p0):
        proj = {}
        ps = (self.pos - p0) @ rot  # into os_sensor (x forward, y left, z up)
        for i, p in zip(self.ids, ps):
            rng = math.hypot(p[0], p[1])
            if p[0] < 2.0 or rng > self.max_range_m:
                continue
            uv = self.cam.project(p)
            if uv is not None:
                proj[i] = (uv, rng)
        return proj

    def _pairs(self, proj, dets, off, window):
        """cost matrix (lights x boxes) of box gaps from projection + off within window(box height)."""
        pi = list(proj)
        cost = np.full((len(pi), len(dets)), 1e6)
        for a, i in enumerate(pi):
            (u, v), rng = proj[i]
            expect = self.cam.k[1, 1] * self.head_m / rng
            for b, L in enumerate(dets):
                bh = L['box'][3] - L['box'][1]
                if not 0.3 * expect <= bh <= 3.0 * expect:
                    continue
                g = box_gap(L['box'], u + off[0], v + off[1])
                if g <= window(bh):
                    cost[a, b] = g
        return pi, cost

    def step(self, t, proj, dets):
        """One detection frame: proj {light: ((u, v), range)}, dets [{'box', 'colour', 'stable'}]. Returns the
        number of matches."""
        matched = []
        if proj and dets:
            if self.legacy:
                pi, cost = self._pairs(proj, dets, (0.0, 0.0), lambda bh: self.match_px + 0.5 * bh)
            else:
                dets = [L for L in dets if L['colour'] != 'other']
                prev = self.offset if self.offset is not None and t - self.offset_t <= 3.0 else None
                cands = [prev] if prev is not None else [(0.0, 0.0)]
                for (u, v), _ in proj.values():
                    for L in dets:
                        o = ((L['box'][0] + L['box'][2]) / 2 - u, (L['box'][1] + L['box'][3]) / 2 - v)
                        if math.hypot(*o) <= self.max_offset_px:
                            cands.append(o)
                best = None
                for o in cands:
                    pi_, c_ = self._pairs(proj, dets, o, lambda bh: self.tight_px + 0.5 * bh)
                    rows, cols = linear_sum_assignment(c_)
                    ok = c_[rows, cols] < 1e6
                    ref = prev if prev is not None else (0.0, 0.0)
                    key = (int(ok.sum()), -math.hypot(o[0] - ref[0], o[1] - ref[1]))
                    if best is None or key > best[0]:
                        best = (key, o, pi_, c_)
                _, off, pi, cost = best
                if best[0][0] > 0:
                    self.offset = off if prev is None else (0.5 * prev[0] + 0.5 * off[0], 0.5 * prev[1] + 0.5 * off[1])
                    self.offset_t = t
            for a, b in zip(*linear_sum_assignment(cost)):
                if cost[a, b] < 1e6:
                    matched.append((pi[a], dets[b]))
        for i, L in matched:
            st = self.state[i]
            st['seen_t'], st['box'], st['stable'] = t, L['box'], L.get('stable', True)
            if self.legacy:
                st['colour'] = L['colour']
                continue
            st['pending'] = [q for q in st['pending'] if t - q[0] <= 0.6] + [(t, L['colour'])]
            recent = [c for _, c in st['pending'][-self.change_frames:]]
            if st['colour'] == 'unknown' or (len(recent) == self.change_frames and len(set(recent)) == 1):
                st['colour'] = recent[-1]
        for i in self.ids:
            st = self.state[i]
            st['uv'], st['range_m'] = (None, None) if i not in proj else (proj[i][0], round(proj[i][1], 1))
            if st['seen_t'] is not None and t - st['seen_t'] > self.hold_s:
                st['colour'], st['box'], st['pending'] = 'unknown', None, []
        return len(matched)

    def signal_colours(self, signals):
        out = {}
        for sg in signals:
            cs = [self.state[i]['colour'] for i in sg['lights']]
            out[str(sg['id'])] = {'colour': next((c for c in PRIORITY if c in cs), 'unknown'), 'lights': sg['lights'],
                                  'lane': sg['lane'], 'light_colours': cs}
        return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--map', type=Path, default=ROOT / 'maps/local_gps_recording_002')
    parser.add_argument('--rig', type=Path, default=ROOT / 'config/calibration/rig_20261125')
    parser.add_argument('--match-px', type=float, default=40.0)
    parser.add_argument('--hold-s', type=float, default=1.0, help='keep a light\'s last colour this long when unseen')
    parser.add_argument('--max-range-m', type=float, default=90.0,
                        help='lights farther than this get no colour (beyond 90 m the ~16 px boxes flipped red / green)')
    parser.add_argument('--max-pose-gap-s', type=float, default=0.15)
    parser.add_argument('--head-m', type=float, default=1.0, help='signal-head height for the box-size check')
    parser.add_argument('--show', action='store_true')
    parser.add_argument('--legacy-matching', action='store_true', help='the matching before 2026-11-29 (for comparison)')
    args = parser.parse_args()
    import rclpy  # ROS only for the node (LightMapper is ROS-free: tests, tools/eval_light_mapping.py)
    from nav_msgs.msg import Odometry
    from rclpy.executors import ExternalShutdownException
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import Image
    from std_msgs.msg import String

    cam = Camera(args.rig, 'front_narrow', '1024x768')
    landmarks = json.loads((args.map / 'landmarks/landmarks_reviewed.json').read_text())['landmarks']
    lights = {l['id']: l for l in landmarks if l.get('keep') and l['type'] == 'traffic_light'}
    layers = json.loads((args.map / 'hdmap/hdmap3d_enu.json').read_text())['layers']
    lanes = assign_light_lanes(layers, list(lights.values()))
    signals = load_signals(Route(args.map / 'gps_alignment/trajectory_enu.csv'), args.map, PlannerConfig())
    obeyed = {i for s in signals for i in s['lights']}
    ids = sorted(lights)
    pos = np.array([lights[i]['position_enu_m'] for i in ids], float)
    mapper = LightMapper(cam, ids, pos, args.match_px, args.hold_s, args.max_range_m, args.head_m, args.legacy_matching)
    state = mapper.state

    rclpy.init()
    node = rclpy.create_node('traffic_light_mapper')
    log = node.get_logger()
    pub = node.create_publisher(String, '/camera_lidar_bev/traffic_lights/mapped', 5)
    poses = deque(maxlen=200)  # (t, R, p) of os_sensor in enu
    stats = {'frames': 0, 'no_pose': 0, 'matched': 0, 'visible': 0, 't_log': time.monotonic()}
    shown = {'proj': {}, 'img': None}

    def on_odometry(m):
        if m.child_frame_id == 'os_sensor':
            p = m.pose.pose.position
            poses.append((m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, quat_matrix(m.pose.pose.orientation),
                          np.array([p.x, p.y, p.z])))

    def on_state(m):
        d = json.loads(m.data)
        t = d['stamp']
        stats['frames'] += 1
        pose = min(poses, key=lambda p: abs(p[0] - t), default=None)
        proj = {}
        if pose is None or abs(pose[0] - t) > args.max_pose_gap_s:
            stats['no_pose'] += 1
        else:
            proj = mapper.project(pose[1], pose[2])
        stats['visible'] += len(proj)
        stats['matched'] += mapper.step(t, proj, d.get('lights', []))
        out_lights = {str(i): {'colour': state[i]['colour'], 'age_s': None if state[i]['seen_t'] is None else round(t - state[i]['seen_t'], 2),
                               'visible': i in proj, 'range_m': state[i]['range_m'],
                               'uv': None if state[i]['uv'] is None else [round(c, 1) for c in state[i]['uv']],
                               'box': state[i]['box'], 'lane': lanes.get(i, {}).get('lane'), 'route': i in obeyed} for i in ids}
        out_signals = mapper.signal_colours(signals)
        pub.publish(String(data=json.dumps({'stamp': t, 'pose_ok': bool(proj) or (pose is not None and abs(pose[0] - t) <= args.max_pose_gap_s),
                                            'lights': out_lights, 'signals': out_signals})))
        shown['proj'] = {i: (proj[i][0], state[i]['colour'], i in obeyed, state[i]['seen_t'] == t) for i in proj}
        dt = time.monotonic() - stats['t_log']
        if dt >= 5.0:
            sig = ', '.join(f"{k}: {v['colour']}" for k, v in out_signals.items())
            log.info(f"{stats['frames'] / dt:.1f} frames/s, {stats['no_pose']} without a pose; mapped lights in view "
                     f"{stats['visible'] / max(stats['frames'], 1):.1f}/frame, matched {stats['matched'] / max(stats['frames'], 1):.1f}/frame"
                     f" | signals {sig or '-'}")
            stats.update(frames=0, no_pose=0, matched=0, visible=0, t_log=time.monotonic())

    def on_image(m):
        img = np.frombuffer(m.data, np.uint8).reshape(m.height, m.step)[:, :m.width * 3].reshape(m.height, m.width, 3).copy()
        for i, ((u, v), colour, route, hit) in shown['proj'].items():
            c = DRAW[colour] if hit else ((0, 200, 255) if route else (150, 150, 150))
            cv2.circle(img, (int(u), int(v)), 9, c, -1 if hit else 2)
            cv2.putText(img, f'#{i}' + (' route' if route else ''), (int(u) + 11, int(v) + 4), 0, 0.45, c, 1)
        cv2.imshow('mapped traffic lights', img)
        cv2.waitKey(1)

    node.create_subscription(Odometry, '/camera_lidar_bev/localization/odometry', on_odometry, 50)
    node.create_subscription(String, '/camera_lidar_bev/traffic_lights/state', on_state, 10)
    if args.show:
        node.create_subscription(Image, '/camera_lidar_bev/traffic_lights/image', on_image,
                                 QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))
    log.info(f'{len(ids)} mapped lights {ids}; signals ' +
             ', '.join(f"{s['id']} (route lane {s['lane']}: lights {s['lights']})" for s in signals) +
             '; waiting for localization and detections')
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
