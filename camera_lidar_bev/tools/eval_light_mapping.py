#!/usr/bin/env python3
"""Replay recorded drives through the traffic-light mapper (tools/traffic_light_mapper.LightMapper) and count flicker.

Reads /camera_lidar_bev/traffic_lights/state (detector boxes) and the localization from each drive's bag (needs ROS 2
to read bags), runs the earlier matching (legacy) and the current one, and per route signal reports how often its colour
changed, the flips that cannot be real (back to the previous colour within 1 s, or green -> red without yellow), and
how much of the time within 60 m it had a colour. The same colours through the planner's filter (planner_core
update_signals: 2 alike in 0.5 s, held 2 s) give the flips the planner would have acted on.

  source /opt/ros/jazzy/setup.bash && source install/setup.bash
  /usr/bin/python3 tools/eval_light_mapping.py data/drive_A [data/drive_B ...]      # default: newest 5 with a bag
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message

from planner_core import PlannerConfig, RoutePlanner, load_signals
from route_geometry import Route
from traffic_light_mapper import Camera, LightMapper, quat_matrix

ROOT = Path(__file__).resolve().parents[1]
ODOM, STATE = '/camera_lidar_bev/localization/odometry', '/camera_lidar_bev/traffic_lights/state'


def read(bag):
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=str(bag), storage_id='mcap'), rosbag2_py.ConverterOptions('', ''))
    types = {t.name: t.type for t in r.get_all_topics_and_types()}
    if STATE not in types:
        return [], []
    r.set_filter(rosbag2_py.StorageFilter(topics=[ODOM, STATE]))
    poses, frames = [], []
    while r.has_next():
        topic, data, _ = r.read_next()
        m = deserialize_message(data, get_message(types[topic]))
        if topic == ODOM:
            if m.child_frame_id == 'os_sensor':
                p = m.pose.pose.position
                poses.append((m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, quat_matrix(m.pose.pose.orientation),
                              np.array([p.x, p.y, p.z])))
        else:
            frames.append(json.loads(m.data))
    return sorted(poses, key=lambda p: p[0]), frames


def flips(series):
    """series [(t, colour)] of known colours -> (changes, impossible: back within 1 s or green -> red)."""
    changes, bad = 0, 0
    for k in range(1, len(series)):
        (t0, c0), (t1, c1) = series[k - 1], series[k]
        if c1 == c0:
            continue
        changes += 1
        back = k + 1 < len(series) and series[k + 1][1] == c0 and series[k + 1][0] - t1 < 1.0
        bad += int(back or (c0 == 'green' and c1 == 'red'))
    return changes, bad


def run(drive, cam, ids, pos, signals, route, legacy):
    poses, frames = read(drive / 'bag')
    if not frames:
        return None
    pt = np.array([p[0] for p in poses])
    mapper = LightMapper(cam, ids, pos, legacy=legacy)
    pl = RoutePlanner(route, [], PlannerConfig(), [dict(s) for s in signals])
    out = {str(s['id']): {'raw': [], 'planner': [], 'near_frames': 0, 'near_known': 0} for s in signals}
    s_prev = None
    for d in frames:
        t = d['stamp']
        k = int(np.clip(np.searchsorted(pt, t), 1, len(pt) - 1))
        k = k if abs(pt[k] - t) < abs(pt[k - 1] - t) else k - 1
        if abs(pt[k] - t) > 0.15:
            continue
        rot, p0 = poses[k][1], poses[k][2]
        mapper.step(t, mapper.project(rot, p0), d.get('lights', []))
        yaw = math.atan2(rot[1, 0], rot[0, 0])
        pr = route.project(p0[0], p0[1], yaw, s_prev=s_prev, max_dist=5.0, max_heading=1.0, ahead_m=80.0) if s_prev \
            else route.project(p0[0], p0[1], yaw, max_dist=5.0, max_heading=1.0)
        if pr is not None:
            s_prev = pr[0]
        for sid, sg in mapper.signal_colours(signals).items():
            if sg['colour'] in ('red', 'yellow', 'green'):
                pl.observe_light(int(sid), sg['colour'], t)
                out[sid]['raw'].append((t, sg['colour']))
            if s_prev is not None:
                to_go = next(s['stop_s'] for s in signals if str(s['id']) == sid) - s_prev
                if 0 < to_go < 60:
                    out[sid]['near_frames'] += 1
                    out[sid]['near_known'] += sg['colour'] != 'unknown'
        if s_prev is not None:
            pl.update_signals(s_prev, 0.0, t)
            for sig in pl.signals:
                if sig['state'] != 'unknown':
                    out[str(sig['id'])]['planner'].append((t, sig['state']))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('drives', nargs='*', type=Path)
    parser.add_argument('--map', type=Path, default=ROOT / 'maps/local_gps_recording_002')
    parser.add_argument('--rig', type=Path, default=ROOT / 'config/calibration/rig_20261125')
    args = parser.parse_args()
    drives = args.drives or sorted(d for d in (ROOT / 'data').glob('drive_*') if (d / 'bag').exists())[-5:]
    cam = Camera(args.rig, 'front_narrow', '1024x768')
    lights = {l['id']: l for l in json.loads((args.map / 'landmarks/landmarks_reviewed.json').read_text())['landmarks']
              if l.get('keep') and l['type'] == 'traffic_light'}
    ids = sorted(lights)
    pos = np.array([lights[i]['position_enu_m'] for i in ids], float)
    route = Route(args.map / 'gps_alignment/trajectory_enu.csv')
    signals = load_signals(route, args.map, PlannerConfig())
    total = {}
    for d in drives:
        for legacy in (True, False):
            res = run(d, cam, ids, pos, signals, route, legacy)
            if res is None:
                print(f'{d.name}: no traffic-light detections recorded')
                break
            name = 'before' if legacy else 'now   '
            parts = []
            for sid, r in res.items():
                ch, bad = flips(r['raw'])
                pch, pbad = flips(r['planner'])
                cover = r['near_known'] / max(r['near_frames'], 1)
                tt = total.setdefault((legacy, sid), [0, 0, 0, 0, 0, 0])
                for j, v in enumerate((ch, bad, pch, pbad, r['near_known'], r['near_frames'])):
                    tt[j] += v
                if r['near_frames'] or ch:
                    parts.append(f'signal {sid}: {ch} changes ({bad} impossible), planner {pch} ({pbad}), '
                                 f'colour {100 * cover:.0f} % of frames within 60 m')
            print(f'{d.name} {name}: ' + ('; '.join(parts) or 'no signal in view'))
    print('total:')
    for legacy in (True, False):
        for sid in sorted({k[1] for k in total}):
            ch, bad, pch, pbad, kn, nf = total.get((legacy, sid), [0] * 6)
            print(f"  {'before' if legacy else 'now   '} signal {sid}: {ch} changes, {bad} impossible; planner "
                  f"{pch} changes, {pbad} impossible; colour {100 * kn / max(nf, 1):.0f} % of frames within 60 m")


if __name__ == '__main__':
    main()
