#!/usr/bin/env python3
"""Learn the roadside clutter you drive past from recorded drives: MAP/roadside_clutter.json (needs ROS 2 to read bags).

The detector calls some fixed things beside the road 'person', 'bicycle', 'traffic_cone' or 'barrier' (bins, posts,
signs put up after the map was made), and the planner would stop for them. A spot is clutter when, on at least
--min-drives of the drives, a small object stood still there beside the path (its inner edge >= edge_margin_m beyond
the car's side, as in planner_core) and you drove past it at >= --pass-mph. The planner (planner_core.load_fixtures)
then treats it like fixed structure of the map: not a stop, not a slowdown. Anything that comes nearer the path, or
moves, is an obstacle again, and objects in the path are never clutter.

  source /opt/ros/jazzy/setup.bash && source install/setup.bash
  /usr/bin/python3 tools/learn_roadside_clutter.py data/drive_A data/drive_B [data/drive_C ...]   # default: newest 5

Rerun after more drives; check the spots (printed, with a map position) before driving with them.
"""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path

import numpy as np

from export_prediction_dataset import read_bag
from planner_core import SMALL_CLASSES, PlannerConfig, RoutePlanner
from route_geometry import Route

ROOT = Path(__file__).resolve().parents[1]
MPH = 0.44704


def drive_spots(drive, route, cfg, pass_mps, cell=0.5, min_frames=5):
    """{(i, j) cell: {'n', 'classes', 'xy', 'lat', 's'}} of still small objects beside the path you drove past."""
    frame_t, ego, dets = read_bag(drive / 'bag', min_score=cfg.min_detection_score, classes=SMALL_CLASSES)
    t = np.array(frame_t)
    xy = np.array([e[:2] for e in ego]).reshape(-1, 2)
    s_ego, prev = np.full(len(t), np.nan), None
    for i, (x, y, *_) in enumerate(ego):
        p = route.project(x, y, 0.0, s_prev=prev, max_dist=5.0, max_heading=3.3, ahead_m=80.0) if prev is not None \
            else route.project(x, y, 0.0, max_dist=5.0, max_heading=3.3)
        if p is not None:
            s_ego[i], prev = p[0], p[0]
    speed = np.zeros(len(t))
    j0, j1 = np.clip(np.arange(len(t)) - 5, 0, None), np.clip(np.arange(len(t)) + 5, None, len(t) - 1)
    ok = t[j1] - t[j0] > 0.1
    speed[ok] = np.linalg.norm(xy[j1[ok]] - xy[j0[ok]], axis=1) / (t[j1[ok]] - t[j0[ok]])
    floating = RoutePlanner(route, [], cfg).floating
    spots = {}
    for f, cls, p, size, _, _ in dets:
        if not np.isfinite(s_ego[f]) or floating(p[0], p[1], p[2], cls, size[2]):
            continue
        pr = route.project(p[0], p[1], 0.0, s_prev=s_ego[f], max_dist=cfg.corridor_half_width_m + 3.0,
                           max_heading=math.pi + 0.1, ahead_m=40.0)
        if pr is None or pr[0] <= s_ego[f]:
            continue
        width = min(size[:2])
        if abs(pr[1]) - width / 2 > cfg.corridor_half_width_m:
            continue  # outside the corridor: the planner ignores it anyway
        if abs(pr[1]) - width / 2 - cfg.ego_half_width_m < cfg.edge_margin_m:
            continue  # in or next to the path: never clutter
        # you drove past it: when your front reached it, at speed
        k = np.nonzero(np.isfinite(s_ego) & (np.arange(len(t)) > f) & (s_ego + cfg.lidar_to_front_m >= pr[0]))[0]
        if not len(k) or t[k[0]] - t[f] > 15.0 or speed[k[0]] < pass_mps:
            continue
        key = (int(math.floor(p[0] / cell)), int(math.floor(p[1] / cell)))
        sp = spots.setdefault(key, {'n': 0, 'classes': {}, 'xy': [], 'lat': [], 's': []})
        sp['n'] += 1
        sp['classes'][cls] = sp['classes'].get(cls, 0) + 1
        sp['xy'].append(p[:2])
        sp['lat'].append(pr[1])
        sp['s'].append(pr[0])
    return {k: v for k, v in spots.items() if v['n'] >= min_frames}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('drives', nargs='*', type=Path)
    parser.add_argument('--map', type=Path, default=ROOT / 'maps/local_gps_recording_002')
    parser.add_argument('--min-drives', type=int, default=2)
    parser.add_argument('--pass-mph', type=float, default=6.0, help='you drove past it at least this fast')
    args = parser.parse_args()
    drives = args.drives or sorted(d for d in (ROOT / 'data').glob('drive_*') if (d / 'bag').exists())[-5:]
    route, cfg = Route(args.map / 'gps_alignment/trajectory_enu.csv'), PlannerConfig()
    per_drive = []
    for d in drives:
        sp = drive_spots(d, route, cfg, args.pass_mph * MPH)
        print(f'{d.name}: {len(sp)} cells with still objects beside the path you drove past')
        per_drive.append(sp)
    # spots: cells seen on >= min_drives drives (a neighbouring cell counts: box centres jitter)
    keys = set().union(*per_drive) if per_drive else set()
    out = []
    for key in sorted(keys):
        hits = [sp for sp in per_drive if any((key[0] + i, key[1] + j) in sp for i in (-1, 0, 1) for j in (-1, 0, 1))]
        if len(hits) < args.min_drives or key not in max(hits, key=lambda sp: sp.get(key, {'n': 0})['n']):
            continue
        cells = [sp[(key[0] + i, key[1] + j)] for sp in hits for i in (-1, 0, 1) for j in (-1, 0, 1)
                 if (key[0] + i, key[1] + j) in sp]
        xy = np.vstack([c['xy'] for c in cells])
        classes = {}
        for c in cells:
            for k, v in c['classes'].items():
                classes[k] = classes.get(k, 0) + v
        out.append({'x': round(float(np.median(xy[:, 0])), 2), 'y': round(float(np.median(xy[:, 1])), 2),
                    'route_s_m': round(float(np.median(np.concatenate([c['s'] for c in cells]))), 1),
                    'lateral_m': round(float(np.median(np.concatenate([c['lat'] for c in cells]))), 2),
                    'drives': len(hits), 'detections': int(sum(classes.values())), 'classes': classes})
    # one spot per object: drop spots within 0.75 m of a stronger one
    out.sort(key=lambda o: -o['detections'])
    kept = []
    for o in out:
        if all(math.hypot(o['x'] - k['x'], o['y'] - k['y']) > 0.75 for k in kept):
            kept.append(o)
    kept.sort(key=lambda o: o['route_s_m'])
    path = args.map / 'roadside_clutter.json'
    path.write_text(json.dumps({'created_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
                                'drives': [d.name for d in drives], 'min_drives': args.min_drives,
                                'pass_mph': args.pass_mph, 'spots': kept}, indent=1) + '\n')
    for o in kept:
        side = 'left' if o['lateral_m'] > 0 else 'right'
        print(f"  route {o['route_s_m']:6.1f} m, {abs(o['lateral_m']):.2f} m {side}: "
              f"{', '.join(f'{k} x{v}' for k, v in sorted(o['classes'].items(), key=lambda kv: -kv[1]))} "
              f"({o['drives']} drives)")
    print(f'{len(kept)} spots -> {path}')


if __name__ == '__main__':
    main()
