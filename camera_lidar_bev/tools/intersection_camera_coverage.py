#!/usr/bin/env python3
"""How far each camera can see approaching cars at every intersection of the route (ROS-free geometry).

For each HD-map intersection the route passes (and, for the T-junctions it passes straight through, also waiting
on the side road's stop line), each approach road is extended straight for 120 m along its mapped direction; a car
(1.5 m tall) in its inbound lane (1.8 m right of the road axis) counts as visible to a camera when it is inside the
image (lens distortion included, 2 % margin) and at least --min-px tall at the 640 px detector input. Reported: the
farthest such distance from the intersection centre per approach and camera, and the LiDAR (CenterPoint grid
+-51.2 m) for comparison. Writes evaluation/intersection_camera_coverage.json.

  python3 tools/intersection_camera_coverage.py [--rig config/calibration/rig_20261125] [--min-px 10]
"""
import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import yaml

from planner_core import inside
from route_geometry import Route

ROOT = Path(__file__).resolve().parents[1]
CAMERAS = {'front_narrow': '1024x768', 'front_wide': '1920x1080', 'front_left': '1600x1200', 'front_right': '1600x1200'}
CAR_HEIGHT, LIDAR_HEIGHT, DETECTOR_PX, LIDAR_GRID = 1.5, 1.75, 640, 51.2


def load(rig):
    cams = {}
    for cam, size in CAMERAS.items():
        k = yaml.safe_load((rig / f'{cam}_{size}.yaml').read_text())
        t = yaml.safe_load((rig / f'{cam}_T_os_sensor.yaml').read_text())['transforms']['T_camera_from_os_sensor']['matrix']
        cams[cam] = {'K': np.array(k['camera_matrix']['data']).reshape(3, 3), 'D': np.array(k['distortion_coefficients']['data']),
                     'T': np.array(t), 'w': k['image_width'], 'h': k['image_height']}
    return cams


def car_px(c, p_sensor):
    """Car height in px at the detector input, or None when outside the image."""
    q = c['T'][:3, :3] @ p_sensor + c['T'][:3, 3]
    if q[2] < 1.0:
        return None
    u0, v0 = c['K'][0, 0] * q[0] / q[2] + c['K'][0, 2], c['K'][1, 1] * q[1] / q[2] + c['K'][1, 2]
    if not (-0.2 * c['w'] < u0 < 1.2 * c['w'] and -0.2 * c['h'] < v0 < 1.2 * c['h']):
        return None
    uv, _ = cv2.projectPoints(q.reshape(1, 1, 3), np.zeros(3), np.zeros(3), c['K'], c['D'])
    u, v = uv.reshape(2)
    if 0.02 * c['w'] <= u <= 0.98 * c['w'] and 0.02 * c['h'] <= v <= 0.98 * c['h']:
        return CAR_HEIGHT * c['K'][1, 1] * (DETECTOR_PX / max(c['w'], c['h'])) / q[2]
    return None


def legs_of(inter, lanes):
    """Directions (rad, from the centre outward) of the roads that bring traffic into the intersection."""
    poly = np.array(inter['points'])[:, :2]
    out = []
    for e in lanes:
        p = np.array(e['points'])[:, :2]
        if not (inside(p[-1][None], poly)[0] or np.min(np.linalg.norm(poly - p[-1], axis=1)) < 6):
            continue
        d = p[-1] - p[max(0, len(p) - 10)]
        leg = math.atan2(d[1], d[0]) + math.pi
        if all(abs((math.degrees(leg - l) + 180) % 360 - 180) > 40 for l in out):
            out.append(leg)
    return out


def reach(cams, centre, car_xy, heading, leg, min_px):
    c, s = math.cos(heading), math.sin(heading)
    ux, uy = math.cos(leg), math.sin(leg)
    out = {k: 0 for k in cams}
    out['lidar'] = 0
    for d in np.arange(8.0, 120.5, 1.0):
        dx, dy = centre[0] + ux * d - uy * 1.8 - car_xy[0], centre[1] + uy * d + ux * 1.8 - car_xy[1]
        p = np.array([c * dx + s * dy, -s * dx + c * dy, CAR_HEIGHT / 2 - LIDAR_HEIGHT])
        for k, cam in cams.items():
            px = car_px(cam, p)
            if px is not None and px >= min_px:
                out[k] = int(d)
        if abs(p[0]) <= LIDAR_GRID and abs(p[1]) <= LIDAR_GRID:
            out['lidar'] = int(d)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--rig', type=Path, default=ROOT / 'config/calibration/rig_20261125')
    parser.add_argument('--map', type=Path, default=ROOT / 'maps/local_gps_recording_002')
    parser.add_argument('--min-px', type=float, default=10.0, help='car height at the 640 px detector input to count as visible')
    args = parser.parse_args()
    cams = load(args.rig)
    route = Route(args.map / 'gps_alignment/trajectory_enu.csv')
    hd = json.loads((args.map / 'hdmap/hdmap3d_enu.json').read_text())['layers']
    lanes = [e for e in hd['lane_centerline'] if e.get('lane_type') == 'VEHICLE' and not e.get('is_intersection')]
    xy = np.c_[route.x, route.y]
    report = []
    for inter in hd['intersection']:
        poly = np.array(inter['points'])[:, :2]
        centre = poly.mean(0)
        idx = np.nonzero(inside(xy, poly))[0]
        if not len(idx):
            continue
        legs = legs_of(inter, lanes)
        if len(legs) < 2:
            continue
        i0 = idx[0]
        turn = math.degrees((route.heading[idx[-1]] - route.heading[i0] + math.pi) % (2 * math.pi) - math.pi)
        x, y, _, h, _ = (float(v) for v in route.at(route.s[i0] - 3.0))
        views = [('route approach', (x, y), h)]
        rel = [math.degrees((l - h + math.pi) % (2 * math.pi) - math.pi) for l in legs]
        ahead = any(abs(r) < 40 for r in rel)
        kind = '4-way' if len(legs) >= 4 or (ahead and len(legs) == 3 and sum(abs(r) > 40 for r in rel if abs(r) < 150) == 2) else 'T'
        if kind == 'T' and abs(turn) < 30:  # we pass the T on the through road: also wait on its stem
            stem = min(legs, key=lambda l: abs(abs((math.degrees(l - h) + 180) % 360 - 180) - 90))
            views.append(('waiting on the side road (stem)', tuple(centre + 12 * np.array([math.cos(stem), math.sin(stem)])), stem + math.pi))
        for view, car_xy, hv in views:
            entry = {'intersection': inter['id'], 'route_s': round(float(route.s[i0])), 'type': kind, 'view': view,
                     'route_action': 'straight' if abs(turn) < 30 else ('left turn' if turn > 0 else 'right turn'), 'approaches': {}}
            for leg in legs:
                r = math.degrees((leg - hv + math.pi) % (2 * math.pi) - math.pi)
                if abs(r) > 150:
                    continue  # the road the car is on
                name = 'opposite (ahead)' if abs(r) < 40 else ('left' if r > 0 else 'right')
                entry['approaches'][name] = reach(cams, centre, car_xy, hv, leg, args.min_px)
            report.append(entry)
            print(f"intersection {entry['intersection']} (route {entry['route_s']} m, {kind}, route goes {entry['route_action']}) - {view}:")
            for name, rr in entry['approaches'].items():
                print(f'    {name:17s}' + '  '.join(f'{k} {v:3d} m' for k, v in rr.items()))
    out = ROOT / 'evaluation/intersection_camera_coverage.json'
    out.write_text(json.dumps({'rig': str(args.rig), 'min_px_at_640': args.min_px, 'car_height_m': CAR_HEIGHT,
                               'note': 'farthest distance from the intersection centre at which an approaching car is visible',
                               'intersections': report}, indent=1) + '\n')
    print(f'wrote {out}')


if __name__ == '__main__':
    main()
