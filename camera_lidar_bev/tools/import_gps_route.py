#!/usr/bin/env python3
"""Bring a GPS-recorded route (NISSAN_RED_PANDA_STEERING routes/*.json, RTK) into the LiDAR map frame for the path tracker
and the planner.

    ../.venv/bin/python tools/import_gps_route.py ~/NISSAN_RED_PANDA_STEERING/routes/lab_20261209_142614.json

Writes MAP/gps_alignment/route_<name>_enu.csv (same columns as trajectory_enu.csv, so path_tracker and route_planner
read it unchanged) and a .json report beside it. The mapping drive's trajectory_enu.csv is left as it is.

Why not just convert lat/lon: the map's GPS alignment (gps_alignment/alignment.json) was fitted to the October SBAS
fixes, horizontal residual median 0.67 m / p95 1.86 m, no lever arm. An RTK route converted with it lands 0.5-1.9 m
off the LiDAR map, which the tracker would then steer the car onto. So the converted route is fitted (rotation +
shift, robust) onto the mapping drive's LiDAR route, which was driven in the same lanes: straights then agree to a
few tenths of a metre, and what is left (mostly at the turns) is how the new drive actually differs.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.interpolate import splev, splprep
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]


def mila_to_latlon(origin, xy):
    """MiLa route frame (mila/planning/route.py): x = dlon*cos(lat0)*111320, y = dlat*111320."""
    lat0, lon0 = origin
    return lat0 + xy[:, 1] / 111320.0, lon0 + xy[:, 0] / (111320.0 * math.cos(math.radians(lat0)))


def latlon_to_enu(lat, lon, origin):
    """WGS84 -> local ENU at the map origin (ECEF difference rotated), heights at the origin's."""
    a, f = 6378137.0, 1 / 298.257223563
    e2 = f * (2 - f)
    lat0, lon0, h0 = origin['latitude_deg'], origin['longitude_deg'], origin['altitude_m']

    def ecef(la, lo):
        la, lo = np.radians(la), np.radians(lo)
        n = a / np.sqrt(1 - e2 * np.sin(la) ** 2)
        return np.c_[(n + h0) * np.cos(la) * np.cos(lo), (n + h0) * np.cos(la) * np.sin(lo), (n * (1 - e2) + h0) * np.sin(la)]

    p = ecef(np.asarray(lat), np.asarray(lon)) - ecef(np.array([lat0]), np.array([lon0]))
    la, lo = math.radians(lat0), math.radians(lon0)
    rot = np.array([[-math.sin(lo), math.cos(lo), 0.0],
                    [-math.sin(la) * math.cos(lo), -math.sin(la) * math.sin(lo), math.cos(la)]])
    return p @ rot.T


def nearest_on_polyline(points, line):
    """Per point: distance to the polyline, signed side (+ left of its direction), index of the closest segment."""
    a, b = line[:-1], line[1:]
    ab = b - a
    l2 = np.maximum(np.sum(ab ** 2, 1), 1e-12)
    dist, side, seg = np.empty(len(points)), np.empty(len(points)), np.empty(len(points), int)
    for i, p in enumerate(points):
        t = np.clip(np.sum((p - a) * ab, 1) / l2, 0, 1)
        d = np.linalg.norm(p - (a + ab * t[:, None]), axis=1)
        k = int(np.argmin(d))
        dist[i], seg[i] = d[k], k
        side[i] = np.sign(ab[k, 0] * (p - a[k])[1] - ab[k, 1] * (p - a[k])[0])
    return dist, side, seg


def rigid(xy, x):
    c, s = math.cos(x[0]), math.sin(x[0])
    return xy @ np.array([[c, -s], [s, c]]).T + x[1:3]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('route', type=Path, help='MiLa route JSON: {"origin": [lat, lon], "waypoints": [[x, y, mph], ...]}')
    parser.add_argument('--map', type=Path, default=ROOT / 'maps/local_gps_recording_002')
    parser.add_argument('--out', type=Path, help='default: MAP/gps_alignment/route_<name>_enu.csv')
    parser.add_argument('--step-m', type=float, default=0.5, help='spacing of the written route')
    parser.add_argument('--smooth-m', type=float, default=0.03, help='spline smoothing, RMS metres per recorded point')
    parser.add_argument('--fit-to', type=Path, help='fit onto a drive that followed this route (data/drive_<UTC>/drive.csv, '
                        'the localized rear axle while moving) instead of the mapping drive\'s LiDAR route')
    args = parser.parse_args()

    doc = json.loads(args.route.read_text())
    align = json.loads((args.map / 'gps_alignment/alignment.json').read_text())
    lat, lon = mila_to_latlon(doc['origin'], np.asarray(doc['waypoints'], float)[:, :2])
    gps = latlon_to_enu(lat, lon, align['origin_wgs84'])

    mapping = np.genfromtxt(args.map / 'gps_alignment/trajectory_enu.csv', delimiter=',', names=True)
    line = np.c_[mapping['x_m'], mapping['y_m']]

    # Fit onto the mapping drive's LiDAR route, or with --fit-to onto where the car actually drove while following this
    # route; points beyond its ends (or > 5 m away after a plain conversion) are left out.
    target = line
    if args.fit_to:
        drive = np.genfromtxt(args.fit_to, delimiter=',', names=True)
        moving = np.hypot(drive['vx_mps'], drive['vy_mps']) > 0.5
        target = np.c_[drive['x_m'], drive['y_m']][moving & np.isfinite(drive['x_m'])]
    d0, _, _ = nearest_on_polyline(gps, target)
    use = d0 < 5.0
    fit = least_squares(lambda x: nearest_on_polyline(rigid(gps[use], x), target)[0], np.zeros(3), loss='soft_l1', f_scale=0.3)
    xy = rigid(gps, fit.x)

    # Smooth resample (the recording has a point every ~2.3 m; straight segments between them would put curvature spikes
    # into the planner's curve-speed rule).
    keep = np.r_[True, np.linalg.norm(np.diff(xy, axis=0), axis=1) > 0.05]
    tck, u = splprep([xy[keep, 0], xy[keep, 1]], s=keep.sum() * args.smooth_m ** 2)
    length = float(np.sum(np.linalg.norm(np.diff(np.array(splev(np.linspace(0, 1, 20000), tck)).T, axis=0), axis=1)))
    dense = np.array(splev(np.linspace(0, 1, int(length / args.step_m) + 1), tck)).T
    dx, dy = splev(np.linspace(0, 1, len(dense)), tck, der=1)
    heading = np.arctan2(dy, dx)

    # Height and the sensor's yaw offset from the mapping drive (the tracker reads the sensor yaw from the quaternion).
    _, _, seg = nearest_on_polyline(dense, line)
    z = mapping['z_m'][seg]
    q_yaw = np.arctan2(2 * (mapping['qw'] * mapping['qz'] + mapping['qx'] * mapping['qy']),
                       1 - 2 * (mapping['qy'] ** 2 + mapping['qz'] ** 2))
    tangent = np.arctan2(np.gradient(line[:, 1]), np.gradient(line[:, 0]))
    moving = np.r_[np.linalg.norm(np.diff(line, axis=0), axis=1), 0] > 0.2
    yaw_offset = float(np.median(np.angle(np.exp(1j * (q_yaw - tangent))[moving])))
    yaw = heading + yaw_offset
    stamps = mapping['stamp_sec'][0] + 0.1 * np.arange(len(dense))

    out = args.out or args.map / f'gps_alignment/route_{args.route.stem}_enu.csv'
    with out.open('w') as f:
        f.write('stamp_sec,x_m,y_m,z_m,qx,qy,qz,qw\n')
        for t, (x, y), h, w in zip(stamps, dense, z, yaw):
            f.write(f'{t:.6f},{x:.4f},{y:.4f},{h:.4f},0,0,{math.sin(w / 2):.9f},{math.cos(w / 2):.9f}\n')

    # Report: how far the new route lies from the mapping route, along its length.
    dist, side, seg = nearest_on_polyline(dense, line)
    mapping_s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    s = np.arange(len(dense)) * length / max(len(dense) - 1, 1)
    plain, _, _ = nearest_on_polyline(gps[use], target)
    fitted, _, _ = nearest_on_polyline(xy[use], target)
    stretches = []
    for a in np.arange(0, length, 50.0):
        m = (s >= a) & (s < a + 50)
        if m.any():
            stretches.append({'from_m': round(float(a)), 'to_m': round(float(min(a + 50, length))),
                              'offset_median_m': round(float(np.median(side[m] * dist[m])), 2),
                              'offset_max_m': round(float(dist[m].max()), 2)})
    report = {
        'source_route': str(args.route), 'written': str(out), 'points': len(dense), 'step_m': args.step_m,
        'length_m': round(length, 1), 'mapping_route_length_m': round(float(mapping_s[-1]), 1),
        'covers_mapping_s_m': [round(float(mapping_s[seg[0]]), 1), round(float(mapping_s[seg[-1]]), 1)],
        'fit_onto': str(args.fit_to) if args.fit_to else 'mapping route',
        'fit_onto_mapping_route': {'rotation_deg': round(math.degrees(fit.x[0]), 4), 'shift_east_m': round(fit.x[1], 3),
                                   'shift_north_m': round(fit.x[2], 3), 'points_used': int(use.sum())},
        'distance_to_fit_target_m': {
            'plain_conversion_median': round(float(np.median(plain)), 2), 'plain_conversion_p95': round(float(np.percentile(plain, 95)), 2),
            'after_fit_median': round(float(np.median(fitted)), 2), 'after_fit_p95': round(float(np.percentile(fitted, 95)), 2)},
        'offset_by_stretch': stretches, 'sensor_yaw_offset_deg': round(math.degrees(yaw_offset), 3),
        'note': 'offset + = left of the mapping route; z and the sensor yaw offset are taken from the mapping drive; the '
                'GPS antenna lever arm is not modelled (the fit absorbs its average)',
    }
    out.with_suffix('.json').write_text(json.dumps(report, indent=1) + '\n')
    print(f'wrote {out} ({len(dense)} points, {length:.0f} m; mapping route {mapping_s[-1]:.0f} m)')
    print(f"fit: rotation {report['fit_onto_mapping_route']['rotation_deg']:+.3f} deg, shift "
          f"({fit.x[1]:+.2f} E, {fit.x[2]:+.2f} N) m onto {report["fit_onto"]}; distance to it median/p95: plain conversion "
          f"{np.median(plain):.2f}/{np.percentile(plain, 95):.2f} m, after the fit {np.median(fitted):.2f}/{np.percentile(fitted, 95):.2f} m")
    for st in stretches:
        if abs(st['offset_median_m']) >= 0.5 or st['offset_max_m'] >= 1.0:
            print(f"  {st['from_m']:4d}-{st['to_m']:4d} m: {st['offset_median_m']:+.2f} m from the mapping route (max {st['offset_max_m']:.2f})")


if __name__ == '__main__':
    main()
