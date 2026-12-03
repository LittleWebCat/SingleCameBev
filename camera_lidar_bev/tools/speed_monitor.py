#!/usr/bin/env python3
"""Live speed monitor for DBW drives: real speed, the bridge's command, the planner's speed and the limit of this zone.

One window, last --history-s seconds, all in mph:
  red     real (measured) speed (localization, the planner's rear-axle fit)
  blue    GPS speed (Septentrio Doppler, /sensing/gnss/velocity; tools/septentrio_gps.py must be running)
  green   planner speed the bridge uses (its planned speed at the command's effect time) -- else the plan's speed in 1 s
  yellow  speed the DBW bridge SENDS to the board (bridge_status last_output), engaged or not: stops show as 0
  magenta speed limit here: the planner cap and this stretch's speed zone (MAP/speed_zones.json); dashed: cap only
  shaded background: the bridge is ACTUATED (hardware, not dry run) and ENGAGED (ready, commanding);
  dark red background: stop latched.
Top line: now values, mode, zone, bridge state; under the chart: how far the car lags the command while engaged.
Second section, steering-WHEEL degrees (+ = right as the bridge sends it):
  yellow  steering the bridge SENDS (last_output deg)
  red     measured wheel angle from the board (0x741 telemetry)
  cyan    the board's own setpoint (dashed)
  green   the tracker's request, steering_rad converted with the bridge's steer_ratio / steer_sign (--hardware-config)
Logs every update to data/speed_monitor_<UTC>.csv (time, route position, measured / commanded / planner /
tracker / limit / zone / GPS speeds, mode, bridge state, engaged). Read-only: subscribes to
/camera_lidar_bev/planner/state, /bev_dbw/bridge_status, /camera_lidar_bev/path_tracking/status and
/sensing/gnss/velocity; commands nothing. q or Esc quits.

  source /opt/ros/jazzy/setup.bash && source install/setup.bash
  /usr/bin/python3 tools/speed_monitor.py [--history-s 60] [--no-window]
"""
import argparse
from collections import deque
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np
import rclpy
from std_msgs.msg import String

ROOT = Path(__file__).resolve().parents[1]
MPH = 2.2369363
WHITE, GREEN, YELLOW, RED, GREY, CYAN = (235, 235, 235), (90, 220, 90), (0, 215, 255), (60, 60, 255), (90, 90, 90), (255, 220, 0)
MAGENTA = (255, 90, 255)
BLUE = (255, 140, 40)
GPS_TOPIC = '/sensing/gnss/velocity'
BRIDGE_HW = Path('/home/agxthor/SingleCameraBev_bridge/bev_bridge/hardware.json')
STEER = {'ratio': 14.7, 'sign': -1}   # overwritten from the bridge's hardware.json at start
FIELDS = ['wall_time', 'route_s_m', 'measured_mph', 'commanded_mph', 'planner_mph', 'tracker_mph', 'limit_mph',
          'zone_mph', 'cap_mph', 'gps_mph', 'gps_sats', 'steer_cmd_deg', 'steer_meas_deg', 'steer_fw_deg', 'steer_req_deg', 'bridge_mode', 'bridge_pedal', 'mode', 'bridge_state', 'actuated', 'engaged', 'stop_latched']


def put(img, text, org, scale=.55, colour=WHITE, thick=1):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thick, cv2.LINE_AA)


def mph(v):
    return None if v is None or not isinstance(v, (int, float)) or not math.isfinite(v) else v*MPH


def sample(latest, now):
    """One row from the newest planner / bridge / tracker messages (None where a source is missing or stale)."""
    plan, bridge, tracker = (latest.get(k) if now-latest.get(k+'_at', -1e9) < 1. else None for k in ('plan', 'bridge', 'tracker'))
    row = dict(wall_time=round(now, 3))
    if plan:
        meas = plan.get('measured') or {}
        row['measured_mph'] = mph(max(0., meas.get('vx', 0.))) if meas else None
        row['route_s_m'] = plan.get('route_s')
        row['mode'] = plan.get('mode')
        v = (plan.get('plan') or {}).get('v') or []
        row['planner_mph'] = mph(v[min(10, len(v)-1)]) if v else None   # the plan's speed in 1 s
        row['cap_mph'] = mph(plan.get('max_speed'))
        row['zone_mph'] = mph(plan.get('zone_limit'))
        row['limit_mph'] = mph(plan.get('speed_limit', plan.get('max_speed')))
    if tracker:
        row['tracker_mph'] = mph(tracker.get('target_speed_mps'))
        rad = tracker.get('steering_rad')
        if isinstance(rad, (int, float)) and math.isfinite(rad):
            row['steer_req_deg'] = STEER['sign']*math.degrees(rad)*STEER['ratio']
    gps = latest.get('gps') if now-latest.get('gps_at', -1e9) < 1. else None
    if gps and gps.get('valid') is True:   # Doppler ground speed; invalid epochs (no fix, DNU values) are left out
        row['gps_mph'] = mph(gps.get('speed_mps'))
        row['gps_sats'] = gps.get('satellites_used')
    if bridge:
        out = bridge.get('last_output') or {}
        row['actuated'] = bridge.get('dry_run') is False
        row['engaged'] = bool(bridge.get('ready')) and not bridge.get('stop_latched')
        row['stop_latched'] = bool(bridge.get('stop_latched'))
        row['bridge_state'] = bridge.get('state')
        if out:
            row['commanded_mph'] = out.get('speed_mph')   # what actually went out on the serial line
            row['bridge_mode'] = out.get('mode')
            row['bridge_pedal'] = out.get('pedal')
            row['steer_cmd_deg'] = out.get('deg')
        tel = bridge.get('telemetry') or {}
        row['steer_meas_deg'] = tel.get('meas_deg')
        row['steer_fw_deg'] = tel.get('fw_setpoint_deg')
        if row['engaged']:
            planner = bridge.get('planner') or {}
            if planner.get('speed_mph') is not None:
                row['planner_mph'] = planner['speed_mph']   # what the bridge used: the plan at the effect time
    return row


def background(img, rows, X, top, bottom):
    for r0, r1 in zip(rows, rows[1:]):  # engaged / latched background
        if r0.get('stop_latched'):
            cv2.rectangle(img, (X(r0['wall_time']), top), (X(r1['wall_time'])+1, bottom), (30, 25, 70), -1)
        elif r0.get('engaged') and r0.get('actuated'):
            cv2.rectangle(img, (X(r0['wall_time']), top), (X(r1['wall_time'])+1, bottom), (55, 45, 25), -1)
        elif r0.get('engaged'):  # dry run
            cv2.rectangle(img, (X(r0['wall_time']), top), (X(r1['wall_time'])+1, bottom), (40, 40, 40), -1)


def plot(img, rows, X, Y, key, colour, thick=2, dashed=False):
    pts = [(X(r['wall_time']), Y(r[key])) for r in rows if isinstance(r.get(key), (int, float))]
    for k, (a, b) in enumerate(zip(pts, pts[1:])):
        if b[0]-a[0] > 40:
            continue  # gap in the data
        if dashed and k % 2:
            continue
        cv2.line(img, a, b, colour, thick, cv2.LINE_AA)


def draw(rows, history_s, width=1300, height=900):
    img = np.full((height, width, 3), 22, np.uint8)
    left, right = 60, width-20
    top, bottom = 70, 520                  # speed section
    stop_, sbottom = 615, height-60        # steering section
    if not rows:
        put(img, 'waiting for /camera_lidar_bev/planner/state ...', (left, height//2), .8)
        return img
    now = rows[-1]['wall_time']
    X = lambda t: int(left+(right-left)*(1-(now-t)/history_s))

    # ---- speed (mph)
    vmax = max([25.]+[r.get(k) or 0 for r in rows for k in ('measured_mph', 'commanded_mph', 'planner_mph', 'limit_mph', 'gps_mph')])
    vmax = 5*math.ceil(vmax/5)
    Y = lambda v: int(bottom-(bottom-top)*min(max(v, 0), vmax)/vmax)
    background(img, rows, X, top, bottom)
    for v in range(0, int(vmax)+1, 5):
        cv2.line(img, (left, Y(v)), (right, Y(v)), (45, 45, 45), 1)
        put(img, f'{v}', (15, Y(v)+5), .45, GREY)
    for s in range(0, int(history_s)+1, 10):
        put(img, f'-{s}s', (X(now-s)-15, bottom+20), .4, GREY)
    plot(img, rows, X, Y, 'cap_mph', MAGENTA, 1, dashed=True)
    plot(img, rows, X, Y, 'limit_mph', MAGENTA, 2)
    plot(img, rows, X, Y, 'commanded_mph', YELLOW, 2)
    plot(img, rows, X, Y, 'planner_mph', GREEN, 2)
    plot(img, rows, X, Y, 'measured_mph', RED, 3)
    plot(img, rows, X, Y, 'gps_mph', BLUE, 2)
    r = rows[-1]
    f = lambda v: '  -  ' if v is None else f'{v:5.1f}'
    state = ('STOP LATCHED' if r.get('stop_latched') else
             ('ENGAGED (actuated)' if r.get('actuated') else 'engaged (dry run)') if r.get('engaged') else
             str(r.get('bridge_state') or 'no bridge'))
    put(img, f"real {f(r.get('measured_mph'))}  gps {f(r.get('gps_mph'))}   planner {f(r.get('planner_mph'))}   bridge sends {f(r.get('commanded_mph'))}"
             f"   limit {f(r.get('limit_mph'))}   (zone {f(r.get('zone_mph'))}, cap {f(r.get('cap_mph'))})  mph", (left, 28), .62)
    s = r.get('route_s_m')
    pedal = r.get('bridge_pedal') if r.get('bridge_mode') == 1 else None
    put(img, f"mode {r.get('mode') or '-'}{'' if pedal is None else f'   pedal {pedal:+.2f}'}   route {'-' if s is None else f'{s:.0f} m'}   bridge: {state}", (left, 55), .55,
        RED if r.get('stop_latched') else CYAN if r.get('engaged') else GREY)
    eng = [x for x in rows if x.get('engaged') and x.get('measured_mph') is not None and x.get('commanded_mph') is not None]
    if eng:
        lag = sorted(x['commanded_mph']-x['measured_mph'] for x in eng)
        put(img, f'engaged: command - real median {lag[len(lag)//2]:+.1f}, max {lag[-1]:+.1f} mph', (left, bottom+48), .5, GREY)
    for k, (name, colour) in enumerate((('real (lidar)', RED), ('gps', BLUE), ('planner', GREEN), ('bridge sends', YELLOW),
                                        ('limit (zone/cap)', MAGENTA))):
        put(img, name, (right-660+k*125, bottom+48), .5, colour)

    # ---- steering (steering-wheel deg)
    keys = ('steer_cmd_deg', 'steer_meas_deg', 'steer_fw_deg', 'steer_req_deg')
    amax = max([90.]+[abs(r[k]) for r in rows for k in keys if isinstance(r.get(k), (int, float))])
    amax = 45*math.ceil(amax/45)
    YS = lambda d: int((stop_+sbottom)/2-(sbottom-stop_)/2*min(max(d, -amax), amax)/amax)
    background(img, rows, X, stop_, sbottom)
    step = 45 if amax <= 180 else 90
    for d in range(-int(amax), int(amax)+1, step):
        cv2.line(img, (left, YS(d)), (right, YS(d)), (70, 70, 70) if d == 0 else (45, 45, 45), 1)
        put(img, f'{d:+d}' if d else '0', (8, YS(d)+5), .42, GREY)
    for s in range(0, int(history_s)+1, 10):
        put(img, f'-{s}s', (X(now-s)-15, sbottom+20), .4, GREY)
    plot(img, rows, X, YS, 'steer_req_deg', GREEN, 2)
    plot(img, rows, X, YS, 'steer_fw_deg', CYAN, 1, dashed=True)
    plot(img, rows, X, YS, 'steer_cmd_deg', YELLOW, 2)
    plot(img, rows, X, YS, 'steer_meas_deg', RED, 3)
    g = lambda v: '  -  ' if not isinstance(v, (int, float)) else f'{v:+6.1f}'
    err = (r['steer_cmd_deg']-r['steer_meas_deg'] if isinstance(r.get('steer_cmd_deg'), (int, float))
           and isinstance(r.get('steer_meas_deg'), (int, float)) else None)
    put(img, f"steering wheel deg:  bridge sends {g(r.get('steer_cmd_deg'))}   measured {g(r.get('steer_meas_deg'))}"
             f"   board setpoint {g(r.get('steer_fw_deg'))}   tracker {g(r.get('steer_req_deg'))}   sends - measured {g(err)}",
        (left, stop_-15), .55)
    for k, (name, colour) in enumerate((('measured', RED), ('bridge sends', YELLOW), ('board setpoint', CYAN),
                                        (f"tracker (x{STEER['ratio']:g})", GREEN))):
        put(img, name, (right-600+k*150, height-15), .5, colour)
    return img


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--history-s', type=float, default=60.)
    parser.add_argument('--rate', type=float, default=10., help='updates (and CSV rows) per second')
    parser.add_argument('--no-window', action='store_true', help='log the CSV only')
    parser.add_argument('--out', type=Path, help='default: data/speed_monitor_<UTC>.csv')
    parser.add_argument('--hardware-config', type=Path, default=BRIDGE_HW,
                        help="the bridge's hardware.json, for steer_ratio / steer_sign (tracker request in wheel deg)")
    args = parser.parse_args()
    try:
        hw = json.loads(args.hardware_config.read_text())
        STEER.update(ratio=float(hw['steer_ratio']), sign=int(hw['steer_sign']))
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f'steering ratio/sign not read from {args.hardware_config} ({error}); using {STEER}')
    out = args.out or ROOT/'data'/f"speed_monitor_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    rclpy.init()
    node = rclpy.create_node('speed_monitor')
    latest = {}

    def keep(key):
        def cb(m):
            try:
                latest[key], latest[key+'_at'] = json.loads(m.data), time.time()
            except ValueError:
                pass
        return cb
    node.create_subscription(String, '/camera_lidar_bev/planner/state', keep('plan'), 5)
    node.create_subscription(String, '/bev_dbw/bridge_status', keep('bridge'), 5)
    node.create_subscription(String, '/camera_lidar_bev/path_tracking/status', keep('tracker'), 5)
    node.create_subscription(String, GPS_TOPIC, keep('gps'), 20)
    rows = deque()
    title = 'speed monitor (q quits)'
    node.get_logger().info(f'logging to {out}')
    with out.open('w', newline='') as f:
        table = csv.DictWriter(f, fieldnames=FIELDS, extrasaction='ignore')
        table.writeheader()
        next_t = time.time()
        try:
            while rclpy.ok():
                rclpy.spin_once(node, timeout_sec=.01)
                now = time.time()
                if now < next_t:
                    continue
                next_t = now+1/args.rate
                if latest.get('plan') is not None:
                    row = sample(latest, now)
                    rows.append(row)
                    table.writerow({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()})
                    while rows and now-rows[0]['wall_time'] > args.history_s:
                        rows.popleft()
                if not args.no_window:
                    cv2.imshow(title, draw(list(rows), args.history_s))
                    if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
                        break
        except KeyboardInterrupt:
            pass
        finally:
            cv2.destroyAllWindows()
            node.destroy_node()
            rclpy.try_shutdown()
    print(f'logged {out}')


if __name__ == '__main__':
    main()
