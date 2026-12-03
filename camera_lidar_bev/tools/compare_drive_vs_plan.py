#!/usr/bin/env python3
"""Compare your manual driving with what the planner wanted, on a recorded drive (ROS-free; numpy + matplotlib).

Run the stack in shadow mode (bash tools/run_bev_3d.sh, without --dbw: every plan starts from your measured speed),
drive a loop yourself, stop it, then:

  /usr/bin/python3 tools/compare_drive_vs_plan.py [data/drive_<UTC>]     # default: the newest recording

From data/drive_<UTC>/drive.csv (one row per planning cycle, ~18 Hz) it compares, moment by moment, the planner's
target speed 1 s ahead (plan_v_1s) with the speed you actually had 1 s later, and summarises by place:
  * speed: where you were faster / slower than the planner (> 2 mph), by planner mode (cruise, curve, turn, zone,
    stop line, follow), and the median difference;
  * stop signs: where you started braking (distance to the stop point), peak braking, time to stop, where you
    stopped; against the planner approaching the same stop by itself (shadow plans start from your speed, so their
    braking says how hard it would brake taking over there, not how it would approach);
  * turns (route radius under 30 m): your lowest and entry speed against the planner's speed there;
  * following: your time gap to the car ahead against the planner's desired gap (4 m + 1.8 s);
  * comfort: your acceleration / braking / jerk against the planner's planned acceleration.
Writes compare.png (speed profile, difference, acceleration along the route, per loop) and compare.json into the
drive folder, and prints the summary. Speeds in mph, accelerations in m/s^2, distances in m.
"""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from planner_core import MPH as MPS_PER_MPH, PlannerConfig, RoutePlanner, allowed_speed, load_speed_zones, load_stops
from route_geometry import Route

ROOT = Path(__file__).resolve().parents[1]
MPH = 2.2369363
TURN_KAPPA = 1.0 / 30.0
COLOURS = {'cruise': '#7fbf7f', 'curve': '#b0b0b0', 'zone': '#5dade2', 'stop_line': '#e05050',
           'stopped_at_stop_line': '#a01010', 'traffic_light': '#f39c12', 'yield_left_turn': '#ff9f1c', 'yield_cross_traffic': '#ff9f1c',
           'follow': '#9467bd', 'pass_by': '#17becf', 'yield': '#ff9f1c', 'route_end': '#444444', 'off_route': '#dddddd'}


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return math.nan


def load(drive):
    rows = list(csv.DictReader((drive / 'drive.csv').open()))
    cols = {k: np.array([num(r.get(k)) for r in rows]) for k in (
        'stamp_s', 'route_s_m', 'vx_mps', 'ax_mps2', 'plan_v_1s_mps', 'plan_v_3s_mps', 'plan_ax_now_mps2',
        'route_curvature_per_m', 'speed_limit_mps', 'stop_id', 'stop_distance_m', 'lead_gap_m', 'lead_speed_mps',
        'desired_gap_m')}
    cols['mode'] = np.array([r.get('plan_mode') or '' for r in rows])
    cols['stop_state'] = np.array([r.get('stop_state') or '' for r in rows])
    cols['lead_class'] = np.array([r.get('lead_class') or '' for r in rows])
    cols['t'] = cols['stamp_s'] - cols['stamp_s'][0]
    cols['vx_mps'] = np.maximum(cols['vx_mps'], 0.0)  # localization noise when stopped
    return cols


def planner_allowed(c, drive, cap_mph=None):
    """Speed the CURRENT planner settings allow where you were (cap, curves, turns, your zones), m/s."""
    meta = json.loads((drive / 'metadata.json').read_text()) if (drive / 'metadata.json').exists() else {}
    map_dir = ROOT / (meta.get('map') or 'maps/local_gps_recording_002')
    cfg = PlannerConfig()
    cfg.max_speed_mps = (cap_mph * MPS_PER_MPH if cap_mph else
                         float(meta.get('parameters', {}).get('max_speed_mps') or cfg.max_speed_mps))
    route = Route(map_dir / 'gps_alignment/trajectory_enu.csv')
    s = c['route_s_m']
    ok = np.isfinite(s)
    out = np.full(len(s), np.nan)
    zones = load_speed_zones(map_dir / 'speed_zones.json', route.length)
    if ok.any():
        out[ok] = allowed_speed(route, cfg, s[ok], zones)
    return out, cfg, route, zones, map_dir


def planner_stops(route, cfg, zones, map_dir, dt=0.05):
    """How the planner approaches each stop sign driving by itself (not from your speed, as in shadow mode): from
    150 m out at the speed it allows there, closed loop with a 0.3 s acceleration lag. {stop id: braking from (m to
    the stop point where the planned braking > 0.3 m/s^2 that lasts to the stop began), peak braking in it, seconds
    from there to standstill}."""
    out = {}
    for st0 in load_stops(route, map_dir, cfg):
        st = dict(st0)
        pl = RoutePlanner(route, [st], cfg, zones=zones)
        s = max(st['stop_s'] - 150.0, 0.0)
        v, a, t = float(allowed_speed(route, cfg, [s], zones)[0]), 0.0, 0.0
        start, t_start, peak = None, None, 0.0
        while t < 120.0 and st['stop_s'] - s > -3.0:
            pl.update_stops(s, v, t)
            if st['state'] != 'armed':
                break
            a_cmd = float(pl.plan(s, 0.0, v, None)['ax'][0])
            if a_cmd < -0.3 or v < 0.3:  # the final braking: continuous down to the stop (not curves on the way)
                if start is None:
                    start, t_start, peak = st['stop_s'] - s, t, 0.0
                peak = max(peak, -a_cmd)
            else:
                start, t_start = None, None
            a += (a_cmd - a) * dt / 0.3
            v = max(0.0, v + a * dt)
            s += v * dt
            t += dt
        out[st['id']] = {'braking_from_m': round(start, 1) if start is not None else None,
                         'peak_braking_mps2': round(peak, 2),
                         'seconds_to_stop': round(t - t_start, 1) if t_start is not None else None}
    return out


def laps(s):
    """Indices where a new loop starts (route position jumps back by more than half the loop)."""
    starts = [0]
    ok = np.isfinite(s)
    last = None
    for i in range(len(s)):
        if not ok[i]:
            continue
        if last is not None and s[i] < s[last] - 400:
            starts.append(i)
        last = i
    return starts + [len(s)]


def segments(mask):
    """[(i0, i1)] of contiguous True runs."""
    idx = np.nonzero(mask)[0]
    if not len(idx):
        return []
    breaks = np.nonzero(np.diff(idx) > 1)[0]
    return list(zip(np.r_[idx[0], idx[breaks + 1]], np.r_[idx[breaks], idx[-1]]))


def analyse(c, own_stops=None):
    t, v = c['t'], c['vx_mps']
    allow = c['allowed']
    later = np.interp(t + 1.0, t, np.nan_to_num(v))  # your speed 1 s later
    valid = np.isfinite(c['plan_v_1s_mps']) & np.isfinite(v) & (t + 1.0 <= t[-1])
    diff = (c['plan_v_1s_mps'] - later) * MPH  # planner minus you, mph: + planner faster, - you faster
    out = {'rows': int(len(t)), 'minutes': round(float(t[-1]) / 60, 1)}
    d = diff[valid]
    out['speed'] = {'median_abs_diff_mph': round(float(np.median(np.abs(d))), 2) if len(d) else None,
                    'you_faster_by_2mph_pct': round(float(np.mean(d < -2) * 100), 1) if len(d) else None,
                    'planner_faster_by_2mph_pct': round(float(np.mean(d > 2) * 100), 1) if len(d) else None,
                    'by_mode': {}}
    free = np.isfinite(allow) & np.isin(c['mode'], ('cruise', 'curve', 'zone')) & (v > 0.5)
    if free.any():  # where only the road limits the planner: your speed vs the speed it allows there
        dd = (allow[free] - v[free]) * MPH
        out['speed']['allowed_vs_you'] = {'median_mph': round(float(np.median(dd)), 2),
                                          'you_above_by_2mph_pct': round(float(np.mean(dd < -2) * 100), 1),
                                          'you_below_by_2mph_pct': round(float(np.mean(dd > 2) * 100), 1)}
    for mode in sorted(set(c['mode'][valid])):
        m = valid & (c['mode'] == mode)
        if m.sum() >= 18:
            dm = diff[m]
            out['speed']['by_mode'][mode] = {'seconds': round(float(m.sum()) / 18, 0),
                                             'median_diff_mph': round(float(np.median(dm)), 2),
                                             'you_faster_pct': round(float(np.mean(dm < -2) * 100), 0),
                                             'planner_faster_pct': round(float(np.mean(dm > 2) * 100), 0)}
    # stop signs: each approach to a stop id
    stops = []
    sd, sid = c['stop_distance_m'], c['stop_id']
    for a, b in segments(np.isfinite(sd) & (sd < 60) & (sd > -5)):
        if b - a < 18:
            continue
        seg = slice(a, b + 1)
        dist, vs, ax, mode, pax = sd[seg], v[seg], c['ax_mps2'][seg], c['mode'][seg], c['plan_ax_now_mps2'][seg]
        near = (dist < 6) & (dist > -4)
        stop_i = np.nonzero(near & (vs < 0.3))[0]
        brake = np.nonzero((ax < -0.3) & (dist > 0))[0]
        you_brake = float(dist[brake[0]]) if len(brake) else None
        you_secs = (round(float(c['t'][seg][stop_i[0]] - c['t'][seg][brake[0]]), 1)
                    if len(brake) and len(stop_i) and stop_i[0] > brake[0] else None)
        stop_id = int(sid[seg][0]) if np.isfinite(sid[seg][0]) else None
        own = (own_stops or {}).get(stop_id, {})
        stops.append({'stop_id': stop_id,
                      'route_s_m': round(float(np.nanmedian(c['route_s_m'][seg][np.argmin(np.abs(dist))])), 0),
                      'you_stopped': bool(len(stop_i)),
                      'you_min_speed_mph': round(float(np.nanmin(vs[near])) * MPH, 1) if near.any() else None,
                      'you_stopped_m_before_line': round(float(dist[stop_i[0]]), 1) if len(stop_i) else None,
                      'you_braking_from_m': round(you_brake, 1) if you_brake is not None else None,
                      'you_peak_braking_mps2': round(float(-np.nanmin(ax)), 2),
                      'you_seconds_braking_to_stop': you_secs,
                      'planner_braking_from_m': own.get('braking_from_m'),
                      'planner_peak_braking_mps2': own.get('peak_braking_mps2'),
                      'planner_seconds_braking_to_stop': own.get('seconds_to_stop'),
                      'shadow_peak_braking_from_your_speed_mps2': round(float(-np.nanmin(pax)), 2)})
    out['stop_signs'] = stops
    # turns: contiguous stretches of tight route curvature
    turns = []
    kap = np.abs(c['route_curvature_per_m'])
    for a, b in segments(np.isfinite(kap) & (kap > TURN_KAPPA)):
        if b - a < 9:
            continue
        seg = slice(a, b + 1)
        entry = v[max(a - 36, 0):a + 1]  # ~2 s before
        if float(np.nanmax(v[seg])) < 0.5:
            continue  # standing (the loop start)
        turns.append({'route_s_m': round(float(np.nanmedian(c['route_s_m'][seg])), 0),
                      'radius_m': round(1.0 / float(np.nanmax(kap[seg])), 1),
                      'you_entry_mph': round(float(np.nanmax(entry)) * MPH, 1) if np.isfinite(entry).any() else None,
                      'you_min_mph': round(float(np.nanmin(v[seg])) * MPH, 1),
                      'you_max_mph': round(float(np.nanmax(v[seg])) * MPH, 1),
                      'planner_allows_mph': round(float(np.nanmin(allow[seg])) * MPH, 1)})
    out['turns'] = turns
    # following
    lead = np.isfinite(c['lead_gap_m']) & (v > 1.0)
    if lead.sum() >= 18:
        gap_s = c['lead_gap_m'][lead] / v[lead]
        want_s = c['desired_gap_m'][lead] / v[lead]
        out['following'] = {'seconds': round(float(lead.sum()) / 18, 0),
                            'your_time_gap_s_median': round(float(np.median(gap_s)), 2),
                            'planner_time_gap_s_median': round(float(np.median(want_s)), 2),
                            'closer_than_planner_pct': round(float(np.mean(gap_s < want_s) * 100), 0)}
    else:
        out['following'] = None
    # comfort
    ax, pax = c['ax_mps2'], c['plan_ax_now_mps2']
    okax = np.isfinite(ax)
    jerk = np.diff(ax[okax]) / np.maximum(np.diff(t[okax]), 1e-3)
    pj = np.diff(np.nan_to_num(pax)) / np.maximum(np.diff(t), 1e-3)
    out['comfort'] = {'you_max_accel_mps2': round(float(np.nanpercentile(ax, 99)), 2),
                      'you_max_braking_mps2': round(float(-np.nanpercentile(ax, 1)), 2),
                      'you_jerk_rms_mps3': round(float(np.sqrt(np.mean(jerk ** 2))), 2) if len(jerk) else None,
                      'planner_max_accel_mps2': round(float(np.nanpercentile(pax, 99)), 2),
                      'planner_max_braking_mps2': round(float(-np.nanpercentile(pax, 1)), 2),
                      'planner_jerk_rms_mps3': round(float(np.sqrt(np.mean(pj ** 2))), 2)}
    return out, diff, valid, later


def plot(c, diff, valid, later, out, path, title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    bounds = laps(c['route_s_m'])
    n = len(bounds) - 1
    fig, axes = plt.subplots(3, 1, figsize=(15, 9.5), sharex=True, gridspec_kw={'height_ratios': [3, 1.6, 1.6]})
    s = c['route_s_m']
    kap = np.abs(c['route_curvature_per_m'])
    for a_, b_ in segments(np.isfinite(kap) & (kap > TURN_KAPPA)):
        for ax_ in axes:
            ax_.axvspan(np.nanmin(s[a_:b_ + 1]), np.nanmax(s[a_:b_ + 1]), color='#f2e6c9', alpha=0.6, lw=0)
    for st in out['stop_signs']:
        for ax_ in axes:
            ax_.axvline(st['route_s_m'], color='#d92d20', ls='--', lw=1)
        axes[0].text(st['route_s_m'] + 3, 0.5, 'stop sign', color='#d92d20', fontsize=8, rotation=90)
    for k in range(n):
        seg = slice(bounds[k], bounds[k + 1])
        alpha = 1.0 if k == n - 1 else 0.45
        lab = '' if n == 1 else f' (loop {k + 1})'
        sk = s[seg]
        axes[0].plot(sk, c['vx_mps'][seg] * MPH, color='#222222', lw=1.8, alpha=alpha, label='you' + lab)
        # the planner's target for 1 s later, drawn where you were 1 s later
        s_later = np.interp(c['t'][seg] + 1.0, c['t'], np.nan_to_num(s))
        s_later = np.where(np.abs(s_later - np.nan_to_num(sk)) > 50, np.nan, s_later)  # not across the loop wrap
        axes[0].plot(s_later, c['plan_v_1s_mps'][seg] * MPH, color='#2b7bd9', lw=1.4, alpha=alpha,
                     label='planner target (1 s ahead)' + lab)
        axes[0].plot(sk, c['allowed'][seg] * MPH, color='#2b7bd9', lw=1.0, ls='--', alpha=alpha,
                     label='planner allows here (cap, curves, turns, zones)' if k == n - 1 else None)
        dk = np.where(valid[seg], diff[seg], np.nan)
        axes[1].fill_between(sk, 0, np.where(dk > 0, dk, 0), color='#2b7bd9', alpha=0.5 * alpha, lw=0)
        axes[1].fill_between(sk, 0, np.where(dk < 0, dk, 0), color='#d9822b', alpha=0.5 * alpha, lw=0)
        axes[2].plot(sk, c['ax_mps2'][seg], color='#222222', lw=1.2, alpha=alpha, label='you' if k == n - 1 else None)
        axes[2].plot(sk, c['plan_ax_now_mps2'][seg], color='#2b7bd9', lw=1.0, alpha=alpha,
                     label='planner (planned now)' if k == n - 1 else None)
        modes = c['mode'][seg]
        for mode, col in COLOURS.items():
            m = modes == mode
            if m.any():
                axes[0].scatter(sk[m], np.full(m.sum(), -0.8), s=4, marker='s', color=col,
                                label=mode if k == n - 1 else None)
    axes[0].set_ylabel('speed (mph)')
    axes[0].set_ylim(-1.5, max(12.0, float(np.nanmax(c['vx_mps'] * MPH)) + 1))
    axes[0].legend(loc='upper right', fontsize=7, ncol=4, markerscale=2)
    axes[0].set_title(title)
    axes[1].axhline(0, color='#888888', lw=0.8)
    axes[1].set_ylabel('planner − you (mph)')
    axes[1].text(0.005, 0.92, 'blue: planner wanted faster   orange: you were faster', transform=axes[1].transAxes,
                 fontsize=8, va='top')
    axes[1].set_ylim(-8, 8)
    axes[2].axhline(0, color='#888888', lw=0.8)
    axes[2].set_ylabel('acceleration (m/s²)')
    axes[2].set_ylim(-3.5, 2.5)
    axes[2].legend(loc='upper right', fontsize=8)
    axes[2].set_xlabel('distance along the route (m)   (shaded: turns, radius < 30 m)')
    fig.tight_layout()
    fig.savefig(path, dpi=105)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('drive', nargs='?', type=Path, help='data/drive_<UTC> (default: the newest)')
    parser.add_argument('--cap-mph', type=float, help="planner cap for the 'allows' line (default: the drive's)")
    args = parser.parse_args()
    drive = args.drive or sorted((ROOT / 'data').glob('drive_*'))[-1]
    c = load(drive)
    c['allowed'], cfg, route, zones, map_dir = planner_allowed(c, drive, args.cap_mph)
    cap = cfg.max_speed_mps
    out, diff, valid, later = analyse(c, planner_stops(route, cfg, zones, map_dir))
    out['drive'] = drive.name
    out['planner_cap_mph'] = round(cap * MPH, 1)
    out['shadow_mode'] = 'plan starts from your measured speed (run without --dbw)'
    (drive / 'compare.json').write_text(json.dumps(out, indent=1) + '\n')
    plot(c, diff, valid, later, out, drive / 'compare.png', f'{drive.name}: you vs the planner (shadow mode)')
    sp = out['speed']
    print(f"{drive.name}: {out['minutes']} min, planner cap {out['planner_cap_mph']} mph")
    if 'allowed_vs_you' in sp:
        a = sp['allowed_vs_you']
        print(f"road speed (cruise / curves / turns / zones): you above what the planner allows by > 2 mph "
              f"{a['you_above_by_2mph_pct']} % of the time, below by > 2 mph {a['you_below_by_2mph_pct']} %")
    print(f"speed: median |planner - you| {sp['median_abs_diff_mph']} mph; you faster by > 2 mph {sp['you_faster_by_2mph_pct']} % "
          f"of the time, planner faster by > 2 mph {sp['planner_faster_by_2mph_pct']} %")
    for mode, m in sp['by_mode'].items():
        print(f"  {mode:22s} {m['seconds']:5.0f} s  median planner - you {m['median_diff_mph']:+5.1f} mph   "
              f"you faster {m['you_faster_pct']:3.0f} %   planner faster {m['planner_faster_pct']:3.0f} %")
    for st in out['stop_signs']:
        print(f"stop sign at {st['route_s_m']:.0f} m: you {'stopped' if st['you_stopped'] else 'did NOT stop'} "
              f"(min {st['you_min_speed_mph']} mph, {st['you_stopped_m_before_line']} m before the line), braking from "
              f"{st['you_braking_from_m']} m peak {st['you_peak_braking_mps2']} m/s^2 in {st['you_seconds_braking_to_stop']} s"
              f" | planner (driving itself) from {st['planner_braking_from_m']} m peak "
              f"{st['planner_peak_braking_mps2']} m/s^2 in {st['planner_seconds_braking_to_stop']} s")
    for tn in out['turns']:
        print(f"turn at {tn['route_s_m']:.0f} m (radius {tn['radius_m']} m): you {tn['you_entry_mph']} mph in, "
              f"{tn['you_min_mph']}-{tn['you_max_mph']} mph through | planner allows {tn['planner_allows_mph']} mph")
    if out['following']:
        f = out['following']
        print(f"following ({f['seconds']:.0f} s): your time gap {f['your_time_gap_s_median']} s, planner "
              f"{f['planner_time_gap_s_median']} s; closer than the planner {f['closer_than_planner_pct']:.0f} % of the time")
    cm = out['comfort']
    print(f"comfort: you accel {cm['you_max_accel_mps2']} / brake {cm['you_max_braking_mps2']} m/s^2, jerk rms "
          f"{cm['you_jerk_rms_mps3']} | planner accel {cm['planner_max_accel_mps2']} / brake {cm['planner_max_braking_mps2']}, "
          f"jerk rms {cm['planner_jerk_rms_mps3']}")
    print(f"wrote {drive / 'compare.png'} and compare.json")


if __name__ == '__main__':
    main()
