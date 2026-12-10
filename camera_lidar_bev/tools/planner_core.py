"""Route planner decisions without ROS: stop lines, traffic lights, front vehicle, speed plan (numpy only).

Shared by tools/route_planner.py (live, shadow mode) and tools/simulate_planner.py (closed loop with simulated
traffic), so what is tested in simulation is what runs on the car. Positions are enu metres; route positions are
the LiDAR (MAP/gps_alignment/trajectory_enu.csv), so the front bumper is lidar_to_front_m ahead of s.
"""
from dataclasses import dataclass, fields
import json
import math
from pathlib import Path

import numpy as np

from prediction_models import GROUPS, MIN_SPEED, Tracker


@dataclass
class PlannerConfig:
    max_speed_mps: float = 4.4704
    max_accel_mps2: float = 1.0
    comfort_decel_mps2: float = 1.5
    max_decel_mps2: float = 4.0  # hardest planned braking
    lateral_accel_mps2: float = 1.0  # curve speed sqrt(a / curvature); 1.5 until 2026-11-27 (turns felt too fast)
    # Turns (radius under turn_radius_m): sideways acceleration rising to turn_lateral_accel_mps2 at half that radius,
    # so the speed still falls as the turn tightens: 8.4 mph at 9.4 m, 10 mph at 13 m, 12 mph at 29 m. The flat
    # 2.0 m/s (4.5 mph) turn speed was far below the driver's 9-16 mph (1.5-1.8 m/s^2 median; compare_drive_vs_plan
    # 2026-11-29); turn_speed_mps > 0 still caps every turn at that speed.
    turn_lateral_accel_mps2: float = 1.5
    turn_speed_mps: float = 0.0
    turn_radius_m: float = 30.0
    # Smoothness (2026-11-27; tools/simulate_planner.py free_drive: 2,184 acceleration flips > 0.5 m/s^2 before)
    speed_lookahead_s: float = 1.0  # speed up / hold towards the allowed speed over this time (was one 0.1 s step)
    jerk_mps3: float = 1.0  # comfort changes of acceleration; urgent braking (beyond comfort, or for the car ahead) is not limited
    # start braking for a lower speed ahead once it needs this much, then hold about that. 0.3 until 2026-11-29: a stop
    # from 15 mph took 19 s from 57 m out; the driver brakes from 18-48 m and stops in about 8 s (compare_drive_vs_plan)
    brake_start_decel_mps2: float = 0.5
    # the last part of a stop at most this firm; above brake_start_decel_mps2 (the code keeps it so), else a plan riding
    # the final curve falls behind it and brakes hard. 0.5 until 2026-11-29 (driver ends stops at 1.0-1.5 m/s^2)
    final_decel_mps2: float = 0.8
    curve_back_m: float = 4.0  # keep a curve's speed until this far behind the LiDAR (the rear of the car) has left it
    # Left turns across oncoming traffic (load_left_turns): wait before the first crossing until the opposite lanes are
    # clear, on green and on yellow alike; never stop once the front of the car is past the waiting point.
    left_turn_gap_s: float = 5.0  # an oncoming vehicle reaching the crossing within this is too close to turn in front of
    left_turn_margin_m: float = 2.0  # waiting point: front bumper this far before the first crossing
    left_turn_clear_s: float = 1.0  # once waiting, the oncoming lanes must stay clear this long before turning
    left_turn_extra_s: float = 2.0  # gap margin on top of the time this car needs to clear the far crossing
    # time to clear (2026-11-29): from a standstill, accelerating at max_accel_mps2 to the turn's speed, after
    # left_turn_start_s (jerk-limited start + latency); was a flat 2 m/s + 1.5 s: 12 s 10 m before the crossing
    # (it waited for a truck 42 m away that was stopping), now 9.5 s there and 6.6 s at the waiting point
    left_turn_start_s: float = 1.0
    # an oncoming vehicle within 50 m braking (>= left_turn_brake_mps2 over the last 1-1.5 s, and >= 1 m/s slower) hard
    # enough to stop at least left_turn_stop_margin_m before the crossing does not block: it is stopping / giving way
    left_turn_brake_mps2: float = 0.5
    left_turn_stop_margin_m: float = 5.0
    # Stop signs where the car waits for cross traffic from both sides before it goes (the T-junction after stop sign 0,
    # route 122 m: turning left onto the main road, 2026-12-02). After the full stop the car stays at the line while a
    # vehicle on any lane of the next intersection that does not go its own way (main road from the left and from the
    # right, cars turning in) is in / next to its crossing or reaches it within the time the car needs to clear the
    # intersection from a standstill (left_turn_gap_s, left_turn_extra_s); it goes once they have been clear for
    # left_turn_clear_s. Traffic seen only after it went stops it at the left-turn waiting point before the first crossing
    # (the last safe place); past that it is committed. Replaces the left-turn wait at that intersection.
    # 2026-12-10: lanes that MERGE into the car's path (main road from the right when turning left onto it) count, not
    # only lanes that cross it. While waiting the plan holds 0 m/s where the car stopped (no creeping up to the line).
    # Only the first T (stop sign 0); stop sign 40 (the T at route ~752 m) is a plain stop-and-go, operator's choice.
    stop_yield_stops: tuple = (0,)
    stop_yield_merge_m: float = 1.5  # a cross-traffic lane this close to the route counts as reaching the car's path
    # Pass around small objects that do not move (cones; the detector often calls them 'person'), instead of stopping.
    # Only with the HD map's kerbs known (road_room), the object still >= nudge_still_s and never seen moving, the car's
    # side >= nudge_clearance_m from it, inside the kerbs, no oncoming vehicle when moving left, at <= nudge_speed_mps;
    # otherwise the planner stops for it as before. The path tracker follows the offset (/planner/nudge).
    nudge_enabled: bool = False  # OFF until the path tracker follows /planner/nudge (2026-11-29: work in progress)
    nudge_max_size_m: float = 1.0  # footprint of a passable object (person / cone boxes are ~0.65 m)
    nudge_still_s: float = 2.0
    nudge_still_speed_mps: float = 0.3
    nudge_clearance_m: float = 1.0  # car side to the object's edge
    nudge_max_offset_m: float = 1.8  # sideways from the route
    nudge_speed_mps: float = 2.0  # 4.5 mph past it
    nudge_ramp_m: float = 10.0  # move over / back within this distance
    nudge_curb_margin_m: float = 0.3  # car side to the kerb / road edge
    ego_half_width_m: float = 0.9  # LEAF 1.79 m
    nudge_unknown_room_m: float = 2.0  # where the HD map has no kerb: assume this much room (allows <= 0.8 m over)
    time_gap_s: float = 1.8
    standstill_gap_m: float = 4.0  # bumper to bumper when stopped
    stop_margin_m: float = 0.5  # front bumper stops this far before the line
    stop_dwell_s: float = 2.0
    corridor_half_width_m: float = 1.6  # lane half-width checked for objects
    min_detection_score: float = 0.4
    horizon_s: float = 8.0
    lidar_to_front_m: float = 2.35
    emergency_decel_mps2: float = 6.5  # allowed only when max_decel cannot stop before the object ahead
    # Still small objects in the path (cones, barriers, bikes, people standing still: within still_small_moved_m of
    # where first seen and slower than still_small_speed_mps) are braked for at most this hard, never with max_decel or
    # the emergency braking: seen early the car eases to a stop, seen too late for that it does not stop (the operator's
    # e-stop covers a real one). 2026-12-02 drives, route 660-730 m: false 'person' / cone boxes 0.1-0.5 m beside the
    # car's side between it and parked cars braked the plan at 4-6.5 m/s^2 from 6-9 mph. Anything moving, vehicles and
    # crossing / cut-in objects keep full braking. 0 turns this off.
    still_small_max_decel_mps2: float = 1.5
    still_small_speed_mps: float = 1.0
    still_small_moved_m: float = 1.0
    # Oncoming vehicles passing beside the path are not obstacles: moving towards the car along the road faster than
    # oncoming_min_mps, not heading for the path, inner edge >= oncoming_margin_m beyond the car's side. 2026-12-02
    # drive, narrow street at route 644-684 m: oncoming buses, trucks and cars 2.4-2.8 m left of the route (0.6 m beyond
    # the car's side) counted as stopped objects in the corridor and braked the plan at 6.5 m/s^2. Head-on in the car's
    # own path, or turning across it: still an obstacle. oncoming_min_mps = 0 turns this off.
    oncoming_min_mps: float = 1.0
    oncoming_margin_m: float = 0.1  # boxes of big vehicles close by are ~0.3-0.6 m too wide (a bus 3.2 m): 0.3 kept them
    track_objects: bool = True  # tracker-based lead and crossing checks (False: the first version, raw detections)
    conflict_horizon_s: float = 4.0  # predicted paths of moving objects checked this far for entering the lane
    conflict_persist_s: float = 0.4  # pedestrians / cyclists: the predicted entry must hold this long (vehicles 0.1 s)
    yellow_max_decel_mps2: float = 3.0  # on yellow: stop if this braking is enough, else go through (latched per yellow)
    # A red straight after a green (no yellow seen) must be seen this long before it counts, and is then treated like a
    # yellow: stopped for only if that takes at most yellow_max_decel. A real light shows yellow first, so the jump is a
    # missed yellow or a false red (2026-11-30 fourth drive, signal 1: one of its two heads read red for ~1 s from a
    # box twice the light's size, the other stayed green; the plan braked at 4 m/s^2 from 20 mph on a green).
    sudden_red_confirm_s: float = 1.0
    unknown_light: str = 'stop'  # a signal not seen recently: 'go' (map only) or 'stop' (treat as red within light_zone_m)
    light_zone_m: float = 30.0  # 'stop' policy: an unknown signal closer than this is a stop target
    # A light still applies after the stop point if the car crossed it while the light said stop (an overshoot: the
    # 2026-11-30 drive stopped 1.2 m past it at signal 3 and the plan drove on), up to this far past the stop point;
    # a car that crossed while allowed to go (green, yellow too late to stop) is committed and never stopped in it.
    light_overshoot_m: float = 5.0
    # ... but only for a slow crossing (a stop that ran a little long). Faster means driving through: committed, never
    # braked in the intersection (2026-11-30 second drive: lights 1 and 2 unseen, crossed on green at 13 and 17 mph).
    light_overshoot_max_mps: float = 2.0
    light_hold_s: float = 2.0  # keep the last accepted colour this long without new observations
    light_green_carry_m: float = 10.0  # a green accepted in the last light_green_carry_s is kept closer than this when
    light_green_carry_s: float = 8.0  #   the light is out of view (unknown), instead of the unknown_light policy
    # Clutter the driver drives through (compare_drive_vs_plan 2026-11-29, three loops, route 420-440 / 660-740 m):
    # small objects (people, bikes, cones, barriers) whose box floats above the road (tree canopy over the lane: box
    # bottom ~0.65 m up; people and cars stand at ~0) and still ones on fixed structure of the prior map at the edge.
    lidar_height_m: float = 1.9  # LiDAR above the road (car boxes start 1.9 m below the mapping trajectory)
    float_max_m: float = 0.5  # small objects whose box bottom is higher than this above the road are not obstacles
    # Still small objects beside the path (inner edge >= edge_margin_m beyond the car's side, not moving towards it in
    # the last edge_hold_s) are passed, not stopped for: ignored on fixed structure of the prior map (fixture_filter),
    # or on roadside clutter learned from your drives (tools/learn_roadside_clutter.py), else passed: bikes, cones and
    # barriers at edge_pass_base_mps + edge_pass_gain * (clearance - edge_margin_m), 8.7 mph at 0.47 m, 16 mph at 0.9 m;
    # people at edge_pass_person_mps (0 = stopped for). 2.0 (4.5 mph) since 2026-11-30, the operator's choice after
    # simulation (edge_ped_steps_out, 100 episodes each): a person stepping out was hit 0 times when stopping, 2 at
    # 2.2 mph, 6 at 4.5 mph, 11 at 10 mph; people standing still were passed 75 % of the time instead of 30 %.
    fixture_filter: bool = True
    edge_margin_m: float = 0.3
    edge_pass_base_mps: float = 2.5
    edge_pass_gain_per_s: float = 8.0
    edge_pass_person_mps: float = 2.0
    edge_still_mps: float = 0.5  # still: slower than this (or, once still, slower than 2x this and not approaching)
    edge_toward_mps: float = 0.4  # moving towards the path faster than this: an obstacle again, for edge_hold_s
    edge_hold_s: float = 1.0
    # Still VEHICLES beside the path (parked cars, a stopped truck at the kerb; 2026-11-30 drive: a parked car 0.58 m
    # beyond the car's side at 647 m was a stop for the plan, the driver passed it) are passed too, with a door's room:
    # inner edge >= edge_vehicle_margin_m beyond the car's side, at base + gain * (clearance - margin), at most max
    # (5.5 mph at 0.58 m, 8 mph from ~0.97 m). Moving, or heading for the path within edge_hold_s: an obstacle.
    # edge_pass_vehicle_max_mps = 0 turns it off.
    edge_vehicle_margin_m: float = 0.5
    edge_pass_vehicle_base_mps: float = 2.2
    edge_pass_vehicle_gain_per_s: float = 3.0
    edge_pass_vehicle_max_mps: float = 3.6

    @classmethod
    def from_args(cls, args):
        return cls(**{f.name: f.type(getattr(args, f.name)) if f.type in (int, float, bool) else getattr(args, f.name)
                      for f in fields(cls) if hasattr(args, f.name)})


def mapping_to_route(mapping, route):
    """Arc length on the mapping drive's route (what stop lines and speed zones are stored against) -> arc length on
    another route of the same loop (tools/import_gps_route.py): every point of `route` is placed on `mapping`, and the
    inverse is interpolated. Positions before / after the part both share clamp to the route's ends."""
    old_s = np.empty(len(route.s))
    prev = None
    for i, (x, y, h) in enumerate(zip(route.x, route.y, route.heading)):
        hit = mapping.project(x, y, h, s_prev=prev, max_dist=10.0, ahead_m=60.0) if prev is not None else None
        hit = hit or mapping.project(x, y, h, max_dist=10.0)
        old_s[i] = hit[0] if hit else (old_s[i - 1] if i else 0.0)
        prev = old_s[i]
    old_s = np.maximum.accumulate(old_s)
    return lambda s_mapping: np.interp(s_mapping, old_s, route.s)


def load_stops(route, map_dir, cfg, to_route=None):
    """Kept stop signs with an estimated stop line (MAP/landmarks/landmarks_reviewed.json). The lines are stored as rows
    of the mapping drive's route; to_route (mapping_to_route) moves them onto a different route."""
    reviewed = map_dir / 'landmarks/landmarks_reviewed.json'
    stops = []
    for l in json.loads(reviewed.read_text())['landmarks'] if reviewed.exists() else []:
        if l.get('keep') and l['type'] == 'stop_sign' and l.get('stop_line_estimated'):
            if to_route is None:
                line_s = float(route.raw_s[l['stop_line_estimated']['route_index']])
            else:
                line_s = float(to_route(to_route.mapping.raw_s[l['stop_line_estimated']['route_index']]))
            # Route positions are the LiDAR; stop with the front bumper stop_margin before the line.
            stops.append({'id': l['id'], 'line_s': line_s, 'stop_s': line_s - cfg.lidar_to_front_m - cfg.stop_margin_m,
                          'state': 'armed', 'stopped_since': None})
    return stops


def inside(xy, poly):
    """Points in a polygon (even-odd ray casting)."""
    x, y = xy[:, 0][:, None], xy[:, 1][:, None]
    x0, y0, x1, y1 = poly[:, 0], poly[:, 1], np.roll(poly[:, 0], -1), np.roll(poly[:, 1], -1)
    cond = (y0 > y) != (y1 > y)
    xi = x0 + (y - y0) * (x1 - x0) / np.where(y1 == y0, 1e-12, y1 - y0)
    return (cond & (x < xi)).sum(axis=1) % 2 == 1


def lane_turn(points):
    """'left' / 'straight' / 'right' for an intersection lane (heading change start -> end)."""
    p = np.asarray(points, float)[:, :2]
    k = min(3, len(p) - 1)
    h0 = math.atan2(*(p[k] - p[0])[::-1])
    h1 = math.atan2(*(p[-1] - p[-1 - k])[::-1])
    d = math.degrees((h1 - h0 + math.pi) % (2 * math.pi) - math.pi)
    return 'left' if d > 30 else 'right' if d < -30 else 'straight'


def approach_lanes(layers, intersection_id):
    """HD-map lanes that lead into an intersection: {lane id: {'end', 'heading', 'turns', 'width'}}."""
    lanes = {e['id']: e for e in layers.get('lane_centerline', [])}
    out = {}
    for e in lanes.values():
        if e.get('is_intersection') or e.get('lane_type', 'VEHICLE') != 'VEHICLE':
            continue
        succ = [lanes[k] for k in e.get('successors') or [] if k in lanes and lanes[k].get('intersection_id') == intersection_id]
        if not succ:
            continue
        p = np.asarray(e['points'], float)[:, :2]
        q = p[max(0, len(p) - 4)]
        out[e['id']] = {'end': p[-1], 'heading': math.atan2(p[-1, 1] - q[1], p[-1, 0] - q[0]),
                        'turns': sorted({lane_turn(x['points']) for x in succ}), 'width': float(e.get('width_m') or 3.5)}
    return out


def assign_light_lanes(layers, lights, max_lateral_m=4.5, max_ahead_m=60.0):
    """Which lane each traffic light controls: of the lanes leading into the light's intersection (nearest HD-map
    intersection within 30 m), the one the light is ahead of (0-60 m past the lane's end) with the smallest sideways
    offset, at most max_lateral_m (a head over the lane, or a side-mounted one next to it).
    Returns {light id: {'intersection', 'lane', 'lateral_m', 'ahead_m', 'turns'}}; 'lane' None when none fits."""
    inters = layers.get('intersection', [])
    out = {}
    for l in lights:
        p = np.array(l['position_enu_m'][:2], float)
        inter = min(inters, key=lambda e: np.linalg.norm(np.mean(np.array(e['points'])[:, :2], 0) - p), default=None)
        if inter is None or np.linalg.norm(np.mean(np.array(inter['points'])[:, :2], 0) - p) >= 30.0:
            continue
        best = None
        for lid, ln in approach_lanes(layers, inter['id']).items():
            d = p - ln['end']
            c, sn = math.cos(ln['heading']), math.sin(ln['heading'])
            ahead, lateral = float(d @ (c, sn)), float(-d[0] * sn + d[1] * c)
            if 0.0 < ahead <= max_ahead_m and abs(lateral) <= max_lateral_m and (best is None or abs(lateral) < abs(best[1])):
                best = (lid, lateral, ahead, ln['turns'])
        out[l['id']] = {'intersection': int(inter['id']), 'lane': None if best is None else int(best[0]),
                        'lateral_m': None if best is None else round(best[1], 2), 'ahead_m': None if best is None else round(best[2], 1),
                        'turns': [] if best is None else best[3]}
    return out


def load_signals(route, map_dir, cfg):
    """Signals on the route, one per signalized intersection the route enters: the kept traffic lights
    (MAP/landmarks/landmarks_reviewed.json) of the nearest HD-map intersection (MAP/hdmap/hdmap3d_enu.json) that
    control the lane the route uses into it (assign_light_lanes: each light belongs to one approach lane). If no light
    is matched to the route's lane, all the intersection's lights are used ('lane_lights' False). The line is the HD
    stop line the route crosses just before entering the intersection, else 1 m before the route enters it."""
    reviewed, hd_path = map_dir / 'landmarks/landmarks_reviewed.json', map_dir / 'hdmap/hdmap3d_enu.json'
    if not reviewed.exists() or not hd_path.exists():
        return []
    lights = [l for l in json.loads(reviewed.read_text())['landmarks'] if l.get('keep') and l['type'] == 'traffic_light']
    layers = json.loads(hd_path.read_text())['layers']
    stop_lines = {e['id']: e for e in layers.get('stop_line', [])}
    inters = {e['id']: e for e in layers.get('intersection', [])}
    assigned = assign_light_lanes(layers, lights)
    xy = np.c_[route.x, route.y]
    groups = {}
    for l in lights:
        if l['id'] in assigned:
            groups.setdefault(assigned[l['id']]['intersection'], []).append(l)
    signals = []
    for iid, ls in sorted(groups.items()):
        inter = inters[iid]
        ins = inside(xy, np.array(inter['points'])[:, :2])
        s_light = min(float(route.s[np.argmin(np.hypot(route.x - l['position_enu_m'][0], route.y - l['position_enu_m'][1]))]) for l in ls)
        starts = [i for i in range(1, len(ins)) if ins[i] and not ins[i - 1]]
        starts = [i for i in starts if route.s[i] <= s_light + 5.0]
        if not starts:
            continue
        i_entry = max(starts)  # the last entry before the lights (they face the approach)
        entry = float(route.s[i_entry])
        line_s = entry - 1.0
        for sid in inter.get('stop_line_ids', []):
            if sid not in stop_lines:
                continue
            a, b = (np.array(q[:2]) for q in (stop_lines[sid]['points'][0], stop_lines[sid]['points'][-1]))
            side = (xy[:, 0] - a[0]) * (b[1] - a[1]) - (xy[:, 1] - a[1]) * (b[0] - a[0])
            for i in np.nonzero((side[:-1] > 0) != (side[1:] > 0))[0]:
                u = ((xy[i] - a) @ (b - a)) / max((b - a) @ (b - a), 1e-9)
                if -0.15 <= u <= 1.15 and entry - 6.0 <= route.s[i] <= entry + 1.0:
                    line_s = float(route.s[i])
        # the lane the route uses into the intersection: the approach lane ending nearest the route's entry
        lanes = approach_lanes(layers, iid)
        route_lane = min(lanes, key=lambda k: np.linalg.norm(lanes[k]['end'] - xy[i_entry]), default=None)
        if route_lane is not None and np.linalg.norm(lanes[route_lane]['end'] - xy[i_entry]) > 6.0:
            route_lane = None
        mine = [l for l in ls if route_lane is not None and assigned[l['id']]['lane'] == route_lane]
        use = mine or ls
        signals.append({'id': int(iid), 'lane': route_lane, 'lane_turns': lanes[route_lane]['turns'] if route_lane is not None else [],
                        'lane_lights': bool(mine), 'lights': [l['id'] for l in use],
                        'other_lights': [l['id'] for l in ls if l not in use], 'line_s': line_s,
                        'light_xy': np.mean([l['position_enu_m'][:2] for l in use], axis=0),
                        'stop_s': line_s - cfg.lidar_to_front_m - cfg.stop_margin_m})
    return signals


MPH = 0.44704  # m/s


def load_speed_zones(path, route_length=None, to_route=None):
    """Speed limits you set per stretch of route (tools/speed_zones.py): MAP/speed_zones.json with
    {"zones": [{"from_m", "to_m", "max_mph", "note"}]}; from / to are arc length along the mapped route (the planner's s,
    LiDAR positions). Returns [(from_m, to_m, max_mps)]; a missing file means no zones. Bad entries raise ValueError.
    to_route (mapping_to_route) moves the zones onto a different route; zones that fall outside it are dropped."""
    if not path or not Path(path).exists():
        return []
    doc = json.loads(Path(path).read_text())
    zones = []
    for z in doc.get('zones', []):
        a, b, mph = float(z['from_m']), float(z['to_m']), float(z['max_mph'])
        if not (math.isfinite(a) and math.isfinite(b) and math.isfinite(mph)) or b <= a or a < 0 or not 0 <= mph <= 40:
            raise ValueError(f'bad speed zone {z}')
        if to_route is not None:
            a, b = float(to_route(a)), float(to_route(b))
            if b - a < 0.5:
                continue
        elif route_length is not None and a > route_length:
            raise ValueError(f'speed zone starts past the route end ({route_length:.0f} m): {z}')
        zones.append((a, b, mph * MPH))
    return zones


def zone_limit(zones, s):
    """Lowest zone speed (m/s) at each arc length in s; inf outside every zone."""
    s = np.asarray(s, float)
    out = np.full(s.shape, np.inf)
    for a, b, v in zones:
        out = np.where((s >= a) & (s <= b), np.minimum(out, v), out)
    return out


def lane_chain(lanes, lane_id, back_m=80.0, ahead_m=30.0):
    """Polyline of an HD-map lane with its predecessors (back_m before it) and successors (ahead_m after it)."""
    pts = lambda k: np.array(lanes[k]['points'], float)[:, :2]
    length = lambda xy: float(np.sum(np.linalg.norm(np.diff(xy, axis=0), axis=1)))
    chain, before, k = pts(lane_id), 0.0, lane_id
    while before < back_m and lanes[k].get('predecessors'):
        k = lanes[k]['predecessors'][0]
        chain = np.vstack([pts(k)[:-1], chain])
        before += length(pts(k))
    after, k = 0.0, lane_id
    while after < ahead_m and lanes[k].get('successors'):
        k = lanes[k]['successors'][0]
        chain = np.vstack([chain, pts(k)[1:]])
        after += length(pts(k))
    if before < back_m and len(chain) > 3:  # the map's lane links stop short: extend straight back along the approach
        u = chain[0] - chain[3]
        u = u / max(float(np.linalg.norm(u)), 1e-9)
        extra = np.arange(back_m - before, 0.0, -2.0)[:, None] * u + chain[0]
        chain = np.vstack([extra, chain])
    return chain


def route_crossing(route, s_from, s_to, path):
    """(route s, distance along path) where the polyline path crosses the route between s_from and s_to, or None."""
    ss = np.arange(max(s_from, 0.0), min(s_to, route.length), 0.5)
    if len(ss) < 2:
        return None
    rx, ry, _, _, _ = route.at(ss)
    cum = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    for i in range(len(ss) - 1):
        p1, p2 = np.array([rx[i], ry[i]]), np.array([rx[i + 1], ry[i + 1]])
        for j in range(len(path) - 1):
            q1, q2 = path[j], path[j + 1]
            den = (p2[0] - p1[0]) * (q2[1] - q1[1]) - (p2[1] - p1[1]) * (q2[0] - q1[0])
            if abs(den) < 1e-9:
                continue
            u = ((q1[0] - p1[0]) * (q2[1] - q1[1]) - (q1[1] - p1[1]) * (q2[0] - q1[0])) / den
            w = ((q1[0] - p1[0]) * (p2[1] - p1[1]) - (q1[1] - p1[1]) * (p2[0] - p1[0])) / den
            if 0 <= u <= 1 and 0 <= w <= 1:
                return float(ss[i] + u * 0.5), float(cum[j] + w * np.linalg.norm(q2 - q1))
    return None


def route_merge(route, s_from, s_to, path, tol):
    """(route s, distance along path) where the polyline path first comes within tol of the route between s_from and
    s_to (a lane merging into the car's path, which never crosses it), or None."""
    ss = np.arange(max(s_from, 0.0), min(s_to, route.length), 0.5)
    if len(ss) < 2:
        return None
    rx, ry, _, _, _ = route.at(ss)
    cum = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    fine = np.arange(0.0, cum[-1], 0.25)
    px, py = np.interp(fine, cum, path[:, 0]), np.interp(fine, cum, path[:, 1])
    d = np.hypot(px[:, None] - rx[None, :], py[:, None] - ry[None, :])
    near = np.nonzero(d.min(axis=1) < tol)[0]
    if not len(near):
        return None
    j = int(near[0])
    return float(ss[int(np.argmin(d[j]))]), float(fine[j])


def load_left_turns(route, map_dir, cfg, to_route=None):
    """Left turns of the route across oncoming lanes, from the aligned HD map (MAP/hdmap/hdmap3d_enu.json): for each
    intersection where the route turns left, the oncoming lanes (starting within 45 degrees of opposite to the
    approach) whose chain crosses the route there, with the crossing (route s, distance along the lane chain), and the
    waiting point (front bumper left_turn_margin_m before the first crossing). to_route: as for load_stops, when the
    route is not the mapping drive's (the stop-yield stop lines are stored against the mapping drive)."""
    hd_path = map_dir / 'hdmap/hdmap3d_enu.json'
    if not hd_path.exists():
        return []
    layers = json.loads(hd_path.read_text())['layers']
    lanes = {e['id']: e for e in layers.get('lane_centerline', [])}
    xy = np.c_[route.x, route.y]
    wrap = lambda a: (a + math.pi) % (2 * math.pi) - math.pi
    yield_stops = [st for st in load_stops(route, map_dir, cfg, to_route) if st['id'] in tuple(cfg.stop_yield_stops or ())]
    turns = []
    for inter in layers.get('intersection', []):
        ins = inside(xy, np.array(inter['points'])[:, :2])
        idx = np.nonzero(ins)[0]
        if not len(idx):
            continue
        for run in np.split(idx, np.nonzero(np.diff(idx) > 1)[0] + 1):
            i0, i1 = run[0], run[-1]
            h_in, h_out = route.heading[max(i0 - 20, 0)], route.heading[min(i1 + 20, len(route.s) - 1)]
            # a stop sign listed in stop_yield_stops just before this intersection: wait there for all cross traffic
            stop = next((st for st in yield_stops if route.s[i0] - 15.0 <= st['stop_s'] <= route.s[i0] + 2.0), None)
            if stop is None and wrap(h_out - h_in) < math.radians(30):
                continue  # not a left turn
            crossings = []
            for lid in inter.get('lane_ids', []):
                if lid not in lanes or len(lanes[lid]['points']) < 4:
                    continue
                pts = np.array(lanes[lid]['points'], float)[:, :2]
                h0 = math.atan2(*(pts[3] - pts[0])[::-1])
                if abs(wrap(h0 - h_in)) < math.radians(135 if stop is None else 45):
                    continue  # not oncoming (stop yield: not going the car's own way)
                path = lane_chain(lanes, lid)
                cp = route_crossing(route, route.s[i0] - 5, route.s[i1] + 5, path)
                if cp is None and stop is not None:  # cross traffic merging into the car's path (from the right)
                    cp = route_merge(route, route.s[i0] - 5, route.s[i1] + 20, path, cfg.stop_yield_merge_m)
                if cp is not None:
                    cum = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
                    crossings.append({'lane': lid, 's_c': cp[0], 'd_c': cp[1], 'path': path, 'cum': cum})
            if crossings:
                first = min(c['s_c'] for c in crossings)
                turns.append({'id': int(inter['id']), 'entry_s': float(route.s[i0]), 'crossings': crossings,
                              'wait_s': (stop['stop_s'] if stop is not None else
                                         first - cfg.lidar_to_front_m - cfg.left_turn_margin_m),
                              # stop yield: the last place to stop if traffic shows up after the car went (the
                              # left-turn waiting point, before the first crossing); committed past it
                              'inner_wait_s': first - cfg.lidar_to_front_m - cfg.left_turn_margin_m,
                              'kind': 'stop' if stop is not None else 'left_turn',
                              'stop_id': stop['id'] if stop is not None else None,
                              'state': 'clear', 'reason': None})
    return turns


NUDGE_CLASSES = ('person', 'traffic_cone')
SMALL_CLASSES = ('person', 'bicycle', 'motorcycle', 'traffic_cone', 'barrier')  # clutter filters apply to these


def load_fixtures(route, map_dir, cfg=None, cell=0.25, reach=6.0, min_points=3):
    """Fixed structure near the route: cells of `cell` m with >= min_points prior-map points 0.3-2.0 m above the road
    within reach m of the route (poles, posts, walls), plus the roadside clutter learned from drives
    (MAP/roadside_clutter.json, tools/learn_roadside_clutter.py; 0.5 m around each). ({(i, j)}, cell) or None.
    A pedestrian on the sidewalk is in neither; a pole or bin the detector calls 'person' is."""
    cfg = cfg or PlannerConfig()
    occ = set()
    clutter = map_dir / 'roadside_clutter.json'
    if clutter.exists():
        n = int(math.ceil(0.5 / cell))
        for c in json.loads(clutter.read_text()).get('spots', []):
            cx, cy = int(math.floor(c['x'] / cell)), int(math.floor(c['y'] / cell))
            occ |= {(cx + i, cy + j) for i in range(-n, n + 1) for j in range(-n, n + 1)}
    pcd = map_dir / 'gps_alignment/pointcloud_map_enu.pcd'
    if not pcd.exists():
        return (occ, cell) if occ else None
    from review_landmarks import read_pcd_xyz  # lazily: only the live planner and replays need the map points
    from scipy.spatial import cKDTree
    xyz = read_pcd_xyz(pcd)
    grid = np.arange(0.0, route.length, 0.5)
    rx, ry, rz, _, _ = route.at(grid)
    dist, idx = cKDTree(np.c_[rx, ry]).query(xyz[:, :2], distance_upper_bound=reach)
    near = np.isfinite(dist)
    road = rz[np.minimum(idx, len(grid) - 1)] - cfg.lidar_height_m
    m = near & (xyz[:, 2] > road + 0.3) & (xyz[:, 2] < road + 2.0)
    keys, counts = np.unique(np.floor(xyz[m, :2] / cell).astype(np.int64), axis=0, return_counts=True)
    return occ | set(map(tuple, keys[counts >= min_points].tolist())), cell


def load_road_room(route, map_dir, step=1.0, reach=6.0):
    """Room (m) from the route to the nearest kerb or road edge on its left and right, every step metres, from the HD
    map's curb / parking_edge layers: (s grid, left, right); inf where none is within reach. None without an HD map."""
    hd_path = map_dir / 'hdmap/hdmap3d_enu.json'
    if not hd_path.exists():
        return None
    layers = json.loads(hd_path.read_text())['layers']
    segs = []
    for name in ('curb', 'parking_edge'):
        for e in layers.get(name, []):
            p = np.array(e['points'], float)[:, :2]
            if len(p) >= 2:
                segs.append(np.c_[p[:-1], p[1:]])
    if not segs:
        return None
    seg = np.vstack(segs)  # (n, 4): x1 y1 x2 y2
    grid = np.arange(0.0, route.length, step)
    x, y, _, h, _ = route.at(grid)
    left, right = np.full(len(grid), np.inf), np.full(len(grid), np.inf)
    for i in range(len(grid)):
        nx, ny = -math.sin(h[i]), math.cos(h[i])
        near = (np.abs(seg[:, 0] - x[i]) < reach + 1) & (np.abs(seg[:, 1] - y[i]) < reach + 1)
        if not near.any():
            continue
        q = seg[near]
        # normal line p(t) = (x, y) + t (nx, ny), t in [-reach, reach], against each segment
        dx, dy = q[:, 2] - q[:, 0], q[:, 3] - q[:, 1]
        den = nx * dy - ny * dx
        ok = np.abs(den) > 1e-9
        rx, ry = q[:, 0] - x[i], q[:, 1] - y[i]
        t = np.where(ok, (rx * dy - ry * dx) / np.where(ok, den, 1), np.nan)
        u = np.where(ok, (rx * ny - ry * nx) / np.where(ok, den, 1), np.nan)
        hit = ok & (u >= 0) & (u <= 1) & (np.abs(t) <= reach)
        if hit.any():
            tl, tr_ = t[hit & (t > 0)], t[hit & (t < 0)]
            if len(tl):
                left[i] = float(tl.min())
            if len(tr_):
                right[i] = float(-tr_.max())
    return grid, left, right


def road_speed(cfg, kap):
    """Speed (m/s) the road's curvature allows: cap, sqrt(lateral accel / curvature), firmer in turns (see
    turn_lateral_accel_mps2), and turn_speed_mps when set."""
    k = np.maximum(np.abs(np.asarray(kap, float)), 1e-4)
    radius = 1.0 / k
    frac = np.clip((cfg.turn_radius_m - radius) / (0.5 * cfg.turn_radius_m), 0.0, 1.0)
    a_lat = cfg.lateral_accel_mps2 + frac * max(cfg.turn_lateral_accel_mps2 - cfg.lateral_accel_mps2, 0.0)
    v = np.minimum(cfg.max_speed_mps, np.sqrt(a_lat / k))
    if cfg.turn_speed_mps > 0:
        v = np.where(radius < cfg.turn_radius_m, np.minimum(v, cfg.turn_speed_mps), v)
    return v


def allowed_speed(route, cfg, s, zones=()):
    """The speed (m/s) the planner allows at route positions s without traffic or stops: cap, curve limit
    sqrt(lateral_accel / curvature), turn speed in tight bends (held until the rear of the car is out, as in plan()),
    and speed zones. For comparing with how a person drives (tools/compare_drive_vs_plan.py)."""
    s = np.asarray(s, float)
    back = int(round(cfg.curve_back_m / 0.5))
    grid = np.arange(max(float(np.nanmin(s)) - cfg.curve_back_m, 0.0), min(float(np.nanmax(s)) + 1.0, route.length), 0.5)
    _, _, _, _, kap = route.at(grid)
    v = road_speed(cfg, kap)
    if back > 0:
        v = np.lib.stride_tricks.sliding_window_view(np.pad(v, (back, 0), mode='edge'), back + 1).min(axis=1)
    if zones:
        v = np.minimum(v, zone_limit(zones, grid))
    return np.interp(s, grid, v)


class RoutePlanner:
    def __init__(self, route, stops, cfg=None, signals=None, zones=None):
        self.route, self.stops, self.cfg = route, stops, cfg or PlannerConfig()
        self.zones = zones or []  # [(from_m, to_m, max_mps)] from load_speed_zones; replace to update live
        self.prev_a = 0.0  # first planned acceleration of the previous plan (jerk limit across cycles)
        self.left_turns = []  # load_left_turns(...); assign to enable the left-turn yield
        self.road_room = None  # load_road_room(...); assign to allow passing around small still objects
        self.nudges = []  # [{'id', 'cls', 's', 'offset'}] being passed this cycle
        self.nudge_side = {}  # track id -> +1 left / -1 right, kept once chosen
        self.signals = signals or []
        for sig in self.signals:
            sig.update(seen=[], state='unknown', accepted_t=None, yellow_go=None, target=False, committed=None,
                       red_since=None, sudden=False)
        self.lead_state = None  # {'t', 's', 'p', 'speed'} of the front object last cycle
        self.lead_soft = False  # the lead is a still small object: braked for gently only (still_small_max_decel_mps2)
        self.tracker = Tracker('cv', confirm_hits=2, max_coast_s=1.0) if self.cfg.track_objects else None
        self.frame_t = None
        self.conflict = None  # last crossing / cut-in object the plan yields to (for display and logs)
        self.fixtures = None  # load_fixtures(...); assign to ignore still clutter on mapped structure at the edge
        self.edge_passes = []  # [{'cls', 's', 'clearance', 'v'}] still objects beside the path, passed slower
        self._road_kd = None

    def update_stops(self, s_ego, v_meas, t):
        """Stop-line state machine (re-armed when far behind the line again)."""
        for st in self.stops:
            to_go = st['stop_s'] - s_ego
            if st['state'] in ('released', 'passed') and to_go > 30:
                st['state'], st['stopped_since'] = 'armed', None
            elif st['state'] in ('armed', 'stopping'):
                if -3.0 < to_go < 2.0 and v_meas < 0.3:
                    st['state'] = 'stopping'
                    st['stopped_since'] = st['stopped_since'] or t
                    if t - st['stopped_since'] >= self.cfg.stop_dwell_s:
                        st['state'] = 'released'
                elif to_go < -3.0:
                    st['state'] = 'passed'  # drove through without the planned stop (logged)
                else:
                    st['stopped_since'] = None

    def observe_light(self, signal_id, colour, t):
        """A traffic-light classification for a signal: 'red', 'yellow', 'green' or None (not seen)."""
        for sig in self.signals:
            if sig['id'] == signal_id and colour is not None:
                sig['seen'].append((t, colour))

    def update_signals(self, s_ego, v_ego, t):
        """Filter the light colours (majority of the last 0.5 s, at least 2 alike; held light_hold_s) and decide which
        signals are stop targets: red; yellow if stopping needs at most yellow_max_decel (decided once per yellow);
        unknown only with unknown_light='stop' within light_zone_m. A signal stops applying once the front bumper is
        past the line (stop point + 1 m) if the car crossed while allowed to go or at light_overshoot_max_mps or more
        ('committed'); if it crept over while the light said stop (an overshoot) it keeps applying up to
        light_overshoot_m past the stop point."""
        cfg = self.cfg
        for sig in self.signals:
            sig['seen'] = [o for o in sig['seen'] if t - o[0] <= 0.5]
            votes = {}
            for _, c in sig['seen']:
                votes[c] = votes.get(c, 0) + 1
            best = max(votes, key=votes.get) if votes else None
            if best != 'red':
                sig['red_since'] = None
            if best is not None and votes[best] >= 2:
                if best == 'red' and sig['state'] == 'green' and cfg.sudden_red_confirm_s > 0:
                    # green -> red with no yellow: keep the green until the red has held sudden_red_confirm_s
                    sig['red_since'] = sig['red_since'] or t
                    if t - sig['red_since'] < cfg.sudden_red_confirm_s:
                        best = None
                        sig['accepted_t'] = t
                    else:
                        sig['sudden'] = True
                elif best != sig['state']:
                    sig['sudden'] = False
                if best is not None:
                    if best != sig['state']:
                        sig['yellow_go'] = None
                    sig['state'], sig['accepted_t'] = best, t
                    sig['last_colour'] = best
            elif sig['accepted_t'] is None or t - sig['accepted_t'] > cfg.light_hold_s:
                sig['state'] = 'unknown'
            to_go = sig['stop_s'] - s_ego
            if to_go > 30.0:
                sig['committed'] = None  # far before it again (next lap): re-armed
            if to_go < -1.0 and sig['committed'] is None:
                # crossed now: on a go, or driving through, is committed; slowly over a stop is an overshoot
                sig['committed'] = not sig['target'] or v_ego >= cfg.light_overshoot_max_mps
            if to_go > 120.0 or (to_go < -1.0 and (sig['committed'] or to_go < -cfg.light_overshoot_m)):
                sig['target'] = False
                continue
            if sig['state'] == 'red' and not sig['sudden']:
                sig['target'] = True
            elif sig['state'] in ('yellow', 'red'):  # a yellow, or a red with no yellow before it (see sudden_red)
                if sig['yellow_go'] is None:
                    sig['yellow_go'] = v_ego * v_ego / (2 * max(to_go, 0.1)) > cfg.yellow_max_decel_mps2 and to_go > -1.0
                sig['target'] = not sig['yellow_go']
            elif sig['state'] == 'unknown':
                # the camera loses an overhead light in the last metres before the line: a green seen there stands
                # (else, with 'stop', the car would brake at the line after a green; 18:59 drive, signal 2)
                recent_green = (sig.get('last_colour') == 'green' and sig['accepted_t'] is not None
                                and t - sig['accepted_t'] <= cfg.light_green_carry_s and to_go < cfg.light_green_carry_m)
                sig['target'] = cfg.unknown_light == 'stop' and to_go < cfg.light_zone_m and not recent_green
            else:
                sig['target'] = False

    def left_turn_clear_time(self, s_from, s_to, v0):
        """Seconds to drive from s_from to s_to (front bumper) starting at v0: left_turn_start_s, then accelerating at
        max_accel_mps2 to the slowest road speed on the way (the turn; at least 2 m/s)."""
        cfg = self.cfg
        dist = max(s_to - s_from, 0.0)
        grid = np.linspace(s_from, max(s_to, s_from + 0.1), 12)
        v_max = max(float(np.min(road_speed(cfg, self.route.at(np.clip(grid - cfg.lidar_to_front_m, 0.0,
                                                                            self.route.length))[4]))), 2.0)
        v0, a = min(max(v0, 0.0), v_max), max(cfg.max_accel_mps2, 0.1)
        d_acc = (v_max * v_max - v0 * v0) / (2 * a)
        if dist <= d_acc:
            t = (math.sqrt(v0 * v0 + 2 * a * dist) - v0) / a
        else:
            t = (v_max - v0) / a + (dist - d_acc) / v_max
        return cfg.left_turn_start_s + t

    def update_left_turns(self, s_ego, now, v_ego=0.0):
        """Yield on a left turn while an oncoming vehicle will reach its crossing within left_turn_gap_s, or is
        stopped in / next to it. Uses the tracked objects (track_objects); committed once the front of the car is past
        the waiting point, so it never stops in the oncoming lane."""
        cfg = self.cfg
        tracks = [] if self.tracker is None else [tr for tr in self.tracker.tracks if tr.hits >= self.tracker.confirm_hits
                                                    and tr.group == 'vehicle']
        ego_len = cfg.lidar_to_front_m + 2.2  # LiDAR to rear bumper about 2.1 m (LEAF 4.48 m)
        for lt in self.left_turns:
            # gap this car needs: from here (at its speed) until its rear is 1 m past the far crossing, plus a margin
            far = max(c['s_c'] for c in lt['crossings'])
            front = s_ego + cfg.lidar_to_front_m
            # from a standstill even when rolling: counting on the current speed decided 'go' late, then the car
            # slowed for the turn and had to yield past the waiting point (simulation, 2026-11-29: 1.35 s gap)
            need = self.left_turn_clear_time(front, far + ego_len + 1.0, 0.0) + cfg.left_turn_extra_s
            gap_s = max(cfg.left_turn_gap_s, need)
            if lt.get('kind') == 'stop':  # at a stop sign: wait at the line after the full stop; committed once past
                # the last place to stop before the first crossing (traffic seen only after the car went stops it there)
                if not (lt['wait_s'] - 60 < s_ego < lt['inner_wait_s'] + 0.5):
                    lt['state'], lt['reason'], lt['hold_s'] = 'clear', None, None
                    continue
            elif not (lt['wait_s'] - 60 < s_ego and front < lt['wait_s'] + cfg.lidar_to_front_m + 0.5):
                lt['state'], lt['reason'], lt['hold_s'] = 'clear', None, None  # far away, or committed / through
                continue
            blocking = None
            for tr in tracks:
                vel = tr.velocity()
                p = tr.position() + vel * max(0.0, now - tr.t)
                speed = float(np.hypot(*vel))
                for c in lt['crossings']:
                    dist = np.hypot(c['path'][:, 0] - p[0], c['path'][:, 1] - p[1])
                    j = int(np.argmin(dist))
                    if dist[j] > 2.5:
                        continue  # not on this lane
                    d = c['cum'][j]
                    if d > c['d_c'] + 7.0:
                        continue  # its rear is past the crossing with a margin
                    seg = c['path'][min(j + 1, len(c['path']) - 1)] - c['path'][max(j - 1, 0)]
                    along = float(vel @ seg) / max(float(np.linalg.norm(seg)), 1e-6)
                    if speed > 1.0 and along < 0.5 * speed:
                        continue  # moving, but not along this lane
                    hist = [h for h in getattr(tr, 'lane_speed', []) if now - h[0] <= 1.5 and h[2] == c['lane']]
                    hist.append((now, along, c['lane']))
                    tr.lane_speed = hist
                    tta = (c['d_c'] - d) / max(along, 0.1)
                    if (along > 0.3 and c['d_c'] - 50.0 < d < c['d_c'] - 3.0 and len(hist) >= 8
                            and hist[-1][0] - hist[0][0] >= 1.0):
                        ht = np.array([h[0] for h in hist]); hv = np.array([h[1] for h in hist])
                        brake = -float(np.polyfit(ht - ht[0], hv, 1)[0])  # m/s^2, from its speed along the lane
                        k = max(len(hv) // 4, 1)
                        drop = float(np.mean(hv[:k]) - np.mean(hv[-k:]))  # really slower now, not velocity noise
                        if brake >= cfg.left_turn_brake_mps2 and drop >= 1.0 and \
                                d + along * along / (2 * brake) < c['d_c'] - cfg.left_turn_stop_margin_m:
                            continue  # braking to stop well before the crossing: giving way
                    if (speed < 1.0 and c['d_c'] - d < 12.0) or tta < gap_s or d > c['d_c'] - 3.0:
                        blocking = (tr.cls, round(max(tta, 0.0), 1), round(c['d_c'] - d, 1))
                        break
                if blocking:
                    break
            if blocking:
                if lt['state'] != 'yield' and lt.get('kind') == 'stop':
                    # where to wait (2026-12-10): at the stop line if the car is still there, else as soon as it can
                    # stop comfortably -- never rolling on to the last safe place while cross traffic passes (on
                    # the 10 Dec drive it crept toward the crossing at 1-2 m/s with a car 1-3 s away)
                    if s_ego <= lt['wait_s'] + 1.0:
                        lt['hold_s'] = lt['wait_s']
                    else:
                        lt['hold_s'] = min(lt['inner_wait_s'],
                                           s_ego + v_ego * v_ego / (2 * max(cfg.comfort_decel_mps2, 0.1)))
                lt['state'], lt['clear_since'] = 'yield', None
                lt['reason'] = (f"{'cross traffic' if lt.get('kind') == 'stop' else 'oncoming'} {blocking[0]} "
                                f"{blocking[2]:.0f} m from the crossing, {blocking[1]:.1f} s")
            elif lt['state'] == 'yield':  # stay until the lanes have been clear for left_turn_clear_s (detections flicker)
                lt['clear_since'] = lt.get('clear_since') or now
                if now - lt['clear_since'] >= cfg.left_turn_clear_s:
                    lt['state'], lt['reason'], lt['hold_s'] = 'clear', None, None
            else:
                lt['state'], lt['reason'], lt['hold_s'] = 'clear', None, None

    def nearest_stop(self, s_ego):
        return min((st for st in self.stops if st['stop_s'] > s_ego - 3.0), key=lambda st: st['stop_s'], default=None)

    def floating(self, x, y, z, cls, height):
        """A small object whose box bottom is above the road by more than float_max_m (tree canopy over the lane)."""
        if height is None or cls not in SMALL_CLASSES or self.cfg.float_max_m <= 0:
            return False
        if self._road_kd is None:
            from scipy.spatial import cKDTree
            grid = np.arange(0.0, self.route.length, 0.5)
            rx, ry, rz, _, _ = self.route.at(grid)
            self._road_kd = (cKDTree(np.c_[rx, ry]), rz - self.cfg.lidar_height_m)
        _, i = self._road_kd[0].query((x, y))
        return z - height / 2 > float(self._road_kd[1][i]) + self.cfg.float_max_m

    def beside_path(self, x, y, cls, lat, width, still):
        """For a still small object with its inner edge >= edge_margin_m beyond the car's side, or a still vehicle
        with edge_vehicle_margin_m: 'fixture' (on fixed structure of the prior map) or its clearance (m, car side to its
        edge); None if it is an obstacle."""
        cfg = self.cfg
        if still and GROUPS.get(cls) == 'vehicle' and cfg.edge_pass_vehicle_max_mps > 0:
            clearance = abs(lat) - width / 2 - cfg.ego_half_width_m
            return clearance if clearance >= cfg.edge_vehicle_margin_m else None
        if not still or cls not in SMALL_CLASSES:
            return None
        person = cls == 'person'
        clearance = abs(lat) - width / 2 - cfg.ego_half_width_m
        if clearance < cfg.edge_margin_m:
            return None  # in or right next to the car's path: an obstacle whatever it is
        if cfg.fixture_filter and self.fixtures:
            occ, cell = self.fixtures
            cx, cy, n = int(math.floor(x / cell)), int(math.floor(y / cell)), int(math.ceil(0.4 / cell))
            if any((cx + i, cy + j) in occ for i in range(-n, n + 1) for j in range(-n, n + 1)):
                return 'fixture'
        return None if person and cfg.edge_pass_person_mps <= 0 else clearance

    def lead_vehicle(self, t, objects, s_ego, now=None, v_ego=0.0):
        """Closest object in the corridor ahead: (gap bumper-to-bumper m, speed along route m/s, class) or None.

        objects: [(x, y, z, length, width, class, score[, yaw[, height]])] in enu, from one detection frame at time t; now is
        the planning time (default t). With track_objects, objects are tracked (kept through short dropouts, speed from
        the track) and moving objects whose predicted path enters the lane ahead are yielded to (crossing, cut-in)."""
        if self.tracker is not None:
            return self.tracked_lead(t, objects, s_ego, t if now is None else now, v_ego)
        cfg, best = self.cfg, None
        for x, y, z, length, width, cls, score, *rest in objects:
            if score < cfg.min_detection_score or self.floating(x, y, z, cls, rest[1] if len(rest) > 1 else None):
                continue
            proj = self.route.project(x, y, 0.0, s_prev=s_ego, max_dist=cfg.corridor_half_width_m + 3.0,
                                      max_heading=math.pi + 0.1, ahead_m=80.0)
            if proj is None or proj[0] <= s_ego:
                continue
            if abs(proj[1]) - min(length, width) / 2 > cfg.corridor_half_width_m:
                continue
            gap = proj[0] - s_ego - cfg.lidar_to_front_m - max(length, width) / 2
            if best is None or gap < best[0]:
                best = (gap, proj[0], np.array([x, y, z]), cls)
        if best is None:
            self.lead_state, self.lead_soft = None, False
            return None
        gap, s_obj, p, cls = best
        prev, speed = self.lead_state, 0.0
        if prev is not None and np.linalg.norm(prev['p'][:2] - p[:2]) < 3.0 and t > prev['t']:
            raw = (s_obj - prev['s']) / (t - prev['t'])
            speed = prev['speed'] + min(1.0, (t - prev['t']) / 0.5) * (raw - prev['speed'])
        self.lead_soft = False  # (untracked: no history to tell a still object)
        self.lead_state = {'t': t, 's': s_obj, 'p': p, 'speed': speed}
        return max(gap, 0.0), max(speed, 0.0), cls

    def plan_nudges(self, s_ego, now):
        """Decide which still, small objects ahead are passed around (sets self.nudges, returns their track ids).
        Everything that is not passable stays a normal obstacle (the plan stops for it)."""
        cfg, route = self.cfg, self.route
        self.nudges = []
        if not cfg.nudge_enabled or self.tracker is None or self.road_room is None:
            return set()
        grid, room_l, room_r = self.road_room
        front, rear = cfg.lidar_to_front_m, 2.2
        objs = []
        for tr in self.tracker.tracks:
            if tr.hits < self.tracker.confirm_hits:
                continue
            p = tr.position() + tr.velocity() * max(0.0, now - tr.t)
            proj = route.project(p[0], p[1], 0.0, s_prev=s_ego, max_dist=8.0, max_heading=math.pi + 0.1, ahead_m=80.0)
            if proj is None or proj[0] < s_ego - rear - 2 or proj[0] > s_ego + 60:
                continue
            h = float(route.at(proj[0])[3])
            vel = tr.velocity()
            objs.append({'tr': tr, 's': proj[0], 'lat': proj[1], 'r': max(tr.size[:2]) / 2,
                         'speed': float(np.hypot(*vel)), 'along': float(vel[0] * math.cos(h) + vel[1] * math.sin(h))})
        oncoming = any(o['tr'].group == 'vehicle' and o['along'] < -1.0 and o['lat'] > -1.0 for o in objs)
        need = cfg.ego_half_width_m + cfg.nudge_clearance_m
        chosen, side_used = set(), 0
        for o in sorted(objs, key=lambda o: o['s']):
            tr = o['tr']
            if abs(o['lat']) - o['r'] >= need:
                continue  # not in the way
            still = (tr.cls in NUDGE_CLASSES and 2 * o['r'] <= cfg.nudge_max_size_m and o['speed'] < cfg.nudge_still_speed_mps
                     and not getattr(tr, 'ever_moved', False) and now - getattr(tr, 'first_seen', now) >= cfg.nudge_still_s)
            if not still:
                continue
            gap = o['s'] - s_ego - front - o['r']
            if tr.id not in self.nudge_side and gap < 0.6 * cfg.nudge_ramp_m:
                continue  # first seen too close to move over smoothly: stop for it
            sides = [self.nudge_side[tr.id]] if tr.id in self.nudge_side else sorted(
                (1, -1), key=lambda sd: abs(o['lat'] + sd * (o['r'] + need)))
            for sd in sides:
                off = o['lat'] + sd * (o['r'] + need)
                if abs(off) > cfg.nudge_max_offset_m or (side_used and np.sign(off) != side_used and abs(off) > 0.05):
                    continue
                span = (grid >= o['s'] - front - 1) & (grid <= o['s'] + rear + 1)
                room = np.minimum((room_l if off > 0 else room_r)[span], cfg.nudge_unknown_room_m * 1e6)
                room = np.where(np.isinf((room_l if off > 0 else room_r)[span]), cfg.nudge_unknown_room_m, room)
                if not len(room) or abs(off) + cfg.ego_half_width_m + cfg.nudge_curb_margin_m > float(room.min()):
                    continue  # the kerb / road edge is too close on that side
                if off > 0.5 and oncoming:
                    continue  # would move into the oncoming lane with traffic coming
                lo, hi = off - cfg.ego_half_width_m - 0.5, off + cfg.ego_half_width_m + 0.5
                if any(q is not o and abs(q['s'] - o['s']) < front + rear + 4 and
                       q['lat'] + q['r'] > lo and q['lat'] - q['r'] < hi for q in objs):
                    continue  # something else is where the car would go
                self.nudge_side[tr.id] = sd
                side_used = side_used or int(np.sign(off))
                self.nudges.append({'id': tr.id, 'cls': tr.cls, 's': o['s'], 'offset': off})
                chosen.add(tr.id)
                break
        return chosen

    def nudge_profile(self, s):
        """Sideways offset (m, left +) of the planned path at route positions s, and the slow zone mask."""
        cfg = self.cfg
        s = np.asarray(s, float)
        off, slow = np.zeros(s.shape), np.zeros(s.shape, bool)
        for n in self.nudges:
            a, b = n['s'] - cfg.lidar_to_front_m - 1.0, n['s'] + 2.2 + 1.0  # whole car beside the object
            u_in = np.clip((s - (a - cfg.nudge_ramp_m)) / cfg.nudge_ramp_m, 0, 1)
            u_out = np.clip(((b + cfg.nudge_ramp_m) - s) / cfg.nudge_ramp_m, 0, 1)
            w = np.minimum(u_in * u_in * (3 - 2 * u_in), u_out * u_out * (3 - 2 * u_out))
            o = n['offset'] * w
            off = np.where(np.abs(o) > np.abs(off), o, off)
            slow |= (s > a - cfg.nudge_ramp_m) & (s < b + cfg.nudge_ramp_m)
        return off, slow

    def tracked_lead(self, t, objects, s_ego, now, v_ego):
        cfg, route = self.cfg, self.route
        if t != self.frame_t:  # a new detection frame
            self.frame_t = t
            dets = [(GROUPS.get(cls, 'vehicle'), cls, np.array([x, y, z]), (length, width, 1.5), rest[0] if rest else 0.0)
                    for x, y, z, length, width, cls, score, *rest in objects if score >= cfg.min_detection_score
                    and not self.floating(x, y, z, cls, rest[1] if len(rest) > 1 else None)]
            self.tracker.step(t, dets)
            for tr in (tr for tr in self.tracker.tracks if tr.last_seen == t):  # matched or new this frame
                tr.streak = getattr(tr, 'streak', 0) + 1 if t - getattr(tr, 'prev_seen', -1.0) < 0.15 else 1
                tr.prev_seen = t
                tr.first_seen = getattr(tr, 'first_seen', t)
                if not hasattr(tr, 'first_pos'):
                    tr.first_pos = np.array(tr.position(), float)
                if tr.hits >= 5 and float(np.hypot(*tr.velocity())) > 0.6:
                    tr.ever_moved = True  # a person that walked: never passed around, even if it stops
            # a track is real after detections in consecutive frames; young tracks are dropped after a short gap, so
            # scattered false detections cannot chain into a confirmed obstacle
            self.tracker.tracks = [tr for tr in self.tracker.tracks
                                   if t - tr.last_seen <= (self.tracker.max_coast_s if tr.hits >= 5 else 0.3)]
        passable = self.plan_nudges(s_ego, now)
        best, conflict = None, None
        self.edge_passes = []
        for tr in self.tracker.tracks:
            if tr.hits < self.tracker.confirm_hits or (tr.hits < 5 and getattr(tr, 'streak', 1) < 2):
                continue
            if tr.id in passable:
                continue  # a still small object the plan passes around (self.nudges): not a stop
            age = max(0.0, now - tr.t)
            vel = tr.velocity()
            x, y = tr.position() + vel * age
            length, width = max(tr.size[:2]), min(tr.size[:2])
            proj = route.project(x, y, 0.0, s_prev=s_ego, max_dist=cfg.corridor_half_width_m + 3.0,
                                 max_heading=math.pi + 0.1, ahead_m=80.0)
            speed = float(np.hypot(*vel))
            if proj is not None and proj[0] > s_ego and abs(proj[1]) - width / 2 <= cfg.corridor_half_width_m:
                toward = -math.copysign(1.0, proj[1]) * (-vel[0] * math.sin(float(route.at(proj[0])[3])) +
                                                         vel[1] * math.cos(float(route.at(proj[0])[3])))
                if toward > cfg.edge_toward_mps:
                    tr.approach_t = now  # heading for the path: an obstacle for edge_hold_s
                was_still = now - getattr(tr, 'still_t', -1e9) < 0.5
                still = (now - getattr(tr, 'approach_t', -1e9) >= cfg.edge_hold_s and
                         (speed < cfg.edge_still_mps or (was_still and speed < 2 * cfg.edge_still_mps)))
                if still:
                    tr.still_t = now
                h = float(route.at(proj[0])[3])
                along = vel[0] * math.cos(h) + vel[1] * math.sin(h)
                if (cfg.oncoming_min_mps > 0 and tr.group == 'vehicle' and along < -cfg.oncoming_min_mps
                        and toward <= cfg.edge_toward_mps
                        and abs(proj[1]) - width / 2 - cfg.ego_half_width_m >= cfg.oncoming_margin_m):
                    continue  # oncoming traffic passing beside the path (see oncoming_min_mps)
                side = self.beside_path(x, y, tr.cls, proj[1], width, still)
                if side == 'fixture':
                    continue  # a pole / post / barrier of the map at the road edge, whatever the detector calls it
                if side is not None:  # beside the path: pass it, slower the closer it is (plan())
                    v_pass = (cfg.edge_pass_person_mps if tr.cls == 'person' else
                              min(cfg.edge_pass_vehicle_max_mps, cfg.edge_pass_vehicle_base_mps +
                                  cfg.edge_pass_vehicle_gain_per_s * (side - cfg.edge_vehicle_margin_m))
                              if tr.group == 'vehicle' else
                              cfg.edge_pass_base_mps + cfg.edge_pass_gain_per_s * (side - cfg.edge_margin_m))
                    self.edge_passes.append({'cls': tr.cls, 's': proj[0], 'clearance': round(side, 2),
                                             'v': min(cfg.max_speed_mps, v_pass)})
                    continue
                v_std = math.sqrt(max(float(np.trace(tr.P[2:4, 2:4])) / 2, 0.0)) if hasattr(tr, 'P') and tr.P.shape[0] >= 4 else 0.5
                v_lead = max(0.0, along - v_std)  # conservative: a new or uncertain track counts as slower
                gap = proj[0] - s_ego - cfg.lidar_to_front_m - length / 2
                soft = (cfg.still_small_max_decel_mps2 > 0 and tr.cls in SMALL_CLASSES
                        and speed < cfg.still_small_speed_mps
                        and float(np.hypot(*(np.asarray(tr.position(), float) - tr.first_pos))) <= cfg.still_small_moved_m)
                if best is None or gap < best[0]:
                    best = (gap, v_lead, tr.cls, np.array([x, y, tr.z]), proj[0], soft)
                continue
            # moving and heading into the lane ahead: yield where its predicted path enters the corridor
            if speed < MIN_SPEED[tr.group] or tr.hits < 4:
                continue
            horizon = cfg.conflict_horizon_s if tr.group != 'pedestrian' else min(cfg.conflict_horizon_s, 3.0)
            entry = None
            for k in range(1, int(horizon / 0.2) + 1):
                tau = k * 0.2
                px, py = x + vel[0] * tau, y + vel[1] * tau
                pr = route.project(px, py, 0.0, s_prev=s_ego, max_dist=cfg.corridor_half_width_m + 3.0,
                                   max_heading=math.pi + 0.1, ahead_m=60.0)
                if pr is None or pr[0] <= s_ego + cfg.lidar_to_front_m:
                    continue
                h = float(route.at(pr[0])[3])
                crossing = abs(-vel[0] * math.sin(h) + vel[1] * math.cos(h))  # speed across the lane
                v_std = math.sqrt(max(float(np.trace(tr.P[2:4, 2:4])) / 2, 0.0)) if hasattr(tr, 'P') and tr.P.shape[0] >= 4 else 0.5
                if crossing < max(0.4 if tr.group == 'pedestrian' else 0.5, 2.0 * v_std):
                    break  # moving along the road (oncoming or parked-lane traffic, cyclists, sidewalk) or too uncertain to tell
                if abs(pr[1]) - width / 2 <= cfg.corridor_half_width_m + 0.3:
                    entry = (tau, pr[0])
                    break
            if entry is None:
                tr.conflict_since = None
                continue
            tr.conflict_since = getattr(tr, 'conflict_since', None) or now
            if now - tr.conflict_since < (cfg.conflict_persist_s if tr.group != 'vehicle' else 0.1):
                continue  # must keep heading for the lane (one noisy velocity is not enough)
            tau, s_c = entry
            to_go = s_c - s_ego - cfg.lidar_to_front_m - length / 2
            t_ego = to_go / max(v_ego, 0.5)
            if t_ego < tau - 1.0:  # the ego is through well before it arrives
                continue
            if best is None or to_go < best[0]:
                best = (max(to_go, 0.0), 0.0, tr.cls, np.array([x, y, tr.z]), s_c, False)
                conflict = {'class': tr.cls, 'enters_in_s': round(tau, 1), 'at_s': round(s_c, 1)}
        self.conflict = conflict
        if best is None:
            self.lead_state, self.lead_soft = None, False
            return None
        gap, v_lead, cls, p, s_obj, self.lead_soft = best
        self.lead_state = {'t': now, 's': s_obj, 'p': p, 'speed': v_lead, 'soft': self.lead_soft}
        return max(gap, 0.0), v_lead, cls

    def plan(self, s_ego, lateral, v0, lead):
        """Speed and path over the horizon from the measured state; returns arrays and the active reason."""
        cfg, route = self.cfg, self.route
        dt, n = 0.1, int(round(cfg.horizon_s / 0.1))
        ds = 0.5
        back = int(round(cfg.curve_back_m / ds))
        ext = s_ego + np.arange(-back * ds, cfg.max_speed_mps * cfg.horizon_s + 60.0, ds)
        ext = ext[ext <= route.length]
        _, _, _, _, kap_ext = route.at(np.maximum(ext, 0.0))
        v_ext = road_speed(cfg, kap_ext)  # curves and turns, reached by braking before them
        if back > 0:  # the whole car, not just the LiDAR, must have left a curve before speeding up again
            v_ext = np.lib.stride_tricks.sliding_window_view(np.pad(v_ext, (back, 0), mode='edge'), back + 1).min(axis=1)
        reach, v_static = ext[back:], v_ext[back:]
        if self.nudges:  # walking pace past objects the plan moves around
            _, slow = self.nudge_profile(reach)
            v_static = np.where(slow, np.minimum(v_static, cfg.nudge_speed_mps), v_static)
        passing = np.zeros(len(reach), bool)
        for e in self.edge_passes:  # still objects beside the path: their pass speed while the car is beside them
            span = (reach > e['s'] - cfg.lidar_to_front_m - 1.0) & (reach < e['s'] + 2.2 + 1.0)
            passing |= span & (v_static > e['v'])
            v_static = np.where(span, np.minimum(v_static, e['v']), v_static)
        v_road = v_static  # cap, curves and turns: to tell a speed-zone slowdown from a curve
        if self.zones:
            v_static = np.minimum(v_static, zone_limit(self.zones, reach))
        targets = [(route.length - 1.0, 'route_end', None)]
        for st in self.stops:
            if st['state'] == 'stopping' or (st['state'] == 'armed' and st['stop_s'] > s_ego - 3.0):
                targets.append((st['stop_s'], 'stop_line', st['id']))
        for sig in self.signals:
            if sig['target']:
                targets.append((sig['stop_s'], 'traffic_light', sig['id']))
        for lt in self.left_turns:
            if lt['state'] == 'yield':
                if lt.get('kind') == 'stop':  # at the stop line, or (already past it) before the first crossing
                    wait = lt.get('hold_s')
                    if wait is None:
                        wait = lt['wait_s'] if s_ego <= lt['wait_s'] + 1.0 else lt['inner_wait_s']
                    if v0 < 0.3 and wait - 6.0 < s_ego < wait:
                        wait = s_ego  # stopped short of it: hold 0 here instead of creeping up while waiting
                    targets.append((wait, 'yield_cross_traffic', lt['id']))
                else:
                    targets.append((lt['wait_s'], 'yield_left_turn', lt['id']))
        stop_s, stop_kind, stop_id = min(targets)

        # The speed allowed at each point ahead: cap, curves (held until the rear of the car has left), turns, zones,
        # and the stop target, approached on a soft final curve (final_decel_mps2) so a stop eases in.
        lim = np.where(reach >= stop_s, 0.0,
                       np.minimum(v_static, np.sqrt(2 * cfg.final_decel_mps2 * np.maximum(stop_s - reach, 0.0))))
        t_arr, s_arr, v_arr, a_arr, reason = [0.0], [s_ego], [v0], [], []
        s, v = s_ego, v0
        soft = lead is not None and self.lead_soft and cfg.still_small_max_decel_mps2 > 0  # see still_small_max_decel
        # Carry at most comfortable braking into this plan. Urgent braking is never jerk-limited, so if its reason is
        # still there this plan brakes hard again at once; if it is gone (2026-11-30: a one-frame 'person at 0 m'), the
        # comfort jerk limit would otherwise keep a -6.5 m/s^2 plan braking for ~6 s with nothing ahead.
        a_prev = max(self.prev_a, -cfg.comfort_decel_mps2)
        jerk = cfg.jerk_mps3 * dt
        brake_start = min(cfg.brake_start_decel_mps2, 0.8 * cfg.final_decel_mps2)  # see final_decel_mps2
        for k in range(n):
            # Braking: the constant deceleration that just reaches the most demanding lower speed ahead. Started as
            # soon as it exceeds brake_start_decel_mps2, i.e. early and gently, not at the last moment.
            a_req, bind = 0.0, None
            if len(reach) > 1:
                d = reach - s
                m = (d > 0.05) & (lim < v)
                if m.any():
                    need = (v * v - lim[m] ** 2) / (2 * d[m])
                    j = int(np.argmax(need))
                    a_req, bind = float(need[j]), int(np.nonzero(m)[0][j])
            # Speeding up / holding: towards the speed allowed where the car is (after a curve, once the whole car is out).
            here = float(np.interp(s + 0.5, reach, lim)) if len(reach) > 1 else 0.0
            a = min(cfg.max_accel_mps2, (here - v) / cfg.speed_lookahead_s)
            braking = bind is not None and a_req > brake_start
            if braking:
                a = min(a, -a_req)
                why = (stop_kind if lim[bind] < v_static[bind] - 0.05 else  # the stop (or its soft final curve) binds
                       'zone' if self.zones and v_static[bind] < v_road[bind] - 0.05 else
                       'pass_by' if passing[bind] else 'curve')
            else:
                road_here = float(np.interp(s + 0.5, reach, v_road)) if len(reach) > 1 else 0.0
                why = ('zone' if self.zones and here < road_here - 0.05 else
                       'pass_by' if passing.any() and passing[min(int(np.searchsorted(reach, s + 0.5)), len(reach) - 1)] else
                       'curve' if here < cfg.max_speed_mps - 0.05 else 'cruise')
            if lead is not None:
                gap0, v_lead, _ = lead
                gap = gap0 + v_lead * (k * dt) - (s - s_ego)
                desired = cfg.standstill_gap_m + v * cfg.time_gap_s + v * (v - v_lead) / (
                    2 * math.sqrt(cfg.max_accel_mps2 * cfg.comfort_decel_mps2))
                interaction = cfg.max_accel_mps2 * (max(desired, cfg.standstill_gap_m) / max(gap, 0.1)) ** 2
                # free-road term against the cap: stops, curves and zones are already in `a` (the lower one wins).
                # Against `target` it exploded near a stop line ((v / 0.1)^4) and asked -15 m/s^2 at 0.2 m/s.
                a_idm = cfg.max_accel_mps2 * (1 - (v / max(cfg.max_speed_mps, 0.1)) ** 4) - interaction
                if soft:  # a still small object: gentle braking only, never a sudden stop
                    a_idm = max(a_idm, -cfg.still_small_max_decel_mps2)
                if a_idm < a:
                    a = a_idm
                    why = 'follow' if interaction > 0.1 else why  # the front vehicle is what holds the plan back
            if why in ('cruise', 'curve', 'zone', 'pass_by'):  # above the cap, a curve or a pass speed: slow comfortably,
                # brake hard only to stop. pass_by (roadside clutter beside the path) included 2026-12-02: boxes seen close
                # braked at 4 m/s^2 towards their pass speed; now a late one is just passed a little faster.
                a = max(a, -cfg.comfort_decel_mps2)
            hardest = cfg.max_decel_mps2
            if lead is not None and why == 'follow' and not soft:  # cannot stop in time with max_decel: brake harder
                room = lead[0] + lead[1] * (k * dt) - (s - s_ego) - 0.5
                if v * v > 2 * cfg.max_decel_mps2 * max(room, 0.01):
                    hardest = cfg.emergency_decel_mps2
            a = float(np.clip(a, -hardest, cfg.max_accel_mps2))
            urgent = a < -cfg.comfort_decel_mps2 or a_req > cfg.comfort_decel_mps2
            if lead is not None and why == 'follow' and a < a_prev and not soft:  # closing fast: never delay braking
                closing = v - lead[1]
                urgent = urgent or (closing > 0.1 and (lead[0] + lead[1] * (k * dt) - (s - s_ego)) / closing < 4.0)
            if a > a_prev + jerk:  # comfort: acceleration changes at most jerk_mps3, except urgent braking
                a = a_prev + jerk
            elif a < a_prev - jerk and not urgent:
                a = a_prev - jerk
            if a < 0 and why != 'follow' and len(reach) > 1:
                # never brake below the lowest speed required ahead (0 for a stop): the jerk limit on releasing a brake
                # took the plan to 0.7 mph passing people at the roadside (pass speed 4.5 mph; 2026-11-30, 681 m)
                ahead = lim[reach >= s]
                floor = float(np.min(ahead)) if len(ahead) else 0.0
                a = max(a, (min(floor, v) - v) / dt)
            if v <= 0.0 and a < 0:
                a = 0.0
            a_prev = a
            v_next = max(0.0, v + a * dt)
            s += 0.5 * (v + v_next) * dt
            v = v_next
            t_arr.append((k + 1) * dt)
            s_arr.append(min(s, route.length))
            v_arr.append(v)
            a_arr.append(a)
            reason.append(why)
        a_arr.append(a_arr[-1] if a_arr else 0.0)
        self.prev_a = a_arr[0] if v0 > 0.05 or a_arr[0] > 0 else 0.0
        s_arr = np.array(s_arr)
        x, y, z, h, kap = route.at(s_arr)
        # Start at the vehicle and blend onto the route (smoothstep over max(8 m, 2 s of travel)).
        u = np.clip((s_arr - s_ego) / max(8.0, 2.0 * v0), 0, 1)
        o0 = self.nudge_profile([s_ego])[0][0] if self.nudges else 0.0
        offset = (lateral - o0) * (1 - u * u * (3 - 2 * u))  # blend from the car onto the (nudged) path
        nudge = None
        if self.nudges:
            o, _ = self.nudge_profile(s_arr)
            offset = offset + o
            grid_s = np.arange(max(s_ego - 5.0, 0.0), min(s_arr[-1] + 30.0, route.length), 1.0)
            gx, gy, _, _, _ = route.at(grid_s)
            go, _ = self.nudge_profile(grid_s)
            nudge = {'points': np.c_[gx, gy, go].round(3).tolist(),
                     'objects': [{'id': int(n['id']), 'class': n['cls'], 's': round(n['s'], 1),
                                  'offset': round(n['offset'], 2)} for n in self.nudges]}
        x, y = x - np.sin(h) * offset, y + np.cos(h) * offset
        v_arr = np.array(v_arr)
        return {'t': np.array(t_arr), 's': s_arr, 'x': x, 'y': y, 'z': z, 'v': v_arr, 'ax': np.array(a_arr),
                'ay': v_arr ** 2 * kap, 'kappa': kap, 'reason': reason[0] if reason else 'cruise',
                'stop': (stop_s, stop_kind, stop_id), 'nudge': nudge}
