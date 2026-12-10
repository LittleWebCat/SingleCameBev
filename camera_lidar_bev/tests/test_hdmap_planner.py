"""HD-map rule-based prediction and planner core / traffic simulation checks without ROS (numpy + scipy only).

  python3 -m unittest discover -s tests -p 'test_hdmap_planner.py'
"""
import math
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from hdmap_lanes import HDMapLanes  # noqa: E402
from planner_core import PlannerConfig, RoutePlanner, load_left_turns, load_stops, mapping_to_route  # noqa: E402
from route_geometry import Route  # noqa: E402

MAP = ROOT / 'maps/local_gps_recording_002'


def lane(i, pts, successors=(), width=3.5):
    return {'id': i, 'lane_type': 'VEHICLE', 'successors': list(successors), 'width_m': width,
            'points': [[x, y, 0.0] for x, y in pts]}


def fork_map(stop=False):
    """Lane 0 east along y=0 to x=50, then lane 1 straight on or lane 2 turning left (radius 10 m)."""
    straight = [(x, 0.0) for x in np.arange(0, 50.1, 0.5)]
    on = [(x, 0.0) for x in np.arange(50, 100.1, 0.5)]
    turn = [(50 + 10 * math.sin(a), 10 - 10 * math.cos(a)) for a in np.linspace(0, math.pi / 2, 40)]
    turn += [(60.0, y) for y in np.arange(10.5, 50, 0.5)]
    layers = {'lane_centerline': [lane(0, straight, (1, 2)), lane(1, on), lane(2, turn)],
              'stop_line': [{'id': 0, 'points': [[48.0, -1.8, 0], [48.0, 1.8, 0]]}] if stop else []}
    return {'layers': layers}


class HDMapLanesTest(unittest.TestCase):
    def test_straight_car_takes_straight_branch(self):
        path = HDMapLanes(fork_map()).follow(30.0, 0.2, 0.0, 10.0, 4.0, 0.5, turn_rate=0.0)
        self.assertLess(abs(path[-1][2]), 0.5)  # still on y = 0
        self.assertAlmostEqual(path[-1][1], 70.0, delta=1.0)  # 40 m along the lanes

    def test_turning_car_takes_turn_branch(self):
        path = HDMapLanes(fork_map()).follow(45.0, 0.3, 0.2, 6.0, 4.0, 0.5, turn_rate=0.4)
        self.assertGreater(path[-1][2], 5.0)  # went north into the turn lane

    def test_stop_line_stop_and_go(self):
        path = HDMapLanes(fork_map(stop=True)).follow(30.0, 0.0, 0.0, 6.0, 8.0, 0.1)
        xs = np.array([p[1] for p in path])
        stopped = np.nonzero(np.abs(np.diff(xs)) < 1e-3)[0]
        self.assertTrue(len(stopped) > 0, 'predicted a stop')
        self.assertAlmostEqual(xs[stopped[0]], 48.0, delta=0.6)  # at the line
        self.assertGreater(xs[-1], 48.5)  # and drove on after waiting

    def test_past_lane_end_matches_next_lane(self):
        lane_, s, _ = HDMapLanes(fork_map()).match(53.0, 0.0, 0.0)
        self.assertEqual(lane_.id, 1)
        self.assertAlmostEqual(s, 3.0, delta=0.5)

    def test_wrong_direction_not_matched(self):
        self.assertIsNone(HDMapLanes(fork_map()).follow(30.0, 0.0, math.pi, 8.0, 4.0))

    def test_aligned_map_loads(self):
        path = MAP / 'hdmap/hdmap3d_enu.json'
        if not path.exists():
            self.skipTest('no aligned HD map')
        hd = HDMapLanes(path)
        self.assertGreater(len(hd.lanes), 50)
        self.assertGreater(sum(len(l.stops) for l in hd.lanes.values()), 3)


class PlannerCoreTest(unittest.TestCase):
    def setUp(self):
        xs = np.arange(0, 300, 1.0)
        self.route = Route(np.c_[xs, np.zeros_like(xs), np.zeros_like(xs)])

    def car(self, x, y=0.0):
        return (x, y, 0.0, 4.6, 1.85, 'car', 0.8, 0.0)

    def test_lead_kept_through_dropout(self):
        pl = RoutePlanner(self.route, [], PlannerConfig())
        t, lead = 0.0, None
        for k in range(10):
            t = k * 0.05
            lead = pl.lead_vehicle(t, [self.car(60.0)], 20.0, now=t, v_ego=4.0)
        self.assertIsNotNone(lead)
        for k in range(10, 16):  # 0.3 s with no detection
            t = k * 0.05
            lead = pl.lead_vehicle(t, [], 20.0, now=t, v_ego=4.0)
        self.assertIsNotNone(lead, 'the stopped car is remembered through a short dropout')
        self.assertAlmostEqual(lead[0], 60.0 - 20.0 - 2.35 - 2.3, delta=1.0)

    def test_old_mode_forgets(self):
        pl = RoutePlanner(self.route, [], PlannerConfig(track_objects=False))
        pl.lead_vehicle(0.0, [self.car(60.0)], 20.0)
        self.assertIsNone(pl.lead_vehicle(0.05, [], 20.0))

    def test_single_ghost_ignored(self):
        pl = RoutePlanner(self.route, [], PlannerConfig())
        self.assertIsNone(pl.lead_vehicle(0.0, [self.car(30.0)], 20.0, now=0.0, v_ego=4.0))
        self.assertIsNone(pl.lead_vehicle(0.05, [], 20.0, now=0.05, v_ego=4.0))

    def test_crossing_pedestrian_yielded_to(self):
        pl = RoutePlanner(self.route, [], PlannerConfig())
        lead = None
        for k in range(30):  # walking at 1.4 m/s towards the lane, 6 m to the side, 20 m ahead
            t = k * 0.05
            ped = (45.0, 6.0 - 1.4 * t, 0.0, 0.6, 0.6, 'person', 0.8, -math.pi / 2)
            lead = pl.lead_vehicle(t, [ped], 20.0, now=t, v_ego=4.0)
        self.assertIsNotNone(lead)
        self.assertIsNotNone(pl.conflict)

    def test_parallel_traffic_not_yielded_to(self):
        pl = RoutePlanner(self.route, [], PlannerConfig())
        for k in range(30):  # oncoming car in the next lane
            t = k * 0.05
            pl.lead_vehicle(t, [(80.0 - 8.0 * t, -3.4, 0.0, 4.6, 1.85, 'car', 0.8, math.pi)], 20.0, now=t, v_ego=4.0)
        self.assertIsNone(pl.conflict)

    def oncoming(self, lat, frames=20):
        pl = RoutePlanner(self.route, [], PlannerConfig())
        lead = None
        for k in range(frames):  # oncoming at 5 m/s (11 mph), 30 m ahead at the start
            t = k * 0.05
            lead = pl.lead_vehicle(t, [(50.0 - 5.0 * t, lat, 0.0, 4.6, 1.9, 'car', 0.8, math.pi)], 20.0, now=t, v_ego=4.0)
        return lead

    def test_oncoming_car_beside_the_path_is_not_a_stop(self):  # 2026-12-02, 644-684 m: 0.6 m beyond the car's side
        self.assertIsNone(self.oncoming(2.45))

    def test_oncoming_car_in_the_path_is_a_stop(self):
        self.assertIsNotNone(self.oncoming(0.5))

    def test_emergency_braking_only_when_needed(self):
        close = RoutePlanner(self.route, [], PlannerConfig()).plan(20.0, 0.0, 4.4, (2.0, 0.0, 'car'))
        far = RoutePlanner(self.route, [], PlannerConfig()).plan(20.0, 0.0, 4.4, (25.0, 0.0, 'car'))  # fresh: no carried accel
        self.assertLess(close['ax'][0], -PlannerConfig().max_decel_mps2 - 0.1)
        self.assertGreaterEqual(far['ax'][0], -PlannerConfig().max_decel_mps2)


class ClutterTest(unittest.TestCase):
    """Roadside clutter the driver drives through (2026-11-29): floating boxes, still objects beside the path."""
    def setUp(self):
        xs = np.arange(0, 300, 1.0)
        self.route = Route(np.c_[xs, np.zeros_like(xs), np.zeros_like(xs)])  # LiDAR at z 0: road at -1.9

    def person(self, x, y, bottom=0.0):  # bottom: box bottom above the road, m
        return (x, y, -1.9 + bottom + 0.85, 0.6, 0.6, 'person', 0.8, 0.0, 1.7)

    def lead(self, pl, objs, frames=10, s_ego=20.0):
        out = None
        for k in range(frames):
            out = pl.lead_vehicle(k * 0.05, objs, s_ego, now=k * 0.05, v_ego=5.0)
        return out

    def test_standing_in_lane_is_a_lead(self):
        self.assertIsNotNone(self.lead(RoutePlanner(self.route, [], PlannerConfig()), [self.person(40.0, 0.3)]))

    def test_floating_box_is_not(self):
        pl = RoutePlanner(self.route, [], PlannerConfig())
        self.assertIsNone(self.lead(pl, [self.person(40.0, 0.3, bottom=0.7)]))  # tree canopy over the lane

    def bike(self, x, y):
        return (x, y, -1.9 + 0.55, 1.7, 0.6, 'bicycle', 0.8, 0.0, 1.1)

    def test_still_bike_beside_the_path_is_passed_slower(self):
        pl = RoutePlanner(self.route, [], PlannerConfig(max_speed_mps=8.0))
        self.assertIsNone(self.lead(pl, [self.bike(40.0, -1.75)]))  # 0.55 m beyond the car's side
        self.assertEqual(len(pl.edge_passes), 1)
        p = pl.plan(20.0, 0.0, 8.0, None)
        self.assertEqual(p['reason'], 'pass_by')
        v_at = float(np.interp(40.0 - 2.35, p['s'], p['v']))
        self.assertLess(v_at, 2.5 + 8.0 * 0.25 + 0.3)  # its pass speed beside it
        self.assertGreater(v_at, 2.0)  # passed, not stopped for

    def test_person_beside_the_path_is_passed_at_walking_pace(self):  # 2026-11-30: operator's choice, 4.5 mph
        pl = RoutePlanner(self.route, [], PlannerConfig())
        self.assertIsNone(self.lead(pl, [self.person(40.0, -1.77)]))      # the 681 m person: 0.57 m clearance
        self.assertEqual([e['v'] for e in pl.edge_passes], [2.0])

    def test_person_beside_the_path_is_a_stop_when_off(self):
        self.assertIsNotNone(self.lead(RoutePlanner(self.route, [], PlannerConfig(edge_pass_person_mps=0.0)),
                                       [self.person(40.0, -1.75)]))

    def test_close_to_the_path_is_still_a_stop(self):
        pl = RoutePlanner(self.route, [], PlannerConfig())
        self.assertIsNotNone(self.lead(pl, [self.person(40.0, -1.3)]))  # 0.1 m beyond the car's side

    def test_still_small_object_in_the_path_never_brakes_hard(self):
        # 2026-12-02, route 660-730 m: false 'person' / cone boxes 0.1 m beside the car's side, seen 3.9 m ahead at
        # 7.6 mph, braked the plan at up to 6.5 m/s^2; now gentle braking only (the operator has the e-stop)
        pl = RoutePlanner(self.route, [], PlannerConfig())
        lead = self.lead(pl, [self.person(26.5, -1.3)])
        self.assertIsNotNone(lead)
        self.assertTrue(pl.lead_soft)
        p = pl.plan(20.0, 0.0, 3.4, lead)
        self.assertGreaterEqual(min(p['ax']), -PlannerConfig().still_small_max_decel_mps2 - 1e-6)

    def test_still_small_object_hard_braking_when_turned_off(self):
        pl = RoutePlanner(self.route, [], PlannerConfig(still_small_max_decel_mps2=0.0))
        lead = self.lead(pl, [self.person(26.5, -1.3)])
        self.assertFalse(pl.lead_soft)
        self.assertLessEqual(min(pl.plan(20.0, 0.0, 3.4, lead)['ax']), -PlannerConfig().max_decel_mps2 + 1e-6)  # 4 m/s^2

    def test_walking_person_in_the_path_keeps_full_braking(self):
        pl = RoutePlanner(self.route, [], PlannerConfig())
        for k in range(20):  # walking along the lane at 1.4 m/s, 10 m ahead
            t = k * 0.05
            lead = pl.lead_vehicle(t, [self.person(32.0 + 1.4 * t, 0.2)], 20.0, now=t, v_ego=5.0)
        self.assertIsNotNone(lead)
        self.assertFalse(pl.lead_soft)

    def test_stopped_car_in_the_path_keeps_full_braking(self):
        pl = RoutePlanner(self.route, [], PlannerConfig())
        self.assertIsNotNone(self.lead(pl, [(30.0, 0.0, -1.9 + 0.75, 4.6, 1.85, 'car', 0.8, 0.0, 1.5)]))
        self.assertFalse(pl.lead_soft)

    def test_fixture_is_ignored(self):
        pl = RoutePlanner(self.route, [], PlannerConfig(max_speed_mps=8.0))
        pl.fixtures = ({(int(math.floor(40.0 / 0.25)), int(math.floor(-1.75 / 0.25)))}, 0.25)  # a mapped pole
        self.assertIsNone(self.lead(pl, [self.person(40.0, -1.75)]))
        self.assertEqual(pl.edge_passes, [])


class RoadsideVehicleTest(unittest.TestCase):
    """2026-11-30 second drive: a parked car 2.53 m left of the route centre at 647 m (0.58 m beyond the LEAF's side)
    was a stop for the plan; the driver passed it. Still vehicles with >= 0.5 m are now passed at 5-8 mph."""
    def setUp(self):
        xs = np.arange(0, 300, 1.0)
        self.route = Route(np.c_[xs, np.zeros_like(xs), np.zeros_like(xs)])

    def car(self, x, y, width=2.1):
        return (x, y, -1.9 + 0.8, 4.6, width, 'car', 0.8, 0.0, 1.6)

    def lead(self, pl, objs, frames=10, s_ego=20.0, step=None):
        out = None
        for k in range(frames):
            o = objs if step is None else step(k)
            out = pl.lead_vehicle(k * 0.05, o, s_ego, now=k * 0.05, v_ego=5.0)
        return out

    def test_parked_car_with_room_is_passed_slowly(self):
        pl = RoutePlanner(self.route, [], PlannerConfig(max_speed_mps=8.9))
        self.assertIsNone(self.lead(pl, [self.car(40.0, 2.53)]))           # the 647 m car: 0.58 m clearance
        self.assertEqual(len(pl.edge_passes), 1)
        self.assertAlmostEqual(pl.edge_passes[0]['v'], 2.2 + 3.0 * (0.58 - 0.5), places=2)   # ~5.5 mph
        pl.lead_vehicle(1.0, [self.car(40.0, 2.53)], 0.0, now=1.0, v_ego=8.0)   # seen from 40 m back, at 18 mph
        p = pl.plan(0.0, 0.0, 8.0, None)
        beside = (np.asarray(p['s']) > 40.0 - 2.35 - 1.0) & (np.asarray(p['s']) < 40.0 + 2.2 + 1.0)
        v_beside = np.asarray(p['v'])[beside]
        self.assertTrue(beside.any())
        self.assertLess(v_beside.max(), 2.44 + 0.15)                     # at its pass speed beside it (5.5 mph)
        self.assertGreater(v_beside.min(), 1.8)                          # passed, not stopped for

    def test_late_pass_does_not_dip_below_pass_speed(self):
        """2026-11-30 fifth drive, 681 m: people at the edge seen ~12 m ahead at 13 mph; the plan braked at 3 m/s^2 and,
        jerk-limited releasing the brake, fell to 0.7 mph against a 4.5 mph pass speed."""
        pl = RoutePlanner(self.route, [], PlannerConfig(max_speed_mps=8.9))
        person = (40.0, -1.77, -1.9 + 0.85, 0.6, 0.6, 'person', 0.8, 0.0, 1.7)
        self.lead(pl, [person], s_ego=26.0)
        self.assertEqual([e['v'] for e in pl.edge_passes], [2.0])
        p = pl.plan(26.0, 0.0, 5.9, None)                                    # 13 mph, front bumper ~12 m from it
        v = np.asarray(p['v'])[np.asarray(p['s']) < 40.0 + 2.2 + 1.0]
        self.assertGreater(v.min(), 2.0 - 0.1)                               # slows to its pass speed, not below

    def test_corridor_edge(self):
        pl = RoutePlanner(self.route, [], PlannerConfig(max_speed_mps=8.9))
        self.lead(pl, [self.car(40.0, 2.65)])                             # inner edge at the corridor's 1.6 m: 0.7 m
        self.assertAlmostEqual(pl.edge_passes[0]['v'], 2.2 + 3.0 * 0.2, places=2)   # 6.3 mph, the most in practice
        far = RoutePlanner(self.route, [], PlannerConfig(max_speed_mps=8.9))
        self.assertIsNone(self.lead(far, [self.car(40.0, 3.5)]))          # outside the corridor: not an obstacle at all
        self.assertEqual(far.edge_passes, [])

    def test_car_in_the_path_is_still_a_stop(self):
        for y in (1.57, 1.12):                                            # the 560 m and 907 m cars
            pl = RoutePlanner(self.route, [], PlannerConfig())
            self.assertIsNotNone(self.lead(pl, [self.car(40.0, y, width=1.9 if y > 1.5 else 2.0)]))
            self.assertEqual(pl.edge_passes, [])

    def test_too_close_for_a_door_is_a_stop(self):
        pl = RoutePlanner(self.route, [], PlannerConfig())
        self.assertIsNotNone(self.lead(pl, [self.car(40.0, 2.35)]))       # 0.40 m: under the 0.5 m margin

    def test_moving_car_is_not_passed(self):
        pl = RoutePlanner(self.route, [], PlannerConfig())
        lead = self.lead(pl, None, frames=20, step=lambda k: [self.car(40.0 + 0.4 * k, 2.53)])   # 8 m/s along the lane
        self.assertEqual(pl.edge_passes, [])
        self.assertIsNotNone(lead)

    def test_option_off(self):
        pl = RoutePlanner(self.route, [], PlannerConfig(edge_pass_vehicle_max_mps=0.0))
        self.assertIsNotNone(self.lead(pl, [self.car(40.0, 2.53)]))


class SpeedZoneTest(unittest.TestCase):
    def setUp(self):
        xs = np.arange(0, 400, 1.0)
        self.route = Route(np.c_[xs, np.zeros_like(xs), np.zeros_like(xs)])

    def test_zone_limits_and_overlaps(self):
        from planner_core import zone_limit
        zones = [(100.0, 200.0, 2.0), (150.0, 250.0, 1.0)]
        lim = zone_limit(zones, [50, 120, 170, 220, 300])
        self.assertEqual(list(lim[[1, 2, 3]]), [2.0, 1.0, 1.0])
        self.assertTrue(np.isinf(lim[0]) and np.isinf(lim[4]))

    def test_plan_slows_before_and_inside_a_zone(self):
        pl = RoutePlanner(self.route, [], PlannerConfig(max_speed_mps=4.47), zones=[(100.0, 200.0, 1.34)])
        before = pl.plan(85.0, 0.0, 4.4, None)  # 15 m before the zone at 4.4 m/s
        inside = pl.plan(150.0, 0.0, 4.4, None)
        self.assertGreater(before['s'][-1], 100.0)
        self.assertLessEqual(float(np.interp(100.0, before['s'], before['v'])), 1.34 + 0.05)  # slowed by the zone start
        self.assertEqual(inside['reason'], 'zone')
        self.assertLess(inside['v'][30], 1.4)
        self.assertGreaterEqual(min(inside['ax']), -PlannerConfig().comfort_decel_mps2 - 1e-6)  # comfortable braking

    def test_load_validates(self):
        import json, tempfile
        from planner_core import load_speed_zones
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'speed_zones.json'
            path.write_text(json.dumps({'zones': [{'from_m': 10, 'to_m': 50, 'max_mph': 5}]}))
            self.assertAlmostEqual(load_speed_zones(path, 400)[0][2], 5 * 0.44704)
            path.write_text(json.dumps({'zones': [{'from_m': 50, 'to_m': 10, 'max_mph': 5}]}))
            with self.assertRaises(ValueError):
                load_speed_zones(path, 400)
            self.assertEqual(load_speed_zones(Path(d) / 'missing.json'), [])


class TrafficLightTest(unittest.TestCase):
    def setUp(self):
        xs = np.arange(0, 300, 1.0)
        self.route = Route(np.c_[xs, np.zeros_like(xs), np.zeros_like(xs)])

    def planner(self, **cfg):
        sig = {'id': 7, 'lights': [1], 'line_s': 100.0, 'stop_s': 100.0 - 2.35 - 0.5, 'light_xy': np.array([105.0, 3.0])}
        return RoutePlanner(self.route, [], PlannerConfig(**cfg), [sig])

    def see(self, pl, colour, t0, s, v, frames=4):
        for k in range(frames):
            pl.observe_light(7, colour, t0 + k * 0.05)
        pl.update_signals(s, v, t0 + (frames - 1) * 0.05)

    def test_red_is_a_stop_green_is_not(self):
        pl = self.planner()
        self.see(pl, 'red', 0.0, 80.0, 4.0)
        p = pl.plan(80.0, 0.0, 4.0, None)
        self.assertEqual(p['stop'][1], 'traffic_light')
        self.assertLess(p['v'][-1], 0.5)  # nearly stopped by the end of the 8 s plan (soft final approach)
        self.assertLess(float(np.max(np.abs(np.diff(p['ax'])))) / 0.1, 1.0 + 1e-6)  # gentle: jerk at most 1 m/s^3
        self.assertLess(p['s'][-1] + 2.35, 100.0)  # front bumper before the line
        self.see(pl, 'green', 1.0, 80.0, 4.0)
        self.assertNotEqual(pl.plan(80.0, 0.0, 4.0, None)['stop'][1], 'traffic_light')

    def test_one_wrong_colour_is_filtered(self):
        pl = self.planner()
        self.see(pl, 'green', 0.0, 60.0, 4.0)
        self.see(pl, 'red', 0.2, 60.0, 4.0, frames=1)
        self.assertFalse(pl.signals[0]['target'])

    def test_yellow_stop_far_go_close(self):
        far, close = self.planner(), self.planner()
        self.see(far, 'yellow', 0.0, 50.0, 8.0)  # 47 m to go: 0.7 m/s^2 is enough
        self.see(close, 'yellow', 0.0, 91.0, 8.0)  # 6 m to go: needs 5 m/s^2 -> go
        self.assertTrue(far.signals[0]['target'])
        self.assertFalse(close.signals[0]['target'])

    def test_unknown_policy(self):
        go, stop = self.planner(unknown_light='go'), self.planner()  # 'stop' is the default since 2026-11-29
        for pl in (go, stop):
            pl.update_signals(80.0, 4.0, 0.0)
        self.assertFalse(go.signals[0]['target'])
        self.assertTrue(stop.signals[0]['target'])

    def test_green_out_of_view_at_the_line_stands(self):
        pl = self.planner()
        self.see(pl, 'green', 0.0, 80.0, 4.0)
        pl.update_signals(93.0, 4.0, 3.0)  # light gone from view (held 2 s ran out), 4 m before the stop point
        self.assertEqual(pl.signals[0]['state'], 'unknown')
        self.assertFalse(pl.signals[0]['target'])
        pl2 = self.planner()
        self.see(pl2, 'red', 0.0, 80.0, 4.0)
        pl2.update_signals(93.0, 0.0, 3.0)  # a red that goes out of view: still a stop
        self.assertTrue(pl2.signals[0]['target'])

    # Stop point 97.15 (line 100). 2026-11-30, signal 3: the car stopped 1.2 m past the stop point and the plan,
    # treating the light as passed, drove on into the intersection.
    def approach(self, pl, colour, s_end, t0=0.0):
        """Drive up to s_end seeing `colour` (None: no observations, unknown), slowing to a stop there."""
        for k, s in enumerate(list(np.arange(60.0, s_end, 0.5)) + [s_end]):
            t = t0 + k * 0.05
            if colour is not None:
                pl.observe_light(7, colour, t)
            pl.update_signals(float(s), 0.0 if s >= s_end - 1e-6 else 3.0, t)
        return t0 + k * 0.05

    def test_overshoot_on_red_still_holds(self):
        pl = self.planner()
        self.approach(pl, 'red', 97.15 + 1.2)
        self.assertTrue(pl.signals[0]['target'])
        self.assertFalse(pl.signals[0]['committed'])
        p = pl.plan(97.15 + 1.2, 0.0, 0.0, None)
        self.assertLess(max(p['v']), 0.05)                     # stays stopped past the stop point, no creeping on
        self.assertEqual(p['stop'][1], 'traffic_light')

    def test_overshoot_on_unknown_holds(self):
        """No light detector running (the 2026-11-30 drive): unknown is a stop within the zone, past the point too."""
        pl = self.planner()
        self.approach(pl, None, 97.15 + 1.2)
        self.assertTrue(pl.signals[0]['target'])

    def test_overshoot_hold_ends(self):
        pl = self.planner()
        t = self.approach(pl, 'red', 97.15 + 1.2)
        pl.observe_light(7, 'red', t + .05); pl.observe_light(7, 'red', t + .1)
        pl.update_signals(97.15 + 5.5, 0.0, t + .1)             # past light_overshoot_m: in the intersection, clear it
        self.assertFalse(pl.signals[0]['target'])

    def test_green_after_overshoot_goes(self):
        pl = self.planner()
        t = self.approach(pl, 'red', 97.15 + 1.2)
        self.see(pl, 'green', t + 3.0, 97.15 + 1.2, 0.0)
        self.assertFalse(pl.signals[0]['target'])

    def test_crossed_on_green_is_committed(self):
        """Entered on green, then stopped in a queue 2 m past the stop point as the light turns red: not held."""
        pl = self.planner()
        t = self.approach(pl, 'green', 97.15 + 2.0)
        self.assertTrue(pl.signals[0]['committed'])
        self.see(pl, 'red', t + 3.0, 97.15 + 2.0, 0.0)
        self.assertFalse(pl.signals[0]['target'])

    def test_driving_through_an_unseen_light_is_committed(self):
        """2026-11-30 second drive: lights 1 and 2 never seen (unknown = stop), driven through on green at 13 and
        17 mph; the plan must not brake in the intersection."""
        pl = self.planner()
        for k, s in enumerate(np.arange(90.0, 103.0, 0.3)):
            pl.update_signals(float(s), 6.0, k * 0.05)          # 13 mph through the line, no observations
        self.assertTrue(pl.signals[0]['committed'])
        self.assertFalse(pl.signals[0]['target'])

    def test_commitment_rearms_next_lap(self):
        pl = self.planner()
        t = self.approach(pl, 'green', 97.15 + 2.0)
        pl.update_signals(20.0, 3.0, t + 60.0)                  # back before the light (next lap)
        self.assertIsNone(pl.signals[0]['committed'])
        self.approach(pl, 'red', 97.15 + 1.2, t + 61.0)
        self.assertTrue(pl.signals[0]['target'])

    # Sudden red (2026-11-30 fourth drive, signal 1): green, then ~1.1 s of red from one head 16 m before the stop point
    # at 8.8 m/s (20 mph), then green again; the plan braked at 4 m/s^2.
    def drive_through(self, pl, colours, v=8.8, s0=40.0, dt=0.05):
        """colours(t) -> colour seen at time t (None: nothing); drives at v from s0. Returns [(s, target)]."""
        out = []
        for k in range(int(10.0 / dt)):
            t, s = k * dt, s0 + v * k * dt
            c = colours(t, s)
            if c is not None:
                pl.observe_light(7, c, t)
            pl.update_signals(s, v, t)
            out.append((s, pl.signals[0]['target']))
            if s > 110:
                break
        return out

    def test_short_red_after_green_is_ignored(self):
        pl = self.planner()
        red = lambda t, s: 'red' if 97.15 - 16.0 <= s < 97.15 - 6.0 else 'green'      # ~1.1 s of red, no yellow
        self.assertFalse(any(tg for _, tg in self.drive_through(pl, red)))

    def test_late_red_after_green_is_driven_through(self):
        pl = self.planner()
        red = lambda t, s: 'red' if s >= 97.15 - 16.0 else 'green'                     # stays red from 16 m
        trace = self.drive_through(pl, red)
        self.assertFalse(any(tg for _, tg in trace))                                     # 1 s later: needs > 3 m/s^2
        self.assertTrue(pl.signals[0]['sudden'])

    def test_red_after_green_far_away_still_stops(self):
        pl = self.planner()
        red = lambda t, s: 'red' if s >= 97.15 - 45.0 else 'green'                     # a missed yellow, seen early
        trace = self.drive_through(pl, red, s0=20.0)
        on = [s for s, tg in trace if tg]
        self.assertTrue(on)                                                              # it stops for it
        self.assertLess(on[0] - (97.15 - 45.0), 8.8 * 1.35)                              # majority filter (~0.25 s) + 1 s

    def test_red_after_yellow_is_immediate(self):
        pl = self.planner()
        seq = lambda t, s: 'green' if s < 50 else ('yellow' if s < 60 else 'red')
        trace = self.drive_through(pl, seq, v=4.0, s0=40.0)
        first_red = next(s for s, tg in trace if s >= 60.0 + 4.0 * 0.1)
        self.assertTrue(dict(trace)[first_red] or any(tg for s, tg in trace if 60.0 <= s < 60.6))

    def test_red_from_unknown_is_immediate(self):
        pl = self.planner(unknown_light='go')
        self.see(pl, 'red', 0.0, 60.0, 8.0)
        self.assertTrue(pl.signals[0]['target'])

    def test_map_signals(self):
        if not (MAP / 'hdmap/hdmap3d_enu.json').exists():
            self.skipTest('no aligned HD map')
        from planner_core import load_signals
        route = Route(MAP / 'gps_alignment/trajectory_enu.csv')
        signals = load_signals(route, MAP, PlannerConfig())
        self.assertEqual(len(signals), 3)

    def test_red_light_simulation(self):
        if not (MAP / 'hdmap/hdmap3d_enu.json').exists():
            self.skipTest('no aligned HD map')
        from simulate_planner import run_episode
        opts = {'map': str(MAP), 'cfg': PlannerConfig().__dict__, 'duration_s': 40.0, 'dataset': '', 'trace': None,
                'perception': {'latency_s': 0.1, 'pos_std': 0.15, 'miss': 0.1, 'burst': 0.02, 'ghosts': 0.0}}
        for seed in range(3):
            _, _, m = run_episode(('light_red', seed, opts))
            self.assertEqual(m['red_runs'], 0)


class StopYieldTest(unittest.TestCase):
    """The T-junction after stop sign 0 (route 122 m, 2026-12-02): full stop, then wait for the main road both ways."""
    def setUp(self):
        if not (MAP / 'hdmap/hdmap3d_enu.json').exists():
            self.skipTest('no aligned HD map')
        self.route = Route(MAP / 'gps_alignment/trajectory_enu.csv')
        cfg = PlannerConfig()
        self.pl = RoutePlanner(self.route, load_stops(self.route, MAP, cfg), cfg)
        self.pl.left_turns = load_left_turns(self.route, MAP, cfg)
        self.lt = next(lt for lt in self.pl.left_turns if lt.get('kind') == 'stop')
        self.stop = next(st for st in self.pl.stops if st['id'] == self.lt['stop_id'])

    def car_on(self, lane, before_crossing_m, t, speed=10.0):
        c = next(c for c in self.lt['crossings'] if c['lane'] == lane)
        d = c['d_c'] - before_crossing_m + speed * t
        j = int(np.searchsorted(c['cum'], d))
        p, q = c['path'][max(j - 1, 0)], c['path'][min(j, len(c['path']) - 1)]
        h = math.atan2(q[1] - p[1], q[0] - p[0])
        x, y = np.interp(d, c['cum'], c['path'][:, 0]), np.interp(d, c['cum'], c['path'][:, 1])
        return (float(x), float(y), 0.0, 4.6, 1.85, 'car', 0.8, h)

    def run_stopped(self, objs_at, seconds):
        s = self.stop['stop_s']
        for k in range(int(seconds / 0.05)):
            t = k * 0.05
            self.pl.update_stops(s, 0.0, t)
            self.pl.lead_vehicle(t, objs_at(t), s, now=t, v_ego=0.0)
            self.pl.update_left_turns(s, t, 0.0)
        return s

    def test_lanes_are_both_ways_of_the_main_road(self):
        self.assertEqual(self.lt['wait_s'], self.stop['stop_s'])  # waits at the stop line, not inside
        # 173: from the opposite approach turning right into the lane the car turns into (merges, 2026-12-10)
        self.assertEqual({c['lane'] for c in self.lt['crossings']}, {166, 167, 168, 169, 173})

    def test_only_the_first_t_waits(self):
        # stop sign 40 (the second T) is a plain stop: full stop, then go; no wait for cross traffic there
        self.assertEqual([lt['stop_id'] for lt in self.pl.left_turns if lt.get('kind') == 'stop'], [0])

    def test_rtk_route_waits_for_both_sides(self):
        # on a route other than the mapping drive, the stop lines must be moved onto it (to_route), or the wait at the
        # T is lost and only oncoming traffic is watched (the bug before 2026-12-10)
        route = Route(MAP / 'gps_alignment/route_lab_20261209_142614_drivefit_enu.csv')
        to_route = mapping_to_route(self.route, route)
        to_route.mapping = self.route
        lt = next(lt for lt in load_left_turns(route, MAP, PlannerConfig(), to_route) if lt['id'] == 0)
        self.assertEqual(lt['kind'], 'stop')
        self.assertTrue({166, 168} <= {c['lane'] for c in lt['crossings']})  # main road from the right and the left

    def test_yield_after_leaving_the_line_stops_soon_not_at_the_crossing(self):
        # 10 Dec drive: traffic appeared after the car had pulled 1-3 m past the line; the plan then crept on toward
        # the last safe place (2 m before the first crossing) at 1-2 m/s while cars passed. It must stop where it
        # comfortably can and hold 0 there.
        self.run_stopped(lambda t: [], 3.0)                                # full stop, nothing coming: released
        s, v = self.stop['stop_s'] + 3.0, 2.0
        for k in range(10):
            t = 3.0 + 0.05 * k
            self.pl.lead_vehicle(t, [self.car_on(168, 75.0, t)], s, now=t, v_ego=v)  # 10 m/s, ~45 m off at 3 s
            self.pl.update_left_turns(s, t, v)
        self.assertEqual(self.lt['state'], 'yield')
        self.assertLess(self.lt['hold_s'], s + 2.0)                       # v^2 / (2 * 1.5) = 1.3 m on
        self.assertLess(self.lt['hold_s'], self.lt['inner_wait_s'] - 5.0)
        p = self.pl.plan(s, 0.0, v, None)
        self.assertLess(p['s'][-1], self.lt['hold_s'] + 0.3)                # never past the hold point

    def test_holds_zero_where_it_stopped_short_while_waiting(self):
        s = self.run_stopped(lambda t: [self.car_on(168, 45.0, t)], 3.0)
        self.assertEqual(self.lt['state'], 'yield')
        self.assertLess(max(self.pl.plan(s - 2.0, 0.0, 0.0, None)['v']), 0.05)  # 2 m short of the line: no creeping

    def test_waits_for_a_car_from_the_left(self):
        s = self.run_stopped(lambda t: [self.car_on(168, 45.0, t)], 3.0)  # past the 2 s full stop, car 15 m off at 3 s
        self.assertEqual(self.stop['state'], 'released')
        self.assertEqual(self.lt['state'], 'yield')
        self.assertLess(max(self.pl.plan(s, 0.0, 0.0, None)['v']), 0.05)  # held at the line

    def test_waits_for_a_car_from_the_right(self):
        self.run_stopped(lambda t: [self.car_on(166, 45.0, t)], 3.0)
        self.assertEqual(self.lt['state'], 'yield')

    def test_goes_when_nothing_comes(self):
        s = self.run_stopped(lambda t: [], 3.5)
        self.assertEqual(self.lt['state'], 'clear')
        self.assertGreater(self.pl.plan(s, 0.0, 0.0, None)['v'][20], 0.5)  # moving off

    def test_car_seen_after_going_stops_it_before_the_crossing_not_at_the_line(self):
        s = self.run_stopped(lambda t: [], 3.5) + 3.0  # went: 3 m past the line, then a car shows up on the main road
        for k in range(10):
            t = 3.5 + k * 0.05
            self.pl.lead_vehicle(t, [self.car_on(168, 40.0, k * 0.05)], s, now=t, v_ego=2.0)
            self.pl.update_left_turns(s, t, 2.0)
        self.assertEqual(self.lt['state'], 'yield')
        p = self.pl.plan(s, 0.0, 2.0, None)
        self.assertLess(float(p['s'][-1]), self.lt['inner_wait_s'] + 0.3)  # stops before the first crossing

    def test_committed_past_the_last_place_to_stop(self):
        self.run_stopped(lambda t: [], 3.5)
        s = self.lt['inner_wait_s'] + 1.0
        for k in range(10):
            t = 3.5 + k * 0.05
            self.pl.lead_vehicle(t, [self.car_on(168, 30.0, k * 0.05)], s, now=t, v_ego=3.0)
            self.pl.update_left_turns(s, t, 3.0)
        self.assertEqual(self.lt['state'], 'clear')  # never stops in the crossing lanes


class SimulationTest(unittest.TestCase):
    def test_lead_brakes_no_collision(self):
        if not (MAP / 'gps_alignment/trajectory_enu.csv').exists():
            self.skipTest('no map')
        from simulate_planner import run_episode
        opts = {'map': str(MAP), 'cfg': PlannerConfig().__dict__, 'duration_s': 15.0, 'dataset': '', 'trace': None,
                'perception': {'latency_s': 0.1, 'pos_std': 0.15, 'miss': 0.1, 'burst': 0.02, 'ghosts': 0.0}}
        for seed in range(3):
            _, _, m = run_episode(('lead_brakes', 1000 + seed, opts))
            self.assertEqual(m['collision'], 0)
            self.assertGreater(m['min_gap_m'], 0.5)


if __name__ == '__main__':
    unittest.main()


class LightMapperTest(unittest.TestCase):
    """tools/traffic_light_mapper.LightMapper: a light whose own box drops out must not take its neighbour's colour."""

    class Cam:  # pinhole looking along +x of os_sensor, image 1024 x 768
        k = np.array([[1000.0, 0, 512], [0, 1000.0, 384], [0, 0, 1]])

        def project(self, p):
            return (512 - 1000 * p[1] / p[0], 384 - 1000 * p[2] / p[0]) if p[0] > 1 else None

    def test_neighbour_box_not_taken(self):
        from traffic_light_mapper import LightMapper
        # two heads 1.3 m apart, 35 m ahead: ours (id 1) green, the neighbour (id 2) red; projections 25 px off
        pos = [(35.0, 0.0, 5.0), (35.0, -1.3, 5.0)]
        mp = LightMapper(self.Cam(), [1, 2], pos)
        proj = mp.project(np.eye(3), np.zeros(3))
        def box(i, colour):
            (u, v), _ = proj[i]
            return {'box': [u + 25 - 6, v - 14, u + 25 + 6, v + 14], 'colour': colour, 'stable': True}
        for k in range(6):
            mp.step(k * 0.033, proj, [box(1, 'green'), box(2, 'red')])
        self.assertEqual((mp.state[1]['colour'], mp.state[2]['colour']), ('green', 'red'))
        for k in range(6, 12):  # our weak green box drops out every other frame
            mp.step(k * 0.033, proj, [box(2, 'red')] + ([box(1, 'green')] if k % 2 else []))
            self.assertEqual(mp.state[1]['colour'], 'green')
