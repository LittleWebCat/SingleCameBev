"""A one-frame false obstacle must not lock a closed-loop plan into a stop.

2026-11-30 drive: one 'person at 0 m' frame 32 m before the 763 m stop sign (8 mph, nothing ahead) planned a stop at
-6.5 m/s^2. The next plans had no object, but each started from the previous plan's first acceleration and the comfort
jerk limit (1 m/s^3) only let that brake release slowly, so they kept braking to 0 for ~5 s -- with DBW, a sudden stop.
planner_core now carries at most comfort_decel_mps2 into a plan; urgent braking is not jerk-limited, so a real reason
still brakes hard at once.

  /usr/bin/python3 -m unittest tests/test_plan_continuity.py
"""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from planner_core import PlannerConfig, RoutePlanner
from route_geometry import Route

DT = .05            # planner cycle (20 Hz)
CAP = 5.3645        # 12 mph, as run on 2026-11-30; with --dbw, --continuity-mps = the cap
CAR = 3.6           # 8 mph: the driver keeps going (shadow mode)


def drive(lead_at):
    """Cycle the real RoutePlanner like tools/route_planner.py with --dbw continuity, the car steady at 8 mph.
    lead_at(k) -> lead tuple or None. Returns the speed 1 s ahead in each plan (what the DBW bridge commands)."""
    xs = np.arange(0, 400, 1.0)
    planner = RoutePlanner(Route(np.c_[xs, np.zeros_like(xs), np.zeros_like(xs)]), [],
                           PlannerConfig(track_objects=False, max_speed_mps=CAP))
    last, s, commanded = None, 20., []
    for k in range(80):
        t = k * DT
        v0 = CAR
        if last is not None:  # route_planner.py: continue the previous plan within --continuity-mps of the measurement
            v_prev = float(np.interp(t - last[0], last[1], last[2]))
            if abs(v_prev - CAR) <= CAP:
                v0 = v_prev
        p = planner.plan(s, 0., v0, lead_at(k))
        last = (t, np.asarray(p['t']), np.asarray(p['v']))
        commanded.append(float(np.interp(1.0, p['t'], p['v'])))
        s += CAR * DT
    return commanded


class PhantomStopTests(unittest.TestCase):
    def test_one_frame_phantom_is_dropped(self):
        commanded = drive(lambda k: (0., 0., 'person') if k == 20 else None)
        self.assertLess(commanded[20], 1.)                 # the phantom frame itself plans a stop
        self.assertGreater(min(commanded[21:]), 3.)        # the next plan is back near 8 mph (was ~0 for 5 s)

    def test_a_real_person_still_stops_the_plan(self):
        commanded = drive(lambda k: (0., 0., 'person') if k >= 20 else None)
        self.assertLess(max(commanded[20:]), .5)           # stays stopped while the person is there

    def test_urgent_braking_is_still_immediate(self):
        """A car stopped 3 m ahead appears: every plan while it is there brakes beyond comfort from its first step."""
        xs = np.arange(0, 400, 1.0)
        planner = RoutePlanner(Route(np.c_[xs, np.zeros_like(xs), np.zeros_like(xs)]), [],
                               PlannerConfig(track_objects=False, max_speed_mps=CAP))
        planner.plan(20., 0., CAR, None)
        for k in range(5):
            p = planner.plan(20. + k * .1, 0., CAR, (3. - k * .1, 0., 'car'))
            self.assertLess(p['ax'][0], -PlannerConfig().comfort_decel_mps2)


if __name__ == '__main__':
    unittest.main()
