"""tools/speed_status.py: the speed-only planner output the DBW bridge reads (mila_run.py --speed-only)."""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
try:
    from speed_status import status_from_plan  # noqa: E402 (imports rclpy: source ROS Jazzy first)
except ImportError as error:  # pragma: no cover
    status_from_plan = None
    SKIP = f'ROS not sourced ({error})'
else:
    SKIP = None

BRIDGE = Path.home() / 'SingleCameraBev_bridge/bev_bridge'


def planner_state(stamp=100.0, v=(4.0, 4.0, 3.0, 0.0), mode='cruise', **changes):
    fields = {'stamp': stamp, 'mode': mode, 'measured': {'vx': 3.9}, 'lateral_error': 0.2, 'heading_error': 0.01,
              'plan': {'t': [0.0, 1.0, 2.0, 3.0], 'v': list(v)}}
    fields.update(changes)
    return fields


@unittest.skipIf(SKIP, SKIP)
class SpeedStatusTest(unittest.TestCase):
    def test_speed_one_second_ahead_and_no_steering(self):
        out = status_from_plan(planner_state(v=(4.0, 3.0, 2.0, 0.0)), 100.1, 1.0, 0.5)
        self.assertAlmostEqual(out['target_speed_mps'], 2.9)  # plan at 0.1 + 1.0 s
        self.assertEqual(out['steering_rad'], 0.0)
        self.assertTrue(out['speed_only'] and out['tracking_valid'])
        self.assertEqual(out['source_stamp_ns'], 100_000_000_000)
        self.assertEqual((out['lateral_error_m'], out['heading_error_rad']), (0.2, 0.01))

    def test_waiting_plan_sends_zero(self):
        out = status_from_plan(planner_state(v=(0.0, 0.0, 0.0, 0.0), mode='yield_cross_traffic'), 100.1, 1.0, 0.5)
        self.assertEqual(out['target_speed_mps'], 0.0)

    def test_stale_plan_sends_zero(self):
        self.assertEqual(status_from_plan(planner_state(), 101.0, 1.0, 0.5)['target_speed_mps'], 0.0)

    def test_off_route_is_not_valid(self):
        out = status_from_plan({'stamp': 100.0, 'mode': 'off_route', 'plan': None, 'measured': None}, 100.1, 1.0, 0.5)
        self.assertFalse(out['tracking_valid'])
        self.assertEqual(out['target_speed_mps'], 0.0)

    @unittest.skipUnless((BRIDGE / 'bridge_core.py').exists(), 'no DBW bridge checkout')
    def test_the_bridge_accepts_it(self):
        sys.path.insert(0, str(BRIDGE))
        from bridge_core import InputGate
        gate = InputGate()
        out = status_from_plan(planner_state(), 100.1, 1.0, 0.5)
        self.assertTrue(gate.receive(json.dumps(out), 50.0, 100_100_000_000), gate.reason)
        self.assertAlmostEqual(gate.target.speed_mps, 3.9)
        off = status_from_plan({'stamp': 100.2, 'mode': 'off_route', 'plan': None}, 100.3, 1.0, 0.5)
        self.assertFalse(gate.receive(json.dumps(off), 50.2, 100_300_000_000))  # off the route: the bridge stops


if __name__ == '__main__':
    unittest.main()
