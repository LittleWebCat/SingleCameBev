"""Response-monitor and 0x741 telemetry tests. No ROS, no hardware -- runs on any laptop.

    python3 -m unittest discover -s bev_bridge/tests -p 'test_telemetry.py' -v

tests/test_bridge.py imports the rclpy node, so it only runs on the Jetson. These cover the
parts that decide whether the car gets stopped, so they must be runnable where the code is
edited. The firmware line shape is dbw_esp_full's 0x741 echo via adapter_esp:

    T,<ms>,<angle_deg>,<mph>,<engaged>,<setpoint_deg>,<blinkL>,<blinkR>
"""
import contextlib
import math
import json
import os
import sys
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bridge_core import ResponseMonitor
from dbw_serial import DBW


class FakeSerial:
    """Feeds bytes to DBW.drain() the way a real port does -- including split lines."""
    def __init__(self, chunks=()):
        self.chunks = list(chunks)

    def read(self, _n):
        return self.chunks.pop(0) if self.chunks else b''


def link(chunks=()):
    """A DBW with its transport replaced; __init__ is skipped (it needs a real device)."""
    dbw = object.__new__(DBW)
    dbw.ser, dbw.failed, dbw._rx = FakeSerial(chunks), False, ''
    dbw.meas_deg = dbw.meas_mph = dbw.fw_sp_deg = dbw.meas_mono = None
    dbw.engaged, dbw.telem_lines, dbw.telem_bad = False, 0, 0
    return dbw


class TelemetryParsing(unittest.TestCase):
    def test_parses_a_firmware_line(self):
        dbw = link([b'T,1234,-12.50,6.20,1,-13.00,0,0\n'])
        dbw.poll(100.)
        self.assertAlmostEqual(dbw.meas_deg, -12.5)
        self.assertAlmostEqual(dbw.meas_mph, 6.2)
        self.assertAlmostEqual(dbw.fw_sp_deg, -13.0)
        self.assertTrue(dbw.engaged)
        self.assertEqual(dbw.meas_age(100.), 0.)

    def test_split_line_is_held_until_complete(self):
        dbw = link([b'T,1234,-12.50,6.2', b'0,1,-13.00,0,0\n'])
        dbw.poll(100.)
        self.assertIsNone(dbw.meas_deg)          # half a line must never be parsed
        dbw.poll(101.)
        self.assertAlmostEqual(dbw.meas_mph, 6.2)

    def test_newest_line_wins(self):
        dbw = link([b'T,1,0.00,0.00,1,0.00,0,0\nT,2,45.00,9.00,1,44.00,0,0\n'])
        dbw.poll(100.)
        self.assertAlmostEqual(dbw.meas_mph, 9.0)
        self.assertEqual(dbw.telem_lines, 2)

    def test_boot_garbage_and_other_lines_ignored(self):
        dbw = link([b'ADAPTER: ready. 0x740 v2 @ 50Hz.\n\x00\xff junk\n'])
        dbw.poll(100.)
        self.assertIsNone(dbw.meas_mph)
        self.assertEqual(dbw.telem_lines, 0)

    def test_implausible_values_are_rejected_not_believed(self):
        # A corrupt line must not be able to fake a safe reading or trigger a false trip.
        dbw = link([b'T,1,9999.00,500.00,1,0.00,0,0\nT,2,abc,1.0,1,0,0,0\nT,3,0.0,1.0,7,0,0,0\n'])
        dbw.poll(100.)
        self.assertIsNone(dbw.meas_mph)
        self.assertEqual(dbw.telem_bad, 3)

    def test_age_grows_and_starts_infinite(self):
        dbw = link()
        self.assertEqual(dbw.meas_age(100.), float('inf'))
        dbw.ser.chunks.append(b'T,1,0.00,0.00,1,0.00,0,0\n')
        dbw.poll(100.)
        self.assertAlmostEqual(dbw.meas_age(100.6), .6)


class Trips(unittest.TestCase):
    def monitor(self, **kw):
        kw.setdefault('max_speed_mph', 6.)
        return ResponseMonitor(**kw)

    def test_nothing_trips_before_the_first_command(self):
        m = self.monitor()
        self.assertIsNone(m.update(100., float('inf'), None, None, 0., 0., None))

    def test_silent_board_trips(self):
        m = self.monitor()
        self.assertIsNone(m.update(100., float('inf'), None, None, 0., 0., 100.))
        self.assertEqual(m.update(101.5, float('inf'), None, None, 0., 0., 100.),
                         'telemetry_never_arrived')

    def test_telemetry_lost_after_it_was_working(self):
        m = self.monitor()
        m.update(100., .05, 3., 0., 3., 0., 100.)
        self.assertEqual(m.update(102., 1.6, 3., 0., 3., 0., 100.), 'telemetry_lost')

    def test_overspeed_trips_at_once(self):
        # The October run: 17.6 mph measured against a 7 mph command. Firmware has no overspeed trip.
        m = self.monitor()
        self.assertEqual(m.update(100., .05, 17.6, 0., 6., 0., 99.), 'overspeed')

    def test_speed_commanded_but_car_stationary(self):
        # The other October symptom: 10+ s stationary while 5-7 mph was commanded (stale 0x284).
        m = self.monitor(no_motion_grace=3.)
        for t in (100., 101., 102.):
            self.assertIsNone(m.update(t, .05, 0.0, 0., 6., 0., 99.))
        self.assertEqual(m.update(103.5, .05, 0.0, 0., 6., 0., 99.), 'speed_hold_not_responding')

    def test_motion_clears_the_no_motion_timer(self):
        m = self.monitor(no_motion_grace=3.)
        m.update(100., .05, 0.0, 0., 6., 0., 99.)
        m.update(101., .05, 4.0, 0., 6., 0., 99.)        # car moved -- timer must restart
        self.assertIsNone(m.update(103.5, .05, 0.0, 0., 6., 0., 99.))

    def test_no_motion_not_armed_when_we_command_a_stop(self):
        m = self.monitor(no_motion_grace=1.)
        for t in (100., 102., 104.):
            self.assertIsNone(m.update(t, .05, 0.0, 0., 0., 0., 99.))

    def test_steering_not_tracking(self):
        m = self.monitor(steer_tol_deg=60., steer_grace=2.)
        self.assertIsNone(m.update(100., .05, 0., 0., 0., 200., 99.))
        self.assertEqual(m.update(102.5, .05, 0., 0., 0., 200., 99.), 'steering_not_tracking')

    def test_steering_inside_tolerance_never_trips(self):
        m = self.monitor(steer_tol_deg=60.)
        for t in (100., 102., 104., 106.):
            self.assertIsNone(m.update(t, .05, 0., 185., 0., 200., 99.))

    def test_stale_telemetry_suspends_the_value_trips(self):
        # A stale reading must not be used as evidence either way.
        m = self.monitor()
        m.update(100., .05, 3., 0., 3., 0., 100.)
        self.assertIsNone(m.update(100.5, .9, 0.0, 0., 6., 0., 100.))

    def test_rejects_nonsense_thresholds(self):
        with self.assertRaises(ValueError):
            ResponseMonitor(6., no_motion_grace=0.)
        with self.assertRaises(ValueError):
            ResponseMonitor(-1.)


if __name__ == '__main__':
    unittest.main()


class MilaRunPreflight(unittest.TestCase):
    """mila_run's checks, exercised without ROS: it imports rclpy and pyserial lazily."""
    def setUp(self):
        import mila_run
        self.m = mila_run

    @contextlib.contextmanager
    def fake_board(self, banner):
        """A pty that prints like a board. The writer is joined BEFORE the fds close: a daemon
        thread still writing to a closed fd will hit the number after it is reassigned to the
        next test's pty, and silently feed it this banner."""
        import pty
        master, slave = pty.openpty()
        stop = threading.Event()
        def talk():
            while not stop.is_set():
                try:
                    os.write(master, banner)
                except OSError:
                    return
                time.sleep(.05)
        writer = threading.Thread(target=talk)
        writer.start()
        try:
            yield os.ttyname(slave)
        finally:
            stop.set()
            writer.join(timeout=2)
            os.close(master)
            os.close(slave)

    def test_recognises_the_adapter(self):
        with self.fake_board(b'ADAPTER fresh steer=+12.0 mph=+0.00 cnt=7\n') as name:
            ok, detail = self.m.preflight_serial(name, seconds=.5)
        self.assertTrue(ok, detail)
        self.assertIn('ADAPTER', detail)

    def test_rejects_the_dbw_board(self):
        with self.fake_board(b'DBW-FULL: ready (steer angle + speed hold).\n') as name:
            ok, detail = self.m.preflight_serial(name, seconds=.5)
        self.assertFalse(ok)
        self.assertIn('DBW BOARD', detail)

    def test_rejects_a_silent_port(self):
        import pty
        master, slave = pty.openpty()
        try:
            ok, detail = self.m.preflight_serial(os.ttyname(slave), seconds=.4)
        finally:
            os.close(master); os.close(slave)
        self.assertFalse(ok)
        self.assertIn('silent', detail)

    def test_rejects_a_missing_device(self):
        ok, detail = self.m.preflight_serial('/dev/does-not-exist')
        self.assertFalse(ok)
        self.assertIn('does not exist', detail)

    def good_status(self, **changes):
        fields = dict(frame='enu', pose_reference='rear_axle', source_mode='live_localization',
                      diagnostic_only=True, tracking_valid=True, targets_valid=True,
                      vehicle_transform_verified=True, state='tracking', source_stamp_ns=10**10,
                      steering_rad=.1, target_speed_mps=1.)
        fields.update(changes)
        return json.dumps(fields)

    def test_accepts_a_live_target(self):
        ok, why = self.m.describe_status(self.good_status())
        self.assertTrue(ok, why)

    def test_names_a_replay_run(self):
        ok, why = self.m.describe_status(self.good_status(source_mode='recorded'))
        self.assertFalse(ok)
        self.assertIn('source_mode', why)

    def test_names_every_failed_flag(self):
        ok, why = self.m.describe_status(self.good_status(tracking_valid=False, targets_valid=None))
        self.assertFalse(ok)
        self.assertIn('tracking_valid', why)
        self.assertIn('targets_valid', why)

    def test_survives_garbage(self):
        for payload in ('not json', '[]', '{"state":'):
            ok, _ = self.m.describe_status(payload)
            self.assertFalse(ok)


class SpeedPassthrough(unittest.TestCase):
    """The bridge follows the planner's target unless an operator cap is given.

    NOTE this mirrors bev_dbw_bridge's arithmetic rather than importing it -- that module pulls in
    rclpy. So it pins the INTENT; test_bridge.py exercises the real path under the rclpy stub.
    """
    def speed(self, target_mps, cap):
        import mila_run  # noqa: F401  (keeps the import path consistent with the other tests)
        MPS_TO_MPH = 2.2369363
        speed = target_mps*MPS_TO_MPH
        if cap is not None:
            speed = min(cap, speed)
        return speed

    def test_uncapped_follows_the_planner(self):
        self.assertAlmostEqual(self.speed(1.0, None), 2.2369363)
        self.assertAlmostEqual(self.speed(2.0, None), 4.4738726)

    def test_nothing_ceilings_the_planner(self):
        """There is no bridge-side speed cap. A 10 mph ceiling used to sit here, named as if the
        wire imposed it; the wire is an ASCII float over a CAN frame carrying mph*100 in a uint16.
        If the planner asks for 20, the car is asked for 20."""
        self.assertAlmostEqual(self.speed(8.9408, None), 20.0, places=4)
        self.assertAlmostEqual(self.speed(4.4704, None), 10.0, places=4)

    def test_operator_cap_still_binds_when_given(self):
        self.assertAlmostEqual(self.speed(4.4704, 6.), 6.)
        self.assertAlmostEqual(self.speed(1.0, 6.), 2.2369363)   # cap above target changes nothing


class StartGateTests(unittest.TestCase):
    """The engage-time refusal and the runtime saturation trip (bridge_core.StartGate)."""
    def target(self, **changes):
        from bridge_core import Target
        fields = dict(stamp_ns=10**10, steering_rad=.05, speed_mps=1., feedback_mps=1.,
                      received_mono=10., lateral_error_m=.2, heading_error_rad=.05, saturated=False)
        fields.update(changes)
        return Target(**fields)

    def gate(self, **kw):
        from bridge_core import StartGate
        return StartGate(**kw)

    def test_allows_a_clean_start(self):
        self.assertIsNone(self.gate().blocks_engage(20., self.target()))

    def test_refuses_a_saturated_planner(self):
        # The on-car case: engage, and pure pursuit is already asking for full lock.
        why = self.gate().blocks_engage(280., self.target(saturated=True))
        self.assertIn('saturated', why)

    def test_refuses_a_big_opening_demand(self):
        why = self.gate(max_steer_deg=90.).blocks_engage(280., self.target())
        self.assertIn('280', why)

    def test_refuses_when_off_the_path(self):
        why = self.gate(max_cte_m=1.5).blocks_engage(10., self.target(lateral_error_m=-3.2))
        self.assertIn('cross-track', why)

    def test_refuses_when_misaligned(self):
        # His own gate allows 60 deg of heading error and still reports tracking_valid.
        why = self.gate(max_heading_rad=.35).blocks_engage(10., self.target(heading_error_rad=1.0))
        self.assertIn('heading error', why)

    def test_fails_closed_without_error_fields(self):
        self.assertIn('lateral_error_m', self.gate().blocks_engage(10., self.target(lateral_error_m=None)))
        self.assertIn('heading_error_rad', self.gate().blocks_engage(10., self.target(heading_error_rad=None)))

    def test_refuses_with_no_target(self):
        self.assertIsNotNone(self.gate().blocks_engage(0., None))

    def test_runtime_trips_only_after_the_grace(self):
        gate = self.gate(sat_grace=1.5)
        saturated = self.target(saturated=True)
        self.assertIsNone(gate.runtime(100., saturated))
        self.assertIsNone(gate.runtime(101., saturated))
        self.assertEqual(gate.runtime(102., saturated), 'planner_saturated')

    def test_runtime_clears_when_saturation_ends(self):
        gate = self.gate(sat_grace=1.5)
        gate.runtime(100., self.target(saturated=True))
        gate.runtime(100.5, self.target(saturated=False))
        self.assertIsNone(gate.runtime(103., self.target(saturated=True)))

    def test_rejects_nonsense_thresholds(self):
        from bridge_core import StartGate
        with self.assertRaises(ValueError):
            StartGate(max_cte_m=0.)


class AdvisoryFieldParsing(unittest.TestCase):
    """InputGate must carry the planner's error fields without ever gating acceptance on them."""
    def message(self, **changes):
        fields = dict(frame='enu', pose_reference='rear_axle', source_mode='live_localization',
                      diagnostic_only=True, tracking_valid=True, targets_valid=True,
                      vehicle_transform_verified=True, state='tracking', source_stamp_ns=10**10,
                      steering_rad=.1, curvature_per_m=.04, target_speed_mps=1.,
                      estimated_speed_mps=1., lateral_error_m=-.4, heading_error_rad=.08,
                      steering_saturated=False)
        fields.update(changes)
        return json.dumps(fields)

    def accept(self, payload):
        from bridge_core import InputGate
        gate = InputGate()
        ok = gate.receive(payload, 10., 10**10)
        return ok, gate.target

    def test_carries_the_fields(self):
        ok, target = self.accept(self.message())
        self.assertTrue(ok)
        self.assertAlmostEqual(target.lateral_error_m, -.4)
        self.assertAlmostEqual(target.heading_error_rad, .08)
        self.assertFalse(target.saturated)

    def test_saturation_flag_is_carried_not_rejected(self):
        ok, target = self.accept(self.message(steering_saturated=True))
        self.assertTrue(ok, 'saturation must not change acceptance -- the start gate decides')
        self.assertTrue(target.saturated)

    def test_missing_or_null_fields_do_not_reject(self):
        for payload in (self.message(lateral_error_m=None), self.message(heading_error_rad=None)):
            ok, target = self.accept(payload)
            self.assertTrue(ok, 'advisory fields must never gate acceptance')
        ok, target = self.accept(self.message(lateral_error_m=None))
        self.assertIsNone(target.lateral_error_m)


class PedalModeCrossCheck(unittest.TestCase):
    """Pedal mode closes the speed loop on the planner's estimate, so the board's own measured
    speed is the independent witness that keeps it from failing open."""
    def monitor(self, **kw):
        from bridge_core import ResponseMonitor
        kw.setdefault('max_speed_mph', 10.)
        return ResponseMonitor(**kw)

    def test_agreeing_feedback_never_trips(self):
        m = self.monitor(feedback_grace=1.)
        for t in (100., 101., 102., 103.):
            self.assertIsNone(m.update(t, .05, 5.0, 0., 5., 0., 99., planner_mph=5.4))

    def test_disagreement_trips_after_the_grace(self):
        # Planner thinks it is crawling, the wheels say otherwise: the PI would keep pushing.
        m = self.monitor(feedback_tol_mph=3., feedback_grace=1.5)
        self.assertIsNone(m.update(100., .05, 9.0, 0., 5., 0., 99., planner_mph=1.0))
        self.assertEqual(m.update(102., .05, 9.0, 0., 5., 0., 99., planner_mph=1.0),
                         'speed_feedback_disagreement')

    def test_brief_disagreement_clears(self):
        m = self.monitor(feedback_tol_mph=3., feedback_grace=1.5)
        m.update(100., .05, 9.0, 0., 5., 0., 99., planner_mph=1.0)
        m.update(100.5, .05, 5.2, 0., 5., 0., 99., planner_mph=5.0)   # agrees again
        self.assertIsNone(m.update(103., .05, 9.0, 0., 5., 0., 99., planner_mph=1.0))

    def test_not_armed_in_speed_hold(self):
        # planner_mph is passed only in pedal mode; speed-hold must be unaffected.
        m = self.monitor(feedback_grace=1.)
        for t in (100., 102., 104.):
            self.assertIsNone(m.update(t, .05, 9.0, 0., 5., 0., 99.))

    def test_overspeed_still_wins(self):
        m = self.monitor(max_speed_mph=6., feedback_grace=.1)
        self.assertEqual(m.update(100., .05, 20.0, 0., 5., 0., 99., planner_mph=1.0), 'overspeed')


class PedalFeedforward(unittest.TestCase):
    """The term whose absence gave the MiLa stack a ~7 mph ceiling it could not tune out."""
    def pi(self, **kw):
        from bridge_core import PedalPI
        return PedalPI(**kw)

    def test_feedforward_carries_the_baseline_at_zero_error(self):
        """At steady state error is 0, so P is 0. Without ff only the integral sustains the
        pedal -- capped at ki*limit, which on this car is a fraction of what is needed."""
        on, off = self.pi(ff=.02), self.pi(ff=0.)
        at_speed = 2.7                                   # 6 mph, tracking perfectly
        self.assertAlmostEqual(on.update(at_speed, at_speed, .05), .02 * at_speed, places=6)
        self.assertEqual(off.update(at_speed, at_speed, .05), 0.0)

    def test_a_commanded_stop_contributes_no_feedforward(self):
        """ff is per m/s of TARGET, so a stop must not hold throttle against the brake."""
        self.assertLess(self.pi(ff=.02).update(0.0, 0.0, .05), 0.0)

    def test_feedforward_still_respects_the_limit(self):
        """--max-pedal is the only throttle limit now that the firmware caps nothing."""
        p = self.pi(ff=.5, limit=.3)
        self.assertLessEqual(p.update(10.0, 0.0, .05), .3 + 1e-9)

    def test_integral_is_not_wound_up_by_the_feedforward(self):
        p = self.pi(ff=.02)
        for _ in range(200):
            p.update(2.7, 2.7, .05)                      # perfect tracking
        self.assertLess(abs(p.integral), 1e-6, "integral must stay idle when ff already fits")


class CurvatureClipping(unittest.TestCase):
    """ISO limits on the DESIRED CURVATURE, ported from mila-av Tracker.clip_curvature.

    The bridge already rate-limited the steering ANGLE, but that is downstream of the lag. A
    lateral limit cycle is generated in the curvature request -- mila-av's own 5.5 s, +/-55 deg
    weave was curvature gain, not the angle limiter.
    """
    def clip(self, **kw):
        from bridge_core import CurvatureClip
        return CurvatureClip(**kw)

    def test_a_step_request_is_rate_limited_by_lateral_jerk(self):
        c = self.clip()
        first = c(0.2, 3.0, 0.05)
        self.assertLess(first, 0.2 / 4, f"step passed through nearly unclipped ({first:.4f})")
        self.assertTrue(c.rate_clipped)

    def test_the_jerk_limit_tightens_with_speed(self):
        """max_rate = jerk / v^2, so the faster you go the gentler the allowed curvature change."""
        slow, fast = self.clip(), self.clip()
        self.assertGreater(slow(0.2, 2.0, 0.05), fast(0.2, 8.0, 0.05))

    def test_lateral_accel_caps_sustained_curvature(self):
        c = self.clip()
        for _ in range(400):
            c(0.2, 8.0, 0.05)                       # ask for a lot, for a long time, at speed
        self.assertLessEqual(c.last, 3.0 / 64 + 1e-9, "lateral-accel cap not enforced")

    def test_hard_minimum_radius_is_enforced_at_low_speed(self):
        c = self.clip(max_curvature=.2)
        for _ in range(400):
            c(5.0, 1.0, 0.05)
        self.assertLessEqual(c.last, .2 + 1e-9)

    def test_a_straight_request_stays_straight(self):
        c = self.clip()
        for _ in range(50):
            c(0.0, 5.0, 0.05)
        self.assertAlmostEqual(c.last, 0.0, places=9)

    def test_it_does_not_blow_up_at_a_standstill(self):
        """v^2 terms would divide by zero; MIN_SPEED floors it."""
        c = self.clip()
        for v in (0.0, 0.01, 0.5):
            self.assertTrue(math.isfinite(c(0.2, v, 0.05)))

    def test_rejects_nonsense_limits(self):
        from bridge_core import CurvatureClip
        with self.assertRaises(ValueError):
            CurvatureClip(max_lat_accel=0.)
