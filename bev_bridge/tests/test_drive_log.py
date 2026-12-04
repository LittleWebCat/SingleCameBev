"""The per-tick drive log: the file we will tune steering and speed from.

A tuning log that quietly writes 0 where it meant "unknown", or that stops at the first OSError and
takes the car with it, is worse than no log. Both are tested here.
"""
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bridge_core import DriveLog, PedalPI


class DriveLogTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.path = os.path.join(self.dir, 'drive.csv')

    def rows(self):
        with open(self.path) as f:
            return [l.rstrip('\n').split(',') for l in f]

    def test_header_matches_columns(self):
        log = DriveLog(self.path); log.close()
        self.assertEqual(self.rows()[0], list(DriveLog.COLUMNS))

    def test_unknown_is_EMPTY_not_zero(self):
        """A 0 that means 'no telemetry' is indistinguishable from a wheel that is straight."""
        log = DriveLog(self.path)
        log.write(10.0, meas_deg=None, sent_deg=0.0)
        log.close()
        r = dict(zip(DriveLog.COLUMNS, self.rows()[1]))
        self.assertEqual(r['meas_deg'], '', 'unknown must be empty')
        self.assertEqual(r['sent_deg'], '0', 'a real zero must still be written')

    def test_time_is_relative_to_the_first_tick(self):
        log = DriveLog(self.path)
        log.write(1000.0); log.write(1000.05); log.close()
        self.assertEqual(self.rows()[1][0], '0')
        self.assertAlmostEqual(float(self.rows()[2][0]), 0.05, places=4)

    def test_booleans_are_one_and_zero(self):
        log = DriveLog(self.path)
        log.write(1.0, ready=True, engaged=False); log.close()
        r = dict(zip(DriveLog.COLUMNS, self.rows()[1]))
        self.assertEqual((r['ready'], r['engaged']), ('1', '0'))

    def test_an_unwritable_path_does_not_raise(self):
        """Logging must never be able to stop the car."""
        log = DriveLog(os.path.join(self.dir, 'nope', 'drive.csv'))
        self.assertIsNotNone(log.failed)
        self.assertFalse(log.write(1.0))          # returns False, does not raise
        log.close()

    def test_null_logger_is_a_working_noop(self):
        log = DriveLog()
        self.assertFalse(log.write(1.0))
        self.assertEqual(log.rows, 0)
        log.close()

    def test_every_column_is_reachable(self):
        """Guards against a column that nothing ever fills -- a header lying about what was logged."""
        log = DriveLog(self.path)
        log.write(1.0, **{c: 1.0 for c in DriveLog.COLUMNS if c != 't_s'})
        log.close()
        self.assertNotIn('', self.rows()[1], 'a column was declared but never written')


class PedalTermsTests(unittest.TestCase):
    """The PI split. Without it you cannot tell a small feedforward from a clamped integral."""

    def test_terms_decompose_the_output(self):
        pi = PedalPI(kp=.15, ki=.05, limit=.5, ff=.02)
        out = pi.update(4.5, 3.0, .05)
        t = pi.terms
        self.assertAlmostEqual(t['err'], 1.5, places=6)
        self.assertAlmostEqual(t['ff'], .02 * 4.5, places=6)
        self.assertAlmostEqual(t['p'], .15 * 1.5, places=6)
        self.assertAlmostEqual(out, t['ff'] + t['p'] + t['i'], places=6)

    def test_saturation_is_flagged(self):
        pi = PedalPI(kp=5.0, ki=.05, limit=.2, ff=.02)
        pi.update(10.0, 0.0, .05)
        self.assertTrue(pi.terms['sat'], 'a pinned pedal must be visible in the log')

    def test_reset_clears_the_terms_too(self):
        pi = PedalPI()
        pi.update(4.5, 3.0, .05)
        pi.reset()
        self.assertEqual(pi.terms['i'], 0.)
        self.assertEqual(pi.terms['err'], 0.)


if __name__ == '__main__':
    unittest.main()


class AuxTelemetryTests(unittest.TestCase):
    """Fields 10-12: the 0x742 AUX frame -- what the board is ASKING FOR.

    The pairing rule matters more than the parse. adapter_esp only emits these when 0x742's
    counter matches 0x741's, so a stale torque value can never be attributed to a newer state;
    when it cannot pair it emits EMPTY. Empty must survive as None all the way to the log.
    """

    def link(self):
        from unittest.mock import Mock
        from dbw_serial import DBW
        d = object.__new__(DBW)
        # A port that yields nothing: drain() appends to _rx, so the test feeds _rx directly.
        d.ser = Mock(); d.ser.read.return_value = b''
        d._rx = ''; d.failed = False
        d.meas_deg = d.meas_mph = d.fw_sp_deg = d.meas_mono = None
        d.engaged = False; d.telem_lines = d.telem_bad = 0
        d.steer_out = d.fw_pedal = d.steer_err = None
        return d

    def feed(self, d, line):
        d._rx = line + '\n'
        d.poll(now_mono=1.0)

    def test_aux_fields_are_parsed(self):
        d = self.link()
        self.feed(d, 'T,100,2.20,0.00,1,2.20,0,0,230,A,137,0.086,1.25')
        self.assertEqual(d.steer_out, 137.0)
        self.assertEqual(d.fw_pedal, 0.086)
        self.assertEqual(d.steer_err, 1.25)

    def test_unpaired_aux_stays_none_not_zero(self):
        """A 0 would claim 'no torque was asked for'. That is a different statement from 'unknown'."""
        d = self.link()
        self.feed(d, 'T,100,2.20,0.00,1,2.20,0,0,230,A,137,0.086,1.25')
        self.feed(d, 'T,150,2.20,0.00,1,2.20,0,0,230,A,,,')
        self.assertIsNone(d.steer_out)
        self.assertIsNone(d.fw_pedal)
        self.assertIsNone(d.steer_err)

    def test_negative_values_survive(self):
        d = self.link()
        self.feed(d, 'T,200,2.20,0.00,1,2.20,0,0,230,D,-84,-0.150,-0.60')
        self.assertEqual((d.steer_out, d.fw_pedal, d.steer_err), (-84.0, -0.15, -0.6))

    def test_old_firmware_without_aux_still_parses(self):
        """9-field lines predate 0x742. The telemetry that matters must keep working."""
        d = self.link()
        self.feed(d, 'T,100,2.20,5.00,1,2.20,0,0,230')
        self.assertEqual(d.meas_deg, 2.20)
        self.assertEqual(d.meas_mph, 5.00)
        self.assertIsNone(d.steer_out)

    def test_aux_reaches_the_log_as_empty_when_unknown(self):
        import tempfile, os
        path = os.path.join(tempfile.mkdtemp(), 'drive.csv')
        log = DriveLog(path)
        log.write(1.0, fw_steer_out=None, fw_pedal=0.0)
        log.close()
        with open(path) as f:
            row = dict(zip(DriveLog.COLUMNS, f.read().splitlines()[1].split(',')))
        self.assertEqual(row['fw_steer_out'], '', 'unknown torque must not become 0')
        self.assertEqual(row['fw_pedal'], '0', 'a real zero pedal must still be written')
