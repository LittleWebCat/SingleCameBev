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
