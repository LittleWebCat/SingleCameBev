"""Transport-independent validation and deadman state for the vehicle bridge.

No ROS imports, device access or commands. Clock arguments are explicit so the
same checks can be exercised without an adapter or a running vehicle.
"""
from dataclasses import dataclass
import json
import math


def number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError('expected a numeric value')
    if not math.isfinite(value):
        raise ValueError('expected a finite value')
    return float(value)


def optional_number(value):
    """A finite number, or None. Never raises: these fields are advisory, not gating."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('duplicate JSON key')
        result[key] = value
    return result


@dataclass(frozen=True)
class Target:
    stamp_ns: int
    steering_rad: float
    speed_mps: float
    feedback_mps: float
    received_mono: float
    # Advisory, for StartGate only. The planner publishes all three; they never gate acceptance,
    # so a planner that omits them is still driven, it just cannot be start-checked.
    lateral_error_m: float = None
    heading_error_rad: float = None
    saturated: bool = False


class InputGate:
    def __init__(self, cmd_timeout=.3, engage_timeout=.3, source_timeout=.5,
                 source='steering_rad', wheelbase=2.7):
        for value in (cmd_timeout, engage_timeout, source_timeout, wheelbase):
            if number(value) <= 0:
                raise ValueError('timeouts and wheelbase must be positive')
        if source not in ('steering_rad', 'curvature'):
            raise ValueError('unsupported target source')
        self.cmd_timeout, self.engage_timeout = cmd_timeout, engage_timeout
        self.source_timeout, self.source, self.wheelbase = source_timeout, source, wheelbase
        self.target = None
        self.last_stamp_ns = 0
        self.engage_rx = None
        self.release_required = True
        self.reason = 'waiting_for_live_target_and_release'
        self.clock_fault = False
        self.last_clock = None

    def invalidate(self, reason):
        self.target = None
        self.engage_rx = None
        self.release_required = True
        self.reason = reason
        return False

    def observe_clock(self, mono, ros_ns):
        if not math.isfinite(mono) or not isinstance(ros_ns, int) or ros_ns <= 0:
            self.clock_fault = True
        if self.last_clock is not None:
            previous_mono, previous_ros = self.last_clock
            drift = (ros_ns-previous_ros)/1e9-(mono-previous_mono)
            if mono < previous_mono or ros_ns < previous_ros or abs(drift) > .2:
                self.clock_fault = True
        self.last_clock = mono, ros_ns
        if self.clock_fault:
            return self.invalidate('clock_jump_restart_required')
        return True

    def receive(self, payload, mono, ros_ns):
        if not self.observe_clock(mono, ros_ns):
            return False
        try:
            fields = json.loads(payload, object_pairs_hook=unique_object)
            if not isinstance(fields, dict):
                raise ValueError('JSON must be an object')
            for key in ('tracking_valid', 'targets_valid', 'vehicle_transform_verified', 'diagnostic_only'):
                if fields.get(key) is not True:
                    raise ValueError('invalid_'+key)
            if (fields.get('source_mode') != 'live_localization' or
                    fields.get('frame') != 'enu' or fields.get('pose_reference') != 'rear_axle'):
                raise ValueError('not_live_enu_rear_axle')
            state = fields.get('state')
            if state not in ('tracking', 'endpoint'):
                raise ValueError('invalid_tracking_state')
            stamp = fields.get('source_stamp_ns')
            if type(stamp) is not int or stamp <= 0 or stamp <= self.last_stamp_ns:
                raise ValueError('nonadvancing_source_stamp')
            age = (ros_ns-stamp)/1e9
            if not -.05 <= age <= self.source_timeout:
                raise ValueError('source_pose_expired_or_future')
            angle = (math.atan(number(fields.get('curvature_per_m'))*self.wheelbase)
                     if self.source == 'curvature' else number(fields.get('steering_rad')))
            speed = number(fields.get('target_speed_mps'))
            feedback = number(fields.get('estimated_speed_mps'))
            if abs(angle) > math.pi/2 or not 0 <= speed <= 40 or not 0 <= feedback <= 40:
                raise ValueError('target_or_feedback_out_of_range')
            if state == 'endpoint' and speed > .05:
                raise ValueError('endpoint_must_request_stop')
            self.target = Target(stamp, angle, speed, feedback, mono,
                                 optional_number(fields.get('lateral_error_m')),
                                 optional_number(fields.get('heading_error_rad')),
                                 fields.get('steering_saturated') is True)
            self.last_stamp_ns = stamp
            self.reason = 'ready' if self.engage_rx is not None else 'waiting_for_release_then_engage'
            return True
        except (ValueError, TypeError, OverflowError, RecursionError) as error:
            return self.invalidate(str(error))

    def engage(self, enabled, mono):
        if enabled is False:
            self.engage_rx = None
            self.release_required = False
            self.reason = 'operator_disengaged'
            return
        if enabled is not True or self.release_required or self.target is None or self.clock_fault:
            return
        if not 0 <= mono-self.target.received_mono <= self.cmd_timeout:
            self.invalidate('target_receipt_expired')
            return
        self.engage_rx = mono
        self.reason = 'engaged'

    def ready(self, mono, ros_ns):
        if not self.observe_clock(mono, ros_ns):
            return False
        if self.target is None:
            return False
        if (not 0 <= mono-self.target.received_mono <= self.cmd_timeout or
                not -.05 <= (ros_ns-self.target.stamp_ns)/1e9 <= self.source_timeout):
            return self.invalidate('target_expired_release_required')
        if self.engage_rx is None:
            return False
        if not 0 <= mono-self.engage_rx <= self.engage_timeout:
            return self.invalidate('deadman_expired_release_required')
        return not self.release_required


class StartGate:
    """Refuse to engage while the planner is already saturated or badly off its path, and trip if it
    saturates for `sat_grace` while driving.

    The planner's own validity gate is loose: pure_pursuit.yaml allows max_path_distance_m 5.0 and
    max_heading_error_rad 1.047 (60 deg), and at 60 deg of heading error pure pursuit demands full
    lock while still reporting tracking_valid. Worse, its rate limiter is skipped on the first tick
    after any invalid period -- pure_pursuit.cpp applies the slew clamp only `if (steering_previous_)`
    and clears that flag whenever targets are invalid -- so the first command after engage can be a
    full +/-max_steering step with no ramp. Through this bridge that became 0 -> 280 deg of steering
    wheel in one second on the first on-car engage.

    This is the bridge-side equivalent of the "park on the route facing along it" refusal in
    JetsonCAN pure_pursuit.py and mila-av drive.py. It needs nothing the planner does not already
    publish, so it requires no change on the planner's side.
    """
    def __init__(self, max_steer_deg=90., max_cte_m=1.5, max_heading_rad=.35, sat_grace=1.5):
        for value in (max_steer_deg, max_cte_m, max_heading_rad, sat_grace):
            if number(value) <= 0:
                raise ValueError('start-gate thresholds must be positive')
        self.max_steer_deg, self.max_cte_m = max_steer_deg, max_cte_m
        self.max_heading_rad, self.sat_grace = max_heading_rad, sat_grace
        self.sat_since = None

    def blocks_engage(self, steer_deg, target):
        """Why the FIRST engage is refused, or None. Checked on the transition into engaged only --
        once driving, the runtime saturation trip takes over. Fails closed: a planner that does not
        report its errors cannot be start-checked, so it is not started."""
        if target is None:
            return 'no live target yet'
        if target.saturated:
            return 'planner steering is saturated -- it is asking for full lock, so the car is not positioned to start'
        if target.lateral_error_m is None:
            return 'planner did not report lateral_error_m'
        if abs(target.lateral_error_m) > self.max_cte_m:
            return (f'cross-track {target.lateral_error_m:+.2f} m exceeds {self.max_cte_m:.2f} m '
                    '-- park on the route')
        if target.heading_error_rad is None:
            return 'planner did not report heading_error_rad'
        if abs(target.heading_error_rad) > self.max_heading_rad:
            return (f'heading error {math.degrees(target.heading_error_rad):+.1f} deg exceeds '
                    f'{math.degrees(self.max_heading_rad):.1f} deg -- face along the route')
        if abs(steer_deg) > self.max_steer_deg:
            return (f'opening demand {steer_deg:+.0f} deg exceeds {self.max_steer_deg:.0f} deg '
                    '-- the planner would slam the wheel on engage')
        return None

    def runtime(self, now, target):
        """'planner_saturated' once the planner has been saturated for sat_grace, else None."""
        if target is None or not target.saturated:
            self.sat_since = None
            return None
        if self.sat_since is None:
            self.sat_since = now
            return None
        return 'planner_saturated' if now-self.sat_since > self.sat_grace else None


class ResponseMonitor:
    """Trip on what the CAR did, not on what we wrote.

    dbw_esp_full echoes 0x741 (measured wheel angle, measured mph, engaged, firmware setpoint) at
    ~20 Hz. The command path alone cannot see a runaway, a dead speed-hold or a stuck wheel, so the
    October 2026 hardware sessions recorded 17.6 mph against a 7 mph command and 10+ s stationary
    against a 5-7 mph command with nothing in the bridge able to notice either.

    Trips (first one wins; the caller latches a stop):
      telemetry_never_arrived / telemetry_lost -- no fresh 0x741 after we started commanding.
      overspeed                 -- measured above the cap + margin. dbw_esp_full has NO overspeed trip.
      speed_hold_not_responding -- speed commanded, car stationary. The stale-0x284 case: the firmware
                                   rests the pedals whenever wheel speed is more than 300 ms old.
      steering_not_tracking     -- measured wheel far from the commanded wheel for steer_grace.

    No ROS, no device, explicit clock -- so the whole trip matrix is testable off the car.
    """
    def __init__(self, max_speed_mph, overspeed_margin_mph=2., telemetry_timeout=1.,
                 no_motion_grace=3., steer_tol_deg=60., steer_grace=2.,
                 motion_cmd_mph=1., motion_meas_mph=.5,
                 feedback_tol_mph=3., feedback_grace=1.5):
        for value in (overspeed_margin_mph, telemetry_timeout, no_motion_grace, steer_tol_deg,
                      steer_grace, feedback_tol_mph, feedback_grace):
            if number(value) <= 0:
                raise ValueError('response monitor thresholds must be positive')
        if max_speed_mph is not None and number(max_speed_mph) < 0:
            raise ValueError('max_speed_mph must be nonnegative')
        self.max_speed_mph, self.overspeed_margin_mph = max_speed_mph, overspeed_margin_mph
        self.telemetry_timeout, self.no_motion_grace = telemetry_timeout, no_motion_grace
        self.steer_tol_deg, self.steer_grace = steer_tol_deg, steer_grace
        self.motion_cmd_mph, self.motion_meas_mph = motion_cmd_mph, motion_meas_mph
        self.feedback_tol_mph, self.feedback_grace = feedback_tol_mph, feedback_grace
        self.seen = False
        self.no_motion_since = None
        self.steer_bad_since = None
        self.feedback_bad_since = None

    def reset(self):
        self.no_motion_since = self.steer_bad_since = self.feedback_bad_since = None

    def update(self, now, telem_age, meas_mph, meas_deg, cmd_speed_mph, cmd_steer_deg, armed_since,
               planner_mph=None):
        """`armed_since` is the monotonic time of the first command, or None if we have not commanded
        yet (nothing is armed before that). Returns a trip name, or None."""
        if armed_since is None:
            return None
        if telem_age <= self.telemetry_timeout:
            self.seen = True
        elif now-armed_since > self.telemetry_timeout:
            return 'telemetry_lost' if self.seen else 'telemetry_never_arrived'
        if not self.seen or telem_age > self.telemetry_timeout:
            return None
        # No operator cap means the planner governs the speed, so there is no fixed number to
        # trip at: the reference becomes what was COMMANDED. The trip still catches the car
        # running away from the command, which is its job, without being a speed limit.
        reference = self.max_speed_mph if self.max_speed_mph is not None else cmd_speed_mph
        if meas_mph is not None and meas_mph > reference+self.overspeed_margin_mph:
            return 'overspeed'
        if meas_mph is not None and cmd_speed_mph > self.motion_cmd_mph and meas_mph < self.motion_meas_mph:
            if self.no_motion_since is None:
                self.no_motion_since = now
            elif now-self.no_motion_since > self.no_motion_grace:
                return 'speed_hold_not_responding'
        else:
            self.no_motion_since = None
        # Pedal mode closes the speed loop on the PLANNER's speed estimate, so a wrong estimate
        # means an open-loop pedal pushing against nothing. The board's own measured speed is an
        # independent witness; passed only in pedal mode, where it is the safety basis.
        if planner_mph is not None and meas_mph is not None:
            if abs(planner_mph-meas_mph) > self.feedback_tol_mph:
                if self.feedback_bad_since is None:
                    self.feedback_bad_since = now
                elif now-self.feedback_bad_since > self.feedback_grace:
                    return 'speed_feedback_disagreement'
            else:
                self.feedback_bad_since = None
        else:
            self.feedback_bad_since = None
        if meas_deg is not None and abs(meas_deg-cmd_steer_deg) > self.steer_tol_deg:
            if self.steer_bad_since is None:
                self.steer_bad_since = now
            elif now-self.steer_bad_since > self.steer_grace:
                return 'steering_not_tracking'
        else:
            self.steer_bad_since = None
        return None


class CurvatureClip:
    """Limit the DESIRED CURVATURE by ISO lateral jerk and accel, before it becomes an angle.

    Ported from mila-av `Tracker.clip_curvature`, which is openpilot's `drive_helpers.clip_curvature`
    ported in turn. The bridge already rate-limits the steering ANGLE, but that is downstream of the
    lag -- it delays a command that is already wrong. This bounds how fast the *curvature request*
    may change, which is where a lateral limit cycle is actually generated: mila-av's own 5.5 s,
    +/-55 deg weave was curvature gain, not the angle limiter.

    The numbers are ISO comfort limits, not a tuning knob -- there is nothing here to fit per-car.
    It also means an unvetted planner sits behind a bound the bridge enforces regardless.
    """
    MIN_SPEED = 1.0          # floor for the v^2 terms; avoids blow-up at a standstill

    def __init__(self, max_lat_jerk=5., max_lat_accel=3., max_curvature=.2):
        for v in (max_lat_jerk, max_lat_accel, max_curvature):
            if number(v) <= 0:
                raise ValueError('curvature limits must be positive')
        self.max_lat_jerk, self.max_lat_accel, self.max_curv = max_lat_jerk, max_lat_accel, max_curvature
        self.last = 0.
        self.rate_clipped = self.accel_clipped = self.max_clipped = False

    def reset(self, curvature=0.):
        self.last = float(curvature)

    def __call__(self, curvature, v_mps, dt):
        v = max(number(v_mps), self.MIN_SPEED)
        asked = number(curvature)
        rate = self.max_lat_jerk/(v*v)                       # jerk -> max curvature change per second
        lo, hi = self.last-rate*dt, self.last+rate*dt
        c = min(hi, max(lo, asked))
        self.rate_clipped = abs(c-asked) > 1e-12
        amax = self.max_lat_accel/(v*v)
        c2 = min(amax, max(-amax, c))
        self.accel_clipped = abs(c2-c) > 1e-12
        c3 = min(self.max_curv, max(-self.max_curv, c2))
        self.max_clipped = abs(c3-c2) > 1e-12
        self.last = c3
        return c3


class PedalPI:
    """Speed -> pedal. Feedforward carries the baseline; PI only corrects.

    `ff` is not optional. Without it the error goes to zero at steady state, P goes to zero with
    it, and the ONLY thing sustaining the pedal is the integral -- capped at ki*limit. On this car
    holding ~7 mph measurably needs ~0.20 pedal while that cap supplied 0.05, so the loop settled
    well short of the command and could not be fixed by raising gains. The MiLa stack hit exactly
    this (its firmware speed loop had the same omission) and runs ff 0.02 on the uncapped build.

    `ff` is per m/s of TARGET, so a commanded stop contributes zero and does not fight the brake.
    """
    def __init__(self, kp=.15, ki=.05, limit=.5, stop_brake=.2, ff=.02):
        self.kp, self.ki, self.limit, self.stop_brake, self.ff = kp, ki, limit, stop_brake, ff
        self.integral = 0.
        # Last tick's decomposition, for the drive log. Tuning a PI from the OUTPUT alone is
        # guesswork -- you cannot tell a feedforward that is too small from an integral that is
        # clamped, and those want opposite fixes. Keeping the three terms costs nothing.
        self.terms = {'ff': 0., 'p': 0., 'i': 0., 'err': 0., 'sat': False}

    def reset(self):
        self.integral = 0.
        self.terms = {'ff': 0., 'p': 0., 'i': 0., 'err': 0., 'sat': False}

    def update(self, target, feedback, dt):
        target, feedback, dt = number(target), number(feedback), number(dt)
        if target < 0 or feedback < 0 or not 0 < dt <= .1:
            self.reset()
            raise ValueError('invalid PI feedback or timestep')
        if target <= .05:
            self.reset()
            return -self.stop_brake
        error = target-feedback
        base = self.ff*target
        candidate = max(-self.limit, min(self.limit, self.integral+self.ki*error*dt))
        requested = base+self.kp*error+candidate
        if abs(requested) <= self.limit or requested*error < 0:
            self.integral = candidate
        out = base+self.kp*error+self.integral
        self.terms = {'ff': base, 'p': self.kp*error, 'i': self.integral, 'err': error,
                      'sat': abs(out) > self.limit}
        return max(-self.limit, min(self.limit, out))


class DriveLog:
    """One flat CSV row per control tick: everything needed to TUNE steering and speed.

    The bridge already wrote events.jsonl, but that is an event stream -- good for "what happened
    and why", useless for "plot commanded against actual and fit a gain". This is the other half.

    What it records, and why each column has to be there:

      STEERING -- four angles, not one. planner_deg is what the path tracker asked for, after the
      steering ratio; sent_deg is what survived the bridge's rate limit; fw_sp_deg is the firmware's
      own slewed setpoint; meas_deg is the column angle off CAN 0x002. The gaps between them are
      the diagnosis: planner vs sent is the bridge rate-limiting, sent vs fw_sp is the firmware
      slew, fw_sp vs meas is the ACTUATOR -- delay, breakaway and steady-state error. Logging only
      "command vs actual" collapses three different causes into one number.

      SPEED -- planner_mph, cmd_mph, meas_mph, and the pedal actually sent, plus the PI split into
      ff/p/i. At steady state the error goes to zero so p vanishes and only ff+i hold the pedal; if
      you cannot see those separately you cannot tell a small feedforward from a clamped integral,
      and they want opposite fixes.

      FROM THE BOARD (0x742) -- fw_steer_out is the steering DAC differential offset, i.e. the
      TORQUE being asked of the EPS; fw_pedal is the pedal the firmware actually applied, which in
      speed-hold the host never sees because it sends a SPEED and the firmware picks the pedal;
      fw_steer_err is the error its loop is working on. Without these you can see the wheel settle
      short and not know whether the loop gave up or was saturated -- the two want opposite fixes.
      They are EMPTY when the AUX frame did not pair with the telemetry line's counter, and empty
      must be read as unknown: a 0 would say "no torque asked for".

    Requires the 0x742-capable firmware on the DBW board AND, on the adapter path, a reflashed
    adapter_esp. Older firmware simply omits the fields and the columns stay empty.
    """

    COLUMNS = ('t_s', 'state', 'ready', 'engaged', 'stop_latched',
               'planner_steer_rad', 'planner_deg', 'sent_deg', 'fw_sp_deg', 'meas_deg', 'steer_err_deg',
               'slew_limit_dps', 'curv_clipped',
               'planner_mps', 'cmd_mph', 'meas_mph', 'mode', 'pedal', 'fb_src',
               'pi_ff', 'pi_p', 'pi_i', 'pi_err', 'pi_sat', 'telem_age_s',
               # From the board's 0x742 AUX frame: what it is ASKING FOR, not what the car did.
               'fw_steer_out', 'fw_steer_err', 'fw_pedal', 'link')

    def __init__(self, path=None):
        """`path=None` is a working no-op logger. Tests and partially constructed nodes must not
        have to know this exists, and a logging failure must never be able to stop the car -- every
        write is already guarded, and this makes the absent case the same shape as the failed one."""
        self.path = path
        self.rows = 0
        self.failed = None
        self._t0 = None
        if path is None:
            self._f = None
            return
        try:
            self._f = open(path, 'w', newline='', buffering=1)
            self._f.write(','.join(self.COLUMNS) + '\n')
        except OSError as e:                      # never let logging stop the car
            self._f = None
            self.failed = str(e)

    def write(self, now, **f):
        """One tick. Unknown values are written empty rather than 0 -- a zero that means 'no
        telemetry' is indistinguishable from a zero that means 'the wheel is straight', and that
        confusion is exactly what a tuning log must not introduce."""
        if self._f is None:
            return False
        if self._t0 is None:
            self._t0 = now
        f['t_s'] = round(now - self._t0, 4)
        out = []
        for c in self.COLUMNS:
            v = f.get(c)
            if v is None:
                out.append('')
            elif isinstance(v, bool):
                out.append('1' if v else '0')
            elif isinstance(v, float):
                out.append(f'{v:.5g}')
            else:
                out.append(str(v))
        try:
            self._f.write(','.join(out) + '\n')
        except OSError as e:
            self.failed = str(e)
            self._f = None
            return False
        self.rows += 1
        return True

    def close(self):
        try:
            if self._f:
                self._f.close()
        except OSError:
            pass
        self._f = None
