# Live BEV to LEAF DBW bridge

The bridge validates live Pure Pursuit targets and converts road-wheel angle and target speed to the supplied adapter's expected four-field ASCII format. **Dry-run is the default.** Hardware mode requires an explicit configuration and never engages itself.

See [previous issues and solutions](../camera_lidar_bev/docs/issues_and_solutions.md#6-dbw-bridge-review-fixes-and-engagement-behavior) for the bridge review findings, replay rejection, adapter identification, stop-latch behavior, the 2026-10-14/15 hardware driving sessions and the distinction between command writes and measured vehicle response.

The software fixes do not certify vehicle safety. The ESP firmware source was not found locally. The operator reports tested hardware checks and an independent safety button, and explicitly takes responsibility for external safety. These are software limits, not measured actuator ratings.

## Current state (2026-10-15)

- **Hardware profile in use:** `hardware.json` (verified-configuration mode). The operator confirmed all six firmware/vehicle checks on 2026-10-14; the file records baud **115200**, sign **−1**, ratio **17:1**, firmware heartbeat timeout **0.5 s**, and steering caps **±280 steering-wheel degrees / 280 degrees/s**. The rate is above the **200 degrees/s** firmware limit the operator reported; this is recorded in its `verification_notes`. `hardware.json` is not covered by `.gitignore` (only `hardware.local.json` is).
- **`hardware.external.json` is rejected at preflight.** It requests ±300 degrees / 80 degrees/s, but the `operator_managed_external` mode allows at most ±90 degrees / 90 degrees/s regardless of the file. At ±90 degrees the minimum turning radius is about 29 m, which cannot follow this route's corners.
- **Measured input latency:** tracker targets reach the bridge about **213 ms** (median; 235 ms maximum) after the LiDAR scan end, against the bridge's 0.5 s source limit. See [pipeline latency](#pipeline-latency).
- **Open vehicle issue (now instrumented, 2026-11-27):** in hardware runs the measured vehicle speed did not follow the commanded speed in either direction (up to 17.6 mph against a 7 mph command; stationary for over 10 s while 5–7 mph was commanded). Localization agreed with GPS during those intervals, so the speeds were real motion. The bridge could not see any of this, because it never read the board's `0x741` telemetry. It now does — see [measured-response checks](#measured-response-checks). The leading hypothesis for the stationary intervals is `dbw_esp_full`'s **300 ms `0x284` wheel-speed timeout**: when wheel speed goes stale the firmware rests the pedals silently, which looks exactly like "commanded 6 mph, car did not move". The `speed_hold_not_responding` trip now catches it and the per-tick telemetry in `events.jsonl` should confirm or refute it on the next drive.

## Measured-response checks

The bridge reads `dbw_esp_full`'s `0x741` echo (`T,<ms>,<angle>,<mph>,<engaged>,<setpoint>,<blinkL>,<blinkR>`,
~20 Hz) through `dbw_serial.py::poll()` and compares **measured** against **commanded** every tick.
`bridge_core.ResponseMonitor` owns the decision and latches a stop through the existing path.

The firmware is the MiLa `dbw_esp_full` sketch (held in the MiLa repos, not here). The two sides of
its interface are:

| direction | wire |
|---|---|
| command | `"<steer_deg> <speed_mph> <pedal> <mode>\n"` over USB → adapter ESP → CAN `0x740` (steer deg are **steering-wheel** degrees, **+ = RIGHT**) |
| telemetry | CAN `0x741` → adapter → USB, ~20 Hz, as `T,<ms>,<angle_deg>,<mph>,<engaged>,<setpoint_deg>,<blinkL>,<blinkR>` |

Limits that matter to the bridge, recorded in `hardware.json` under `firmware_limits`: 640° command
clamp, 300 °/s setpoint slew, a 500 ms `0x740` watchdog, and — the important one — a **300 ms `0x284`
wheel-speed timeout, after which the firmware rests the pedals silently**. There is no overspeed trip
in the firmware; the bridge owns that.

| trip | fires when | why it exists |
|---|---|---|
| `telemetry_never_arrived` / `telemetry_lost` | no `0x741` newer than `--telemetry-timeout` (1 s) once commanding has started | the board or adapter stopped talking; every other check below would silently pass |
| `overspeed` | measured mph > `--max-speed-mph` + `--overspeed-margin-mph` (2 mph) | **the firmware has no overspeed trip of its own** |
| `speed_hold_not_responding` | > 1 mph commanded and < 0.5 mph measured for `--no-motion-grace` (3 s) | the stale-`0x284` case — the firmware rests the pedals and nothing in the command path shows it |
| `steering_not_tracking` | \|measured − commanded\| > `--steer-tol-deg` (60°) for `--steer-grace` (2 s) | a stuck, saturated or disengaged wheel |

All four are **hardware-mode only**, armed only after the first successful command, and suspended
while telemetry is stale (a stale reading is never used as evidence either way). Implausible lines
(|angle| > 720°, mph outside −5..120, non-0/1 engaged flag) are counted and discarded, never believed.
`--no-response-checks` disables them for diagnostics. The telemetry snapshot is written into every
`command` event in `events.jsonl`, into `stop_latched`, and into `/bev_dbw/bridge_status`.

## Start gate

On the first on-car engage the steering went **0 to 280 degrees in one second**. Two things compound:

1. **The planner's rate limiter is skipped on its first tick after engage.** `pure_pursuit.cpp`
   applies the slew clamp only `if (steering_previous_)`, and clears that flag on any invalid tick,
   so the first command after engage can be a full `±max_steering` (0.5 rad) step with no ramp.
2. **Its validity gate is loose.** `max_path_distance_m` 5.0 and `max_heading_error_rad` 1.047
   (60 degrees) still report `tracking_valid: true` — and at 60 degrees of heading error pure
   pursuit demands full lock. 0.5 rad is 28.6 degrees of road wheel, ×17 = 487 degrees of steering
   wheel, clamped to the configured 280, which the bridge's 280 deg/s limiter reaches in exactly 1.0 s.

`bridge_core.StartGate` refuses the **transition into engaged** while any of these hold, using only
fields the planner already publishes (`steering_saturated`, `lateral_error_m`, `heading_error_rad`):

| refusal | default |
|---|---|
| planner reports `steering_saturated` | always refused |
| cross-track error | `--max-engage-cte-m` 1.5 m |
| heading error | `--max-engage-heading-rad` 0.35 rad (20°) |
| opening steering demand | `--max-engage-steer-deg` 90° |
| the planner does not report its errors | refused — fails closed |

This is the bridge-side equivalent of the "park on the route facing along it" refusal in JetsonCAN's
`pure_pursuit.py` and mila-av's `drive.py`, and it needs **no change to the planner**. The refusal
is logged as `engage_refused` with the reason, published as `start_gate_block` in
`/bev_dbw/bridge_status`, and nothing arms until it clears — reposition the car and engage again.

Once driving, saturation becomes a trip instead: sustained `steering_saturated` for `--sat-grace`
(1.5 s) latches `planner_saturated`, which is the runtime counterpart of mila-av's `|cte| > 2.5 m`
abort. `--no-start-gate` disables both.

**Bumpless start.** The first command after engage now slews from the **measured** wheel angle read
off `0x741`, not from an assumed zero, so re-engaging with the wheel already turned does not step.

## Pedal mode

`--lon-mode pedal` now runs on hardware. It exists because speed-hold depends on CAN `0x284`:
`dbw_esp_full` rests the pedals silently whenever wheel speed is more than 300 ms old, which looks
exactly like "engaged, steering fine, car will not move". Pedal mode never reads `0x284` for
control.

```bash
python3 bev_bridge/bev_dbw_bridge.py --actuate \
  --hardware-config bev_bridge/hardware.json --lon-mode pedal
```

**It requires the pedal-only firmware.** `dbw_esp_full` ignores mode 1 unless the host sets
`FLAG_PEDAL`; the MiLa `dbw_esp_full_pedal` build refuses mode 0 outright and prints
`lon=REFUSED(mode0: send FLAG_PEDAL)`. Flash the board and switch the host together.

**The trade, stated plainly.** Speed-hold fails *closed* — stale wheel speed rests the pedals.
Pedal mode fails *open* — `PedalPI` closes on the planner's `estimated_speed_mps`, so a wrong
estimate means an open-loop pedal pushing against nothing. That is why it was originally refused
on hardware.

What makes it safe now is that there are two independent speed sources. The board reports its own
measured speed on `0x741`, and `speed_feedback_disagreement` latches a stop when the planner's
estimate and the measured speed differ by more than `--feedback-tol-mph` (3 mph) for
`--feedback-grace` (1.5 s). Those checks are the safety basis, so pedal mode is **refused** when
combined with `--no-response-checks`.

`speed_hold_not_responding` still applies in pedal mode: the no-motion check uses the planner's
*target* speed, not the mode-0 field, so "asking for 6 mph and not moving" still trips either way.

## The firmware no longer caps throttle

`OUT_SAT_ACCEL` went **0.20 → 1.00 on both DBW builds** (2026-12-01): at 0.20 the car topped out
at ~6.5–7 mph whatever was commanded. Two consequences for this bridge:

**`--max-pedal` (0.5) is now the only throttle limit in pedal mode.** The fraction goes straight
to the DACs. It stopped being a tuning default and became safety-critical the moment the firmware
stopped bounding it.

**`PedalPI` gained a feedforward, `--ff` (0.02 pedal per m/s of target).** It is not optional. At
steady state the error is zero, so P is zero, and the only thing sustaining the pedal is the
integral — capped at `ki × limit`. Holding ~7 mph measurably needs ~0.20 pedal on this car while
that cap supplied 0.05, so the loop settled well short of the command and **no amount of gain
tuning fixes it**. The MiLa stack hit exactly this (its firmware speed loop had the same
omission) and now runs the same term.

**The speed loop closes on the car's wheel speed**, not the planner's localization estimate, when
the board is talking — CAN `0x284` → `0x741` → `DBW.speed_mps()`. It is the car's actual speed, it
survives localization trouble, and it is the same signal the `overspeed` trip already watches, so
feedback and trip can no longer disagree about how fast the car is going. `/bev_dbw/bridge_status`
reports `speed_fb` as `wheel` or `planner` so a silent fallback is visible.

## Test it without a car

Both run on a laptop — no ROS, no Jetson, no ESP:

```bash
python3 -m unittest discover -s bev_bridge/tests -p 'test_telemetry.py' -v   # 17 unit tests
python3 bev_bridge/tests/check_loopback.py                                   # end-to-end over a pty
```

`check_loopback.py` runs the real `DBW` class over a real pseudo-terminal against a simulated
`dbw_esp_full`, and reproduces each October failure mode on demand:

```
PASS  healthy           expected=None                        got=None
PASS  stale_wheelspeed  expected=speed_hold_not_responding   got=speed_hold_not_responding
PASS  runaway           expected=overspeed                   got=overspeed
PASS  silent            expected=telemetry_lost              got=telemetry_lost
PASS  stuck_wheel       expected=steering_not_tracking       got=steering_not_tracking
```

`tests/test_bridge.py` imports the rclpy node, so it still only runs on the Jetson.

## Run the whole software stack

Close an existing localized BEV/viewer before starting another owned stack:

```bash
cd /home/agxthor/SingleCameraBev
bash bev_bridge/run_all.sh --dry-run
```

This supervises live sensors/localization/BEV plus a dry-run bridge. It does not publish engagement. Inspect `/bev_dbw/bridge_status` for readiness and the printed session directory for logs. `--print-only` validates and prints commands without starting or writing anything. `--duration 30` bounds a diagnostic session. Existing sensor processes reused by the BEV controller are not owned by this launcher.

The bridge requires valid live targets; GPS and localization must be ready. In live localization the path tracker reads accepted localizer poses directly from `/camera_lidar_bev/localization/odometry`; it no longer depends on the combined viewer's render loop. **Closing the viewer window still stops the whole `run_all` stack** ("view exited (0); stopping the owned stack").

**Speed follows the planner.** `--max-speed-mph` is now optional: omitted, the bridge passes the
tracker's `target_speed_mps` through faithfully rather than imposing a second, tighter ceiling of its
own. The planner already limits itself — `pure_pursuit.yaml` caps at `preview_speed_mps` 4.4704 m/s
(exactly 10 mph) and lowers that for curvature (`sqrt(a_lat/kappa)`) and for the run-in to the
endpoint — so pass-through is bounded by **his** limit, which is the one that should govern.

Supplying `--max-speed-mph` adds an operator cap on top, for a first run or a confined space. Two
backstops are unconditional either way: `dbw_serial.command` rejects anything above **10 mph** at the
wire, and the measured-`overspeed` trip stays armed, referencing the operator cap when one is set and
the 10 mph wire bound when it is not. Restart the stack to load changed settings; an existing process
keeps its startup limits and hardware configuration.

## Explicit release and engagement

Use the same ROS environment as the launcher in a second terminal:

```bash
source /opt/ros/jazzy/setup.bash
export ROS_DOMAIN_ID=1
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI=file:///home/agxthor/SingleCameraBev/camera_lidar_bev/config/transport/cyclonedds_large_clouds.xml
```

For a **dry-run only**, first publish an explicit release, then a short heartbeat test:

```bash
ros2 topic pub --once /bev_dbw/dry_run_engage std_msgs/msg/Bool '{data: false}'
timeout --signal=INT 2s ros2 topic pub -r 10 /bev_dbw/dry_run_engage std_msgs/msg/Bool '{data: true}'
```

An initial/latched True publisher cannot arm the bridge. Engagement is a software heartbeat, not a physical held-button deadman. After any command has been generated, invalid data, a missed heartbeat or explicit False latches a stop; new True messages cannot resume driving. Restart the bridge after resolving the fault and handing control to the operator. No launcher automatically publishes True. A standalone `bev_dbw_bridge.py` listens on `/bev_dbw/engage` unless `--engage-topic` is given; `run_all` passes `/bev_dbw/dry_run_engage` or `/bev_dbw/hardware_engage`.

## Simulated input (dry-run only)

`sim_status_publisher.py` publishes path-tracking status JSON in the accepted live shape with a sinusoidal steering target, so the bridge can be exercised without sensors. `--engage` also publishes a release followed by True heartbeats; use it **only against a dry-run bridge**. Run both with the system Python 3.12 (`/usr/bin/python3`); a conda Python earlier on `PATH` cannot import ROS Jazzy's `rclpy`.

```bash
cd /home/agxthor/SingleCameraBev/bev_bridge
source /opt/ros/jazzy/setup.bash
/usr/bin/python3 bev_dbw_bridge.py --dry-run          # terminal 1
/usr/bin/python3 sim_status_publisher.py --engage     # terminal 2
```

With the defaults (±0.1 rad, 0.3 m/s) the dry-run log shows about ±97 steering-wheel degrees and 0.67 mph. Stopping the simulator latches the bridge stop, as designed.

## Hardware configuration

The verified-configuration profile currently used is `hardware.json`:

```bash
cd /home/agxthor/SingleCameraBev
bash bev_bridge/run_all.sh --actuate \
  --hardware-config bev_bridge/hardware.json --max-speed-mph 7
```

Run with `--print-only` first to validate a changed file without opening hardware. The launcher opens hardware but does not engage. After it reports fresh tracking readiness and the operator is ready to control the independent safety button, use a second terminal with the ROS environment above:

```bash
ros2 topic pub --once /bev_dbw/hardware_engage std_msgs/msg/Bool '{data: false}'
timeout --signal=INT 2s ros2 topic pub -r 10 /bev_dbw/hardware_engage std_msgs/msg/Bool '{data: true}'
```

The True heartbeat can produce real steering and speed commands. The example is bounded to two seconds; removing `timeout` streams until Ctrl+C. Afterward the bridge requests zero speed and latches the stop state. These topics do not read the physical safety button; the operator's external system is responsible for its enforcement. A latched stop requires restarting the bridge. Firmware stop behavior remains independently unverified by this project, so a software heartbeat timeout is not a substitute for the operator's brake or independent stop.

Before engaging, place the vehicle at the route start, aligned with the route. Engaging misaligned or past the route end makes the tracker request full steering lock immediately.

Steering limits and route geometry: the tightest corners of `maps/local_gps_recording_002` have radii of about **10.0, 11.8, 13.9, 14.4 and 16.1 m**. With a 2.70 m wheelbase and 17:1 ratio, a steering-wheel cap of 90/180/280/400 degrees allows minimum radii of about 29.1/14.4/9.1/6.2 m. The tracker itself limits road-wheel angle to 0.5 rad (about 487 steering-wheel degrees).

To create another verified profile, copy `hardware.example.json` to `hardware.local.json` (ignored by Git) and supply actual measured/verified values. The template deliberately fails hardware preflight. Required evidence includes the adapter protocol and baud, steering calibration and limits, CAN speed feedback, zero-speed braking, firmware timeout braking/watchdog interval, and independent hardware emergency stop. Do not turn an unknown check into `true` to bypass preflight. The config records human verification evidence; software cannot independently certify those assertions.

`hardware.external.json` records the operator-managed external-safety arrangement without marking firmware checks verified. Its mode is limited to ±90 degrees / 90 degrees/s and 10 mph and currently fails preflight because of its 300-degree request.

Hardware mode is restricted to firmware speed-hold. Local pose-derived pedal PI is available only for dry-run comparison, never as a fallback when CAN speed feedback is missing. Check `--help` for the standalone bridge options.

## Pipeline latency

Measured passively on the live stack (2026-10-14) as age at arrival relative to the LiDAR scan-end stamp:

| Stage | Before | After |
| --- | --- | --- |
| `/points` (12.6 MB `2048x10` cloud) reaches subscribers | ~143 ms | unchanged |
| Localizer odometry published | ~282 ms | ~212 ms |
| Tracker status (what the bridge checks) | ~347 ms median, 353 ms max | **~213 ms median, 226 ms p95, 235 ms max** |
| Largest gap between tracker updates | 200 ms (dropped scans) | 101.6 ms |

Two changes produced the improvement: the tracker takes `/camera_lidar_bev/localization/odometry` directly instead of the viewer relay (which republished the identical pose about 57 ms, up to 125 ms, later), and the localizer rate cap in `run_localized_bev.py` was raised from 10 to 20 Hz so it no longer waits or overwrites scans at the 10 Hz scan rate (~72 ms compute). Before the change, every target arrived about 0.35 s old, so one missed 10 Hz update exceeded the 0.5 s limit and latched a stop. The dense LiDAR profile remains the largest single delay.

## Hardware sessions (2026-10-14/15)

All sessions used `run_all.sh --actuate`; speeds are localization-derived, not wheel speed. Elapsed times are seconds after bridge start.

| Session | Profile / caps | Engaged driving | Stop cause |
| --- | --- | --- | --- |
| `all_20261014T233900_917070Z` | external, ±90°, 6 mph | 34 s, 3.4–4.5 mph | Target source age exceeded 0.5 s after one missed update (~0.35 s base latency) |
| `all_20261014T234332_624636Z` | external, ±90°, 10 mph | 31 s, 7.9–10 mph | Tracker invalid: pose arrived 0.55 s old |
| `all_20261014T234955_847740Z` | external, ±90°, 10 mph | 5.8 s | `target_expired_release_required`, source age 0.501 s |
| `all_20261014T235828_910824Z` | external, ±90°, 10 mph, latency fix | 90 s | Tracker invalid after steering pinned at ±90° (29% of commands; up to 456° requested) |
| `all_20261015T000744_347905Z` | `hardware.json`, 400°/200°/s, 7 mph | 27 s | Tracker invalid; at the 400° limit 63% of the time; nearly stationary for 14 s while 4.2 mph was commanded |
| `all_20261015T001056_017359Z` | 400°/200°/s, 7 mph | 99 s, ~266 m | Reached the route end at ~5 m/s versus a 2.6 m/s target and overran it; measured up to 9.7 m/s (21.6 mph) |
| `all_20261015T002212_578362Z` | 280°/90°/s, 7 mph | 58 s | Started past the route end; at the 280° limit 94% of the time; measured ≤0.11 m/s while 5–6 mph was commanded |
| `all_20261015T002759_229265Z` | 280°/280°/s, 7 mph | 109 s, ~267 m | Mostly 2.8–3.0 m/s; spike to 7.9 m/s; 12 s stationary; then 0→4.6 m/s into a right turn (2.4 m/s target) and tracker invalidation |

For the last session, LiDAR localization agreed with GPS within 1.77 m (median 0.77 m), fitness stayed ≥ 0.983 and all 1,093 engaged-interval scans were accepted, so its speed excursions were real motion rather than pose jumps. The bridge never sent more than the selected cap. The cause of the speed mismatch is unresolved.

## Corrected behavior

- Strict JSON object/number/Boolean validation. Missing/null/nonfinite values invalidate the target; they are not replaced with zero or accelerator creep.
- Require `live_localization`, ENU, configured rear axle, valid tracking/targets and strictly advancing positive integer source stamps. Both fresh source age and monotonic receipt age are checked; replay targets are rejected in all modes.
- Monotonic deadman/receipt timing and a steady-clock ROS timer. ROS clock jumps latch a restart-required fault; hardware mode rejects simulated time.
- Explicit False revokes engagement immediately. Invalid messages clear cached targets. No automatic re-engagement following a fault.
- Both target source choices receive road-wheel angle/rate and configured steering-wheel bounds. Source updates remain approximately 10 Hz; sending at 50 Hz does not create new perception information.
- Explicit device path, exclusive opening, known GPS/IMU rejection, busy-port checks, bounded writes, partial-write/error detection and no reconnect/retry of cached commands. Transport failure requires a process restart and the independent firmware/operator stop.
- No automatic serial writes at startup or inactive shutdown. Closing the serial transport emits no centering/release commands.
- On loss of engagement/data after commands have been issued, hold the last transmitted steering and request zero speed in speed-hold mode. The stop state remains latched. On normal shutdown, attempt this stop intent for up to four seconds before closing. This is **not proof of standstill** and cannot deliver braking through a failed USB link; firmware timeout braking and operator brake/estop remain required. There is no obstacle avoidance.

## Logs and checks

`/bev_dbw/bridge_status` reports readiness, restart-required stop/transport states, mode, last output and the preserved first `stop_reason`. A `stop_latched` log event records the original cause, input/source/engagement ages and configured timeouts before later messages can overwrite the input-gate reason; the bridge also prints it as a `STOP LATCHED` warning. Session `events.jsonl` also records accepted/rejected inputs, engagement and generated commands. A log write failure disables positive commands. Logs and `hardware.local.json` are ignored by Git.

Find the cause of the most recent stop:

```bash
grep stop_latched /home/agxthor/SingleCameraBev/bev_bridge/runs/all_*/bridge/events.jsonl | tail -1
```

`invalid_tracking_valid` means the tracker itself invalidated its output (for example off route by more than 5 m or more than 60 degrees of heading error); the bridge log does not record which tracker check failed. Per-scan GPS-versus-LiDAR offsets for a run-all session are written on exit to `view/localization/lidar_localization.json`.

```bash
source /opt/ros/jazzy/setup.bash
cd /home/agxthor/SingleCameraBev
/usr/bin/python3 -m unittest discover -s bev_bridge/tests -v
```

The isolated ROS check uses only dry-run children and test topics:

```bash
ROS_DOMAIN_ID=96 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp \
  /usr/bin/python3 bev_bridge/tests/check_ros_dry_run.py \
  --output bev_bridge/runs/NEW_ros_dry_check
```

For the original camera/LiDAR replay rejection check, also source the BEV workspace and its Cyclone DDS config, then run `tests/check_recorded_replay.py --output NEW_DIRECTORY` in isolated domain 95. It starts no physical sensors and opens no serial ports.

The **2026-10-15** unit run completed **32 tests: 31 passed, one configuration error**. The error is the external profile's 300-degree steering request exceeding its mode's 90-degree limit; it is not a serial or moving-vehicle test. The suite covers the 10 mph boundary, lower/zero target preservation, serial rejection above the cap and preservation of the first stop cause. Earlier checks passed 24 isolated ROS checks and rejected 47 actual recorded-replay targets with zero bridge commands. The isolated ROS check explicitly retains its 1 mph diagnostic limit. No vehicle actuation is performed by these tests.

See [PID signal summary](../camera_lidar_bev/docs/pid_integration_summary.md) and [path tracking](../camera_lidar_bev/docs/path_tracking.md) for the upstream fields and their limitations.

## One command for every off-car check

```bash
bash bev_bridge/tests/run_offline.sh
```

Runs `test_bridge.py` (via the [rclpy stub](tests/rclpy_stub/README.md)), `test_telemetry.py` and
`check_loopback.py`. On the Jetson, drop the stub from `PYTHONPATH` to use the real `rclpy`.
