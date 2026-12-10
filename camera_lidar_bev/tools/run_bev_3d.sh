#!/usr/bin/env bash
# Start the complete live 3D BEV in one command, in order:
#   1 Ouster LiDAR at 1024x20 (20 Hz)      5 object tracking + 4-5 s prediction (tools/object_prediction.py)
#   2 map localization (waits: localized)  6 route planner + drive recording (tools/route_planner.py)
#   3 CenterPoint 3D detection             7 measured-vs-planned charts (tools/planner_plots.py; only with --plots)
#   4 RViz bridge (TF, route, landmarks)   8 BEV scene markers + RViz (config/rviz/bev_planning_3d.rviz)
# Parts that are already running are reused and left running. Ctrl+C stops only what this script
# started. Logs: data/bev3d_<UTC>/. Planning only: nothing commands the vehicle.
# Windows by default: RViz and the speed monitor (tools/speed_monitor.py, read-only: measured / planner / DBW-commanded
# speed and the limit here, logged to data/speed_monitor_<UTC>.csv; --no-speed-monitor leaves it out). --plots also
# opens the measured-vs-planned charts, --map-view the GPS vs LiDAR localization window (without it, that view still
# saves its report and a snapshot to data/localization_compare_*).
# --tracker also starts the Pure Pursuit path tracker (bev_path_tracking, config/tracking/pure_pursuit.yaml) on the
# localization poses: /camera_lidar_bev/path_tracking/status (steering_rad, target_speed_mps), the input the DBW bridge
# (bev_bridge/mila_run.py, branch bridge-actuation) reads. The tracker itself publishes no vehicle commands.
#
# --dbw: --tracker, and the planner plans closed loop (--continuity-mps = the cap, --max-accel-mps2 2: continues its own plan instead of
# restarting from the measured speed each cycle) because the DBW bridge commands the lower of the tracker's and the
# planner's speed (bev_bridge, branch bridge-planner-speed). Still nothing here commands the vehicle; the bridge does.
# --dbw also starts tools/planner_relay.py: /camera_lidar_bev/path_tracking/status_planned = the tracker status with
# target_speed_mps = min(tracker, planner), so stop signs, the cross-traffic wait, lights, the car ahead and speed zones
# reach the bridge (mila_run.py reads that topic by default since 2026-12-10; before, the bridge saw only the tracker).
#
# --speed-only: for another steering controller (the MiLa steering device). The planner as with --dbw, but no Pure
# Pursuit tracker and no relay: tools/speed_status.py publishes the planner's speed (steering 0, speed_only) on
# /camera_lidar_bev/speed_planner/status, which mila_run.py --speed-only reads; the bridge then does not steer.
#
# --max-speed-mph N: the cap of the planner and the path tracker (default 10 mph, both); for comparing with your own
# driving use about your usual speed. The DBW bridge has its own --max-speed-mph and commands the lowest of the three.
#
# --lidar-window front|centered: CenterPoint's detection window, front (default) -32..70.4 m ahead (the trained window
# moved 19.2 m forward, same cost; config/perception/lidar_centerpoint_detector.yaml), centered the trained +-51.2 m.
#
# --detector centerpoint|centerpoint_ft: centerpoint (default) the C++ / TensorRT CenterPoint above (nuScenes weights,
# 3 sweeps); centerpoint_ft the CenterPoint fine-tuned on this rig (models/centerpoint_pillar_ft, +-76.8 m, 10 sweeps,
# map road heights; tools/centerpoint_ft_detector.py, ~15 ms per scan after sudo jetson_clocks). Same topic, so only one
# of them may run.
# --ft-max-rate HZ: network runs per second for centerpoint_ft (default 20; 10 halves its GPU use).
# --ft-score S: centerpoint_ft score threshold (default 0.5, the model's recommendation; 0.3 finds more far vehicles,
# evaluation/centerpoint_ft_vs_default_001.txt).
#
# --route FILE: the route the tracker steers along and the planner plans along (default: the RTK route recorded
# 2026-12-09 = the steering device's route.json, MAP/gps_alignment/route_lab_20261209_142614_drivefit_enu.csv from
# tools/import_gps_route.py --fit-to data/drive_20261209T205237Z/drive.csv, placed on the map by the 2026-12-09 drive that
# followed it; stop lines and speed zones are moved onto it). route_lab_20261209_142614_enu.csv is the same route fitted
# onto the mapping drive instead (0.11 m apart). --route mapping: the mapping drive's MAP/gps_alignment/trajectory_enu.csv.
#
#   bash tools/run_bev_3d.sh [--map maps/local_gps_recording_002] [--route FILE|mapping] [--plots] [--map-view] [--no-speed-monitor] [--lanes] [--tracker] [--dbw] [--speed-only] [--max-speed-mph N]
#                            [--lidar-window front|centered] [--detector centerpoint|centerpoint_ft] [--ft-max-rate HZ]
#                            [--ft-score S]
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
MAP=maps/local_gps_recording_002
ROUTE=
PLOTS=0
LOC_DISPLAY=(--no-display)  # the GPS vs LiDAR localization window: only with --map-view
SPEED_MONITOR=1
TRACKER=0
PRED_ARGS=()
PLANNER_ARGS=()
TRACKER_SPEED=()
DBW=0
SPEED_ONLY=0
MPS=4.4704
LIDAR_WINDOW=front
DETECTOR=centerpoint
FT_RATE=20
FT_SCORE=0.5
while [ $# -gt 0 ]; do
  case $1 in
    --map) MAP=$2; shift 2 ;;
    --route) ROUTE=$2; shift 2 ;;
    --plots) PLOTS=1; shift ;;
    --no-plots) PLOTS=0; shift ;;  # (the default now; kept for old command lines)
    --map-view) LOC_DISPLAY=(); shift ;;
    --no-speed-monitor) SPEED_MONITOR=0; shift ;;
    --lanes) PRED_ARGS+=(--lanes); shift ;;
    --tracker) TRACKER=1; shift ;;
    --dbw) TRACKER=1; DBW=1; shift ;;
    --speed-only) DBW=1; SPEED_ONLY=1; shift ;;
    --max-speed-mph) MPS=$(/usr/bin/python3 -c "import sys; v=float(sys.argv[1]); assert 0 < v <= 25, 'max speed must be 0..25 mph'; print(round(v*0.44704, 4))" "$2") || exit 2
                     PLANNER_ARGS+=(--max-speed-mps "$MPS"); TRACKER_SPEED=(-p preview_speed_mps:=$MPS); shift 2 ;;
    --lidar-window) LIDAR_WINDOW=$2; [ "$2" = front ] || [ "$2" = centered ] || { echo "--lidar-window: front or centered"; exit 2; }; shift 2 ;;
    --detector) DETECTOR=$2; [ "$2" = centerpoint ] || [ "$2" = centerpoint_ft ] || { echo "--detector: centerpoint or centerpoint_ft"; exit 2; }; shift 2 ;;
    --ft-max-rate) FT_RATE=$2; shift 2 ;;
    --ft-score) FT_SCORE=$2; shift 2 ;;
    -h|--help) sed -n 2,41p "$0"; exit 0 ;;
    *) echo "unknown option $1"; exit 2 ;;
  esac
done
MAPPING_ROUTE=$MAP/gps_alignment/trajectory_enu.csv
case $ROUTE in
  '') ROUTE=$MAP/gps_alignment/route_lab_20261209_142614_drivefit_enu.csv
      [ -f "$ROUTE" ] || ROUTE=$MAPPING_ROUTE ;;  # another --map: its own mapping drive
  mapping) ROUTE=$MAPPING_ROUTE ;;
esac
[ -f "$ROUTE" ] || { echo "route not found: $ROUTE"; exit 2; }
ROUTE=$(realpath "$ROUTE")
echo "route: $ROUTE"
if [ $DBW = 1 ]; then
  # Closed loop for the DBW bridge: the plan continues its own speed and may run ahead of the measured speed by up to
  # the whole cap, so it asks for the wanted speed even while the car's speed hold lags (2 m/s until 2026-11-29 kept
  # the plan at about 11-13 mph while the car sat at 6.5). Acceleration stays limited (2 m/s^2 here, the bridge's
  # ramp, the firmware); a plan that assumes a faster car brakes earlier for stop lines, cars ahead and curves.
  # Stop 1 m before stop lines (0.5 m otherwise): the car responds about 1 s late (2026-11-29).
  PLANNER_ARGS+=(--continuity-mps "$MPS" --max-accel-mps2 2.0 --stop-margin-m 1.0)
fi

export PATH=/usr/bin:$PATH
set +u
source /opt/ros/jazzy/setup.bash
source /home/agxthor/sensors_ws/install/setup.bash
source install/setup.bash
set -u
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-1} RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI=file://$ROOT/config/transport/cyclonedds_large_clouds.xml
export DISPLAY=${DISPLAY:-:1}
LOGS=$ROOT/data/bev3d_$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$LOGS"
STARTED=()

start() {  # name, command...: own process group so Ctrl+C can stop the whole part
  local name=$1; shift
  setsid "$@" > "$LOGS/$name.log" 2>&1 < /dev/null &
  STARTED+=("$!:$name")
  echo "  started $name (log $LOGS/$name.log)"
}

running() { pgrep -f "$1" > /dev/null; }

stop_all() {
  trap - INT TERM
  echo; echo "Stopping what this script started..."
  for (( i=${#STARTED[@]}-1; i>=0; i-- )); do
    local pid=${STARTED[$i]%%:*}
    kill -INT -- -"$pid" 2> /dev/null
  done
  for _ in $(seq 1 20); do
    local alive=0
    for entry in "${STARTED[@]}"; do kill -0 "${entry%%:*}" 2> /dev/null && alive=1; done
    [ $alive = 0 ] && break
    sleep 0.5
  done
  for entry in "${STARTED[@]}"; do kill -TERM -- -"${entry%%:*}" 2> /dev/null; done
  echo "Stopped. Logs: $LOGS"
  exit 0
}
trap stop_all INT TERM

wait_for() {  # seconds, description, test command...
  local seconds=$1 what=$2; shift 2
  for _ in $(seq 1 "$seconds"); do "$@" && return 0; sleep 1; done
  echo "  timed out waiting for $what"; return 1
}
localized() { timeout 3 ros2 topic echo --once /camera_lidar_bev/localization/status 2> /dev/null | grep -q '"localized"'; }

echo "3D BEV on ROS domain $ROS_DOMAIN_ID, map $MAP; logs in $LOGS"

echo "1/8 LiDAR 20 Hz"
if running 'ouster_ros/lib/ouster_ros/[o]s_driver'; then
  echo "  LiDAR driver already running (reused; its mode is whatever it was started with)"
else
  start lidar /usr/bin/python3 tools/start_lidar.py --params-file config/sensors/ouster_baseline.yaml --startup-timeout 90
  wait_for 100 "LiDAR ACTIVE" grep -q "LiDAR ACTIVE" "$LOGS/lidar.log" || stop_all
fi

echo "2/8 map localization"
if running 'tools/[l]idar_map_localizer.py'; then
  echo "  localizer already running (reused)"
else
  # --max-rate 25, above the LiDAR's 20 Hz: at exactly 20 the localizer's pacing (one start per 50 ms) locked in phase
  # with the scans and each scan waited 38 ms median (p95 62 ms) before processing (2026-12-05, 45k scans); at 25 a
  # scan is processed as it arrives, at the same load (20 scans/s arrive).
  start localization bash tools/run_localization_compare.sh --live --start-sensors --map "$MAP" --max-rate 25 \
    "${LOC_DISPLAY[@]}"
fi
echo "  waiting until localized (drive onto / stay on the mapped route)..."
wait_for 120 "localization" localized || echo "  continuing; RViz fills in once localized"

if [ "$DETECTOR" = centerpoint_ft ]; then
  echo "3/8 CenterPoint-FT 3D detection (fine-tuned, +-76.8 m)"
  if running 'tools/[c]enterpoint_ft_detector.py'; then echo "  detector already running (reused)"
  elif running '[l]idar_vehicle_detector --ros'; then
    echo "  ! the C++ CenterPoint is running and publishes the same topic: stop it first (or leave out --detector)"; stop_all
  elif [ ! -f ../models/centerpoint_pillar_ft/onnx/rpn.onnx ]; then echo "  ! ../models/centerpoint_pillar_ft is missing"; stop_all
  else
    [ -f "$MAP/ground_z_enu.npz" ] || /usr/bin/python3 tools/build_ground_grid.py --map "$MAP"  # road heights, once per map
    start detector "$ROOT/../.venv/bin/python" tools/centerpoint_ft_detector.py --map "$MAP" --max-rate "$FT_RATE" --score "$FT_SCORE"
  fi
else
  echo "3/8 CenterPoint 3D detection ($LIDAR_WINDOW window)"
  if running '[l]idar_vehicle_detector --ros'; then echo "  detector already running (reused, with the window it was started with)"
  elif running 'tools/[c]enterpoint_ft_detector.py'; then
    echo "  ! CenterPoint-FT is running and publishes the same topic: stop it first (or use --detector centerpoint_ft)"; stop_all
  else
    start detector ros2 launch bev_bringup lidar_vehicle_detector.launch.py model:=centerpoint window:=$LIDAR_WINDOW \
      odometry_topic:=/camera_lidar_bev/localization/odometry rviz:=false
  fi
fi

echo "4/8 RViz bridge"
running 'tools/[l]ocalization_rviz_bridge.py' && echo "  already running (reused)" || start bridge /usr/bin/python3 tools/localization_rviz_bridge.py --map "$MAP" --route "$ROUTE"

if [ $TRACKER = 1 ]; then
  echo "4b path tracker (Pure Pursuit, for the DBW bridge)"
  if running 'bev_path_tracking/[p]ath_tracker'; then echo "  already running (reused)"
  elif [ ! -x install/bev_path_tracking/lib/bev_path_tracking/path_tracker ]; then echo "  ! bev_path_tracking is not built (see docs/path_tracking.md)"
  else
    start tracker ros2 run bev_path_tracking path_tracker --ros-args --params-file config/tracking/pure_pursuit.yaml \
      -p reference_trajectory:=$ROUTE -p source_mode:=live_localization \
      -r /camera_lidar_bev/path_tracking/source_pose:=/camera_lidar_bev/localization/odometry "${TRACKER_SPEED[@]}"
  fi
fi

echo "5/8 object prediction"
running 'tools/[o]bject_prediction.py' && echo "  already running (reused)" || start prediction /usr/bin/python3 tools/object_prediction.py --map "$MAP" "${PRED_ARGS[@]}"

echo "6/8 planner + recording"
if running 'tools/[r]oute_planner.py'; then
  echo "  already running (reused)"
  [ ${#PLANNER_ARGS[@]} -gt 0 ] && echo "  ! --dbw: the running planner keeps its own settings; restart it for closed-loop planning"
else
  start planner /usr/bin/python3 tools/route_planner.py --map "$MAP" --route "$ROUTE" "${PLANNER_ARGS[@]}"
fi
if [ $SPEED_ONLY = 1 ]; then
  echo "6b speed-only planner output (-> /camera_lidar_bev/speed_planner/status, mila_run.py --speed-only)"
  running 'tools/[s]peed_status.py' && echo "  already running (reused)" || start speedstatus /usr/bin/python3 tools/speed_status.py
elif [ $DBW = 1 ]; then
  echo "6b planner relay (planner speed -> /camera_lidar_bev/path_tracking/status_planned, the DBW bridge's input)"
  running 'tools/[p]lanner_relay.py' && echo "  already running (reused)" || start relay /usr/bin/python3 tools/planner_relay.py
fi

if [ $PLOTS = 1 ]; then
  echo "7/8 planner charts"
  running 'tools/[p]lanner_plots.py' && echo "  already running (reused)" || start plots /usr/bin/python3 tools/planner_plots.py
else
  echo "7/8 planner charts: off (--plots to show them)"
fi

echo "8/8 BEV scene + RViz"
running 'tools/[b]ev_scene_markers.py' && echo "  scene already running (reused)" || start scene /usr/bin/python3 tools/bev_scene_markers.py --map "$MAP" --route "$ROUTE"
[ -f "$MAP/hdmap/hdmap3d_enu.json" ] && { running 'tools/[h]dmap_publisher.py' && echo "  HD map already running (reused)" || start hdmap /usr/bin/python3 tools/hdmap_publisher.py --map "$MAP"; }
running 'rviz2 -d config/rviz/[b]ev_planning_3d.rviz' && echo "  RViz already open (reused)" || start rviz rviz2 -d config/rviz/bev_planning_3d.rviz
if [ $SPEED_MONITOR = 1 ]; then  # read-only speed window (+ data/speed_monitor_<UTC>.csv)
  running 'tools/[s]peed_monitor.py' && echo "  speed monitor already open (reused)" || start speedmon /usr/bin/python3 tools/speed_monitor.py
fi

echo
REC="(planner was already running: see its own output)"
if [ -e "$LOGS/planner.log" ]; then
  wait_for 15 "planner recording folder" grep -q "recording " "$LOGS/planner.log" > /dev/null
  REC=$(grep -o "recording [^ ]*" "$LOGS/planner.log" | tail -1 | cut -d' ' -f2)
fi
echo "Running. Recording: ${REC:-unknown, see $LOGS/planner.log}. Press Ctrl+C to stop what this script started."
while true; do
  for entry in "${STARTED[@]}"; do
    pid=${entry%%:*} name=${entry#*:}
    if ! kill -0 "$pid" 2> /dev/null && [ ! -e "$LOGS/.$name.reported" ]; then
      echo "  ! $name exited; last lines of $LOGS/$name.log:"; tail -5 "$LOGS/$name.log" | sed 's/^/      /'
      touch "$LOGS/.$name.reported"
    fi
  done
  sleep 5
done
