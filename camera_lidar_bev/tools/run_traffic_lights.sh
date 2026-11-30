#!/usr/bin/env bash
# Live traffic lights on the narrow front camera: starts the camera (USB 4.1.3.3, 1024x768 @ 30, rig_20261125) if it
# is not running yet, then tools/traffic_light_detector.py (TLNet FP16 engine). Ctrl+C stops what this started.
# Builds the TensorRT engine from models/tlnet/tlnet_n_all3y.onnx first if it is missing (engines are per GPU).
# An earlier model: add --engine ../models/tlnet/tlnet_n_all3_fp16.engine (or tlnet_n_full_fp16.engine)
#
#   bash tools/run_traffic_lights.sh [--show] [other traffic_light_detector.py options]
#   Also starts tools/traffic_light_mapper.py (live colour per mapped light / signal for the 3D view; needs map
#   localization, i.e. run_bev_3d.sh running).
#   --show: window with the camera, the boxes (thick = stable) and the mapped lights projected into it
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd); cd "$ROOT"
MODELS=$ROOT/../models/tlnet
export PATH=/usr/bin:$PATH
set +u; source /opt/ros/jazzy/setup.bash; source /home/agxthor/sensors_ws/install/setup.bash; source install/setup.bash; set -u
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-1} RMW_IMPLEMENTATION=rmw_cyclonedds_cpp DISPLAY=${DISPLAY:-:1}
export CYCLONEDDS_URI=file://$ROOT/config/transport/cyclonedds_large_clouds.xml
LOGS=$ROOT/data/traffic_lights_$(date -u +%Y%m%dT%H%M%SZ); mkdir -p "$LOGS"; STARTED=()
start() { local name=$1; shift; setsid "$@" > "$LOGS/$name.log" 2>&1 < /dev/null & STARTED+=("$!"); echo "  started $name (log $LOGS/$name.log)"; }
stop_all() { trap - INT TERM EXIT; for (( i=${#STARTED[@]}-1; i>=0; i-- )); do kill -INT -- -"${STARTED[$i]}" 2> /dev/null; done
  sleep 2; for p in "${STARTED[@]}"; do kill -TERM -- -"$p" 2> /dev/null; done; echo "Stopped. Logs: $LOGS"; exit 0; }
trap stop_all INT TERM EXIT

if [ ! -s "$MODELS/tlnet_n_all3y_fp16.engine" ]; then
  echo "Building the TensorRT engine (once, ~3 min)..."
  /usr/src/tensorrt/bin/trtexec --onnx="$MODELS/tlnet_n_all3y.onnx" --fp16 --saveEngine="$MODELS/tlnet_n_all3y_fp16.engine" \
    --memPoolSize=workspace:256 > "$MODELS/build.log" 2>&1 || { echo "engine build failed: $MODELS/build.log"; exit 1; }
fi
cam=front_narrow
dev=/dev/v4l/by-path/platform-a80aa10000.usb-usb-0:4.1.3.3:1.0-video-index0
if pgrep -f "__node:=${cam}_camera_bridge" > /dev/null; then echo "  narrow camera already running"
elif [ ! -e "$dev" ]; then echo "  ! narrow camera not connected ($dev)"; exit 1
elif fuser "$(readlink -f "$dev")" > /dev/null 2>&1; then echo "  ! narrow camera busy (another program has it)"; exit 1
else
  start camera ros2 run bev_sensor_bridge camera_bridge --ros-args -r __node:=${cam}_camera_bridge -r __ns:=/camera_lidar_bev \
    --params-file config/sensors/front_camera.yaml -p device:=$dev -p width:=1024 -p height:=768 -p fps:=30.0 -p fourcc:=MJPG \
    -p frame_id:=camera_${cam}_optical_frame -p calibration_file:=$ROOT/config/calibration/rig_20261125/${cam}_1024x768.yaml \
    -p image_topic:=/camera/$cam/image_raw -p camera_info_topic:=/camera/$cam/camera_info
  sleep 3
fi
DET_ARGS=(); MAP_ARGS=()
for a in "$@"; do [ "$a" = "--show" ] && MAP_ARGS+=(--show) || DET_ARGS+=("$a"); done  # one window: the mapper's
echo "Traffic lights on ROS domain $ROS_DOMAIN_ID (Ctrl+C to stop):"
start detector "$ROOT/../.venv/bin/python" tools/traffic_light_detector.py "${DET_ARGS[@]}"
DET=$!
# mapped lights' live colours for the 3D view (needs localization from run_bev_3d.sh; says so when it has none)
start mapper /usr/bin/python3 tools/traffic_light_mapper.py "${MAP_ARGS[@]}"
tail -n +1 -f "$LOGS/mapper.log" --pid="$DET" | grep --line-buffered -v "QFontDatabase\|Qt no longer ships fonts" &
tail -n +1 -f "$LOGS/detector.log" --pid="$DET" | grep --line-buffered -v "QFontDatabase\|Qt no longer ships fonts" &
wait "$DET"
