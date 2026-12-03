# Real time on the Jetson AGX Thor: what was changed, and what it costs

Everything done to the models, the processes and the system to run the camera + LiDAR pipeline live on the
car's NVIDIA Jetson AGX Thor, with the measured effect of each change. Details live in the linked documents; this
page is the overview.

**Platform.** Jetson AGX Thor, JetPack 7 (CUDA 13.0, TensorRT 10.13, GPU compute capability 11.0), 14 CPU cores,
125 GB memory shared by CPU and GPU, power mode 120 W. Ouster OS-1-128 LiDAR over Ethernet; seven USB cameras,
the Xsens IMU and a network adapter behind one chain of USB 2.0 hubs; Septentrio GPS on USB.

**Budget.** LiDAR 20 Hz (50 ms per scan); cameras 30 Hz; far-vehicle cameras: exposure to planner within 100 ms
(95th percentile) with LiDAR detection and localization keeping 17 / 18 Hz
([far-vehicle test plan](far_vehicle_camera_test_plan.md)).

## The live pipeline, measured

| Part | Runs as | Rate / time | Measured | Detail |
| --- | --- | --- | --- | --- |
| Ouster LiDAR | `os_driver`, **1024x20** | 20.0 Hz, 131k points per scan | live, 2026-11-24 | [live guide](live_3d_planning.md) |
| Map localization | Python scan matcher, `--max-rate 20` | 17.9 Hz | live, 2026-11-24 | [mapping / localization](lidar_imu_mapping.md) |
| CenterPoint (default) | C++ / TensorRT FP16, 3 sweeps on the GPU | **9.9 ms** per scan offline (p95 13.8); 10.9 ms live node on replay (p95 15.2); boxes 17.2 Hz live | 2026-11-28 / 11-24 | [LiDAR detection](lidar_vehicle_detection.md) |
| CenterPoint fine-tuned (alternative) | Python, Triton + TensorRT (FP32 encoder, FP16 2D net), 10 sweeps | **15 ms** scan to boxes at 20 Hz (p95 17), clocks locked | live replay, 20 Hz | [live guide](live_3d_planning.md), `models/centerpoint_pillar_ft/README.md` |
| Traffic lights (TLNet) | Python, TensorRT FP16, narrow camera 1024x768 | 1-2 ms inference | live | `tools/traffic_light_detector.py`, `models/tlnet/` |
| Camera objects (YOLO11n) | C++ / TensorRT FP16, 640 px | 1.27 ms alone; 1.2-1.3 ms median, 3.7-4.1 ms p99 with 4 cameras x 30 Hz + LiDAR | 2026-11 | [far-vehicle test plan](far_vehicle_camera_test_plan.md) |
| Object tracking + prediction | Python (numpy / scipy) | per detection message (about 17 Hz) | live | [prediction](prediction_development.md) |
| Route planner | Python | about 3 ms per plan, about 18 Hz | live / simulation | [live guide](live_3d_planning.md) |
| RViz bridge, 3D view | Python, RViz | 22 % of one core (bridge) | live | [live guide](live_3d_planning.md) |

**Not live:** TransFusion-L / BEVFusion-L takes about 200 ms per scan in PyTorch (5x the old CenterPoint), see
[TransFusion-L](lidar_transfusion.md) and [the comparison](lidar_detector_comparison.md).

## What was changed

### 1. System setup

| Change | Why | Effect |
| --- | --- | --- |
| **Start the LiDAR in 1024x20 before localization** (`tools/start_lidar.py --params-file config/sensors/ouster_baseline.yaml`; `run_bev_3d.sh` does this) | `run_localization_compare.sh --start-sensors` starts the Ouster in 2048x10 when no driver runs | 20 Hz instead of 10 Hz; half the points per scan |
| **Localization capped at 20 Hz** (`--max-rate 20`) | the old default (5 Hz) and the dense mode made targets ~0.35 s old | 17.9 Hz; in 2048x10 the scan mode alone was ~143 ms of ~213 ms input latency |
| **Lock the clocks: `sudo jetson_clocks`** (until the next reboot) | by default the CPU cores mostly run at 972 MHz of 2.6 GHz and the GPU clock varies | fine-tuned detector 19-20 ms -> 15 ms per scan (27-30 -> 19 ms before its GPU kernels) |
| **Power mode 120 W** (`nvpmodel`) | full GPU / CPU budget | - |
| **DDS receive buffers**: `config/transport/dds_sysctl.conf` (`rmem_max` 16 MB) and `CYCLONEDDS_URI=config/transport/cyclonedds_large_clouds.xml` (16 MB socket buffer, unicast payloads) for every process | 20 Hz 131k-point clouds and camera images dropped with default buffers | no dropped clouds; bulk data stays off the LiDAR Ethernet interface |

### 2. Models converted to TensorRT

| Model | Engine | Notes |
| --- | --- | --- |
| CenterPoint-PointPillar (nuScenes) | FP16 backbone + head, pillar encoder as a CUDA kernel | `tools/build_lidar_centerpoint_engine.py`; network 4.5 ms alone |
| CenterPoint fine-tuned on this rig | pillar encoder FP32 (or fused Triton kernel), 2D network **FP16 channel-last (`rpn_fp16_hwc8`)** | built once on the Thor (~5 min); `models/centerpoint_pillar_ft` |
| YOLO11n camera objects | FP16, 640 px | 1.27 ms |
| TLNet traffic lights | FP16 (`trtexec --fp16`) | built from `models/tlnet/tlnet_n_all3y.onnx` by `run_traffic_lights.sh` if missing |

**Engines are tied to the GPU and TensorRT version that built them**: they are not in git, and the tools rebuild
them when missing. An engine built elsewhere logs "Using an engine plan file across different models of devices"
and should be rebuilt. ONNX and weights are in git through Git LFS (`git lfs install` before cloning).

### 3. Data paths moved onto the GPU

**CenterPoint (C++), 3 sweeps: 47 -> 9.9 ms per scan** ([details](lidar_vehicle_detection.md)):
- Older scans stay on the GPU (each scan uploaded once), are moved into the newest scan's frame and grouped into
  pillars in CUDA (`src/centerpoint_gpu_pillars.cu`): point preparation 16.6 -> 0.6 ms.
- The pillar feature kernel runs one warp per pillar (`src/centerpoint_vfe.cu`); Nsight Systems showed the earlier
  kernel at 84 % of the GPU time. Feature kernel + network 23.4 -> 8.3 ms.
- Detections unchanged: 99.94 % of boxes at score >= 0.3 match the CPU path. `gpu_sweep_merge: false` keeps it.

**CenterPoint fine-tuned (Python): 41-43 -> 15 ms** ([details](live_3d_planning.md)):

| Step | Before | After | How |
| --- | --- | --- | --- |
| Parse the cloud | 5.5 ms | 0.6 ms | bytes copied once (shared CPU/GPU memory), unpacked by a Triton kernel |
| Input points + pillars | 9 ms | 2.7 ms | Triton, bit-identical to the reference |
| Pillar encoder + scatter | 14 ms | 1.5 ms | one fused Triton pass in registers; the TensorRT encoder wrote a ~370 MB intermediate through shared memory |
| 2D network input | 7.5 ms | 6.2 ms | FP16 channel-last canvas, the engine's own layout (no reformat) |
| Decode boxes | 6.6 ms | 1 ms | all heatmap cells gathered on the GPU at once, vectorised NMS |

99.9 % of the boxes are within 1 cm of the unoptimised path. `--no-triton` falls back.

**Traffic lights (TLNet):** GPU pre-processing and GPU NMS around the FP16 engine, 1-2 ms per frame.

### 4. Scheduling: the LiDAR first, never a backlog

- **GPU priorities:** the fine-tuned CenterPoint runs on the GPU's **highest-priority** stream, TLNet on the
  **lowest**, so traffic-light inference never delays 3D detection.
- **Newest data only:** TLNet's worker always takes the latest image (a slow moment drops frames instead of
  building delay); the fine-tuned detector puts every scan into its sweep buffer but runs the network only on the
  newest (at most `--ft-max-rate` per second; 10 halves its GPU use without gaps in the sweeps).
- **Contention measured:** with 4 cameras x 30 Hz and LiDAR 20 Hz together, YOLO stays 1.2-1.3 ms median and
  CenterPoint's network 3.7 ms median: the networks are not the bottleneck, the work around them is.

### 5. CPU fixes

| Problem | Fix | Effect |
| --- | --- | --- |
| The RViz bridge used **780 %** CPU | per-scan (N x 3) @ (3 x 3) products made OpenBLAS spin threads on every core: `OPENBLAS_NUM_THREADS=1` before importing numpy, in every per-scan Python tool | ~22 % of one core |
| Python per-scan loops | vectorised (numpy), GPU where it matters; planner about 3 ms per plan | - |
| Planner speed estimate differentiated the end of a quadratic fit (unstable in closed loop) | linear fit over 0.5 s for velocity, quadratic over 1 s for acceleration | stable; see [issues](issues_and_solutions.md) |

### 6. Keeping it running

| Problem | Fix |
| --- | --- |
| **Narrow (traffic-light) camera stops streaming** after kernel errors `uvcvideo ...: Non-zero status (-75) in video completion handler` (USB 2.0 overflow on the shared hub chain); the device opens but delivers no frames | the camera bridge closes and reopens a stalled stream after `reopen_after_s` (2 s); `run_traffic_lights.sh` does not reuse a stalled camera process. If it stays wedged only a USB reset helps: `echo 0 \| sudo tee /sys/bus/usb/devices/1-4.2.3.3/authorized; sleep 1; echo 1 \| sudo tee /sys/bus/usb/devices/1-4.2.3.3/authorized` (or replug). A stalled camera makes the planner treat lights as unknown |
| **USB hub port moved** (2026-12-02: all cameras 1-4.1.x.y -> 1-4.2.x.y, narrow = hub port 3.3) | `run_traffic_lights.sh` matches `4.N.3.3`; other tools and calibration manifests still name 4.1 ports |
| **Replugging a hub kills every camera stream** (all `/dev/videoN` re-enumerate; running bridges keep dead handles) | restart the camera launch |
| A restart command killed its own shell (`pkill -f` matched it) | stop processes by PID or exact argument match (launchers do) |

### 7. Built for the Thor

- **spconv** (sparse 3D convolution, for TransFusion-L offline) has no build for compute 11.0 / CUDA 13: cumm
  patched (architecture 11.0, C++17 for CUDA 13's libcu++), spconv built against it, run with
  `SPCONV_DISABLE_JIT=1 CUMM_DISABLE_JIT=1` ([TransFusion-L](lidar_transfusion.md)).
- PyTorch 2.13 (CUDA 13) in `.venv`, TensorRT 10.13 system-wide; OpenPCDet ops not compiled (inference stubs).

## Whole-pipeline load (GPU, CPU, memory, power)

**Not measured yet with everything running together.** Each part above was timed on its own or in pairs; total GPU
/ CPU / memory / power with the full stack, cameras and traffic lights live has not been recorded. The only
recording with raw scans (2026-10-10) is in the dense 2048x10 mode and cannot exercise localization, prediction
and planning as a drive does, so a replay would misstate the load.

Measure it with the stack up (parked on the route is enough for the steady load; a drive adds traffic):

```bash
cd /home/agxthor/SingleCameraBev/camera_lidar_bev
source /opt/ros/jazzy/setup.bash && source install/setup.bash
export ROS_DOMAIN_ID=1 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp CYCLONEDDS_URI=file://$PWD/config/transport/cyclonedds_large_clouds.xml
/usr/bin/python3 tools/measure_pipeline_load.py --seconds 60 --label "full stack, centerpoint, traffic lights"
```

[`tools/measure_pipeline_load.py`](../tools/measure_pipeline_load.py) records `tegrastats` (per-core CPU load and
clock, RAM, temperatures, GPU / CPU / input power; on this Thor `tegrastats` has no GPU-load field) and `nvidia-smi`
GPU utilisation every second, CPU and memory of each pipeline process, and the key topic rates; it writes
`data/pipeline_load_<UTC>/summary.md` to paste here.

| Measurement | Idle baseline (2026-12-03, nothing running, desktop on) | Full stack |
| --- | --- | --- |
| GPU utilisation, mean | 7.7 % | to measure |
| CPU load, 14 cores, mean | 3.8 % | to measure |
| RAM used | 6.8 of 125.8 GB | to measure |
| Power: GPU / CPU+SOC+memory / input | 6.6 / 8.1 / 27.7 W | to measure |
| Clocks | not locked (972 MHz) | lock first |

## Still open

- Whole-pipeline load (above).
- Far-vehicle cameras: MJPG decode on the CPU (1600x1200 at 30 fps) is the expected bottleneck; the Thor's hardware
  JPEG decoder is the planned fix ([test plan](far_vehicle_camera_test_plan.md)).
- The fine-tuned detector's 2D network (5-6 ms) is its largest part; INT8 / FP8 would need calibration and an
  accuracy check.
- TransFusion-L needs FP16 / compiled / TensorRT sparse convolution before any live use.
- CenterPoint's velocity output (head channels 8-9) is not decoded; prediction would gain from it.
