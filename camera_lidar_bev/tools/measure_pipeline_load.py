#!/usr/bin/env python3
"""Measure the whole live pipeline's load on the Thor: GPU, CPU, memory, power, per-process use and topic rates.

Read-only: run it while the stack is up (bash tools/run_bev_3d.sh, traffic lights, cameras ...) for --seconds.
  * system: tegrastats every second (per-core CPU load and clock, RAM, temperatures, VDD_GPU / VDD_CPU_SOC_MSS / VIN
    power; on this Thor tegrastats has no GPU-load field) and nvidia-smi GPU utilisation every second;
  * per process: CPU (% of one core, from /proc utime + stime) and resident memory of every pipeline process found
    by command line (os_driver, localizer, detectors, prediction, planner, cameras, YOLO, traffic lights, RViz ...);
  * topics (if rclpy imports, i.e. ROS sourced): message rates of the key topics on ROS_DOMAIN_ID;
  * power mode (nvpmodel -q) and whether the clocks look locked (all CPU cores at their maximum).
Writes data/pipeline_load_<UTC>/summary.json and summary.md (a table for docs/thor_realtime.md).

  source /opt/ros/jazzy/setup.bash && source install/setup.bash
  export ROS_DOMAIN_ID=1 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp CYCLONEDDS_URI=file://$PWD/config/transport/cyclonedds_large_clouds.xml
  /usr/bin/python3 tools/measure_pipeline_load.py --seconds 60 [--label "parked, full stack, centerpoint_ft"]
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import threading
import time

import psutil

ROOT = Path(__file__).resolve().parents[1]
# (label, command-line pattern); the first match wins, so specific patterns come first.
PROCESSES = [
    ('LiDAR driver (os_driver)', r'ouster_ros/os_driver'),
    ('Map localization', r'lidar_map_localizer\.py'),
    ('Localization map view', r'localization_map_view\.py'),
    ('GPS bridge', r'septentrio_gps\.py'),
    ('CenterPoint fine-tuned (Python/TensorRT)', r'centerpoint_ft_detector\.py'),
    ('CenterPoint (C++/TensorRT)', r'bev_lidar_detection/lidar_vehicle_detector'),
    ('RViz bridge', r'localization_rviz_bridge\.py'),
    ('Object prediction', r'object_prediction\.py'),
    ('Route planner', r'route_planner\.py'),
    ('Planner charts', r'planner_plots\.py'),
    ('Speed monitor', r'speed_monitor\.py'),
    ('Path tracker', r'bev_path_tracking/path_tracker'),
    ('BEV scene markers', r'bev_scene_markers\.py'),
    ('Traffic-light detector (TLNet)', r'traffic_light_detector\.py'),
    ('Traffic-light mapper', r'traffic_light_mapper\.py'),
    ('Camera bridges', r'bev_sensor_bridge/camera_bridge'),
    ('Camera YOLO detectors', r'bev_visualization/camera_object_detector'),
    ('RViz', r'(^|/)rviz2( |$)'),
    ('Recording (ros2 bag)', r'ros2 bag record|rosbag2'),
]
TOPICS = [
    ('/points', 'sensor_msgs/msg/PointCloud2'),
    ('/camera_lidar_bev/localization/odometry', 'nav_msgs/msg/Odometry'),
    ('/camera_lidar_bev/lidar_detections_3d', 'vision_msgs/msg/Detection3DArray'),
    ('/camera_lidar_bev/prediction/objects', 'std_msgs/msg/String'),
    ('/camera_lidar_bev/planner/state', 'std_msgs/msg/String'),
    ('/camera_lidar_bev/traffic_lights/state', 'std_msgs/msg/String'),
    ('/camera/front_narrow/image_raw', 'sensor_msgs/msg/Image'),
    ('/camera/front_wide/image_raw', 'sensor_msgs/msg/Image'),
]
TEGRA = {'ram': re.compile(r'RAM (\d+)/(\d+)MB'), 'cpu': re.compile(r'CPU \[([^\]]*)\]'),
         'power': re.compile(r'(VDD_GPU|VDD_CPU_SOC_MSS|VIN_SYS_5V0|VIN) (\d+)mW'), 'temp': re.compile(r'(\w+)@([\d.]+)C')}


def tegrastats(seconds, out):
    proc = subprocess.Popen(['tegrastats', '--interval', '1000'], stdout=subprocess.PIPE, text=True)
    end = time.time() + seconds
    for line in proc.stdout:
        ram = TEGRA['ram'].search(line)
        cores = [c.split('@') for c in TEGRA['cpu'].search(line).group(1).split(',')] if TEGRA['cpu'].search(line) else []
        sample = {'ram_mb': int(ram.group(1)) if ram else None, 'ram_total_mb': int(ram.group(2)) if ram else None,
                  'cpu_load': [float(c[0].rstrip('%')) for c in cores if c[0] != 'off'],
                  'cpu_mhz': [int(c[1]) for c in cores if len(c) > 1],
                  'power_mw': {k: int(v) for k, v in TEGRA['power'].findall(line)},
                  'temp_c': {k: float(v) for k, v in TEGRA['temp'].findall(line)}}
        out.append(sample)
        if time.time() > end:
            break
    proc.terminate()


def gpu_util(seconds, out):
    end = time.time() + seconds
    while time.time() < end:
        r = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu', '--format=csv,noheader,nounits'],
                           capture_output=True, text=True)
        try:
            out.append(float(r.stdout.strip().splitlines()[0]))
        except (ValueError, IndexError):
            pass
        time.sleep(1.0)


def processes(seconds, out):
    """CPU % of one core and RSS per label, from /proc counters over the whole window."""
    found = {}
    me = os.getpid()
    for p in psutil.process_iter(['pid', 'cmdline']):
        cmd = ' '.join(p.info['cmdline'] or [])
        if p.info['pid'] == me or not cmd:
            continue
        for label, pat in PROCESSES:
            if re.search(pat, cmd):
                found.setdefault(label, []).append(p)
                break
    start = {label: [(p, sum(p.cpu_times()[:2])) for p in ps if p.is_running()] for label, ps in found.items()}
    t0 = time.time()
    rss = {label: [] for label in found}
    while time.time() - t0 < seconds:
        for label, ps in found.items():
            total = 0
            for p in ps:
                try:
                    total += p.memory_info().rss
                except psutil.Error:
                    pass
            rss[label].append(total / 2**20)
        time.sleep(2.0)
    dt = time.time() - t0
    for label, ps in start.items():
        used = 0.0
        for p, c0 in ps:
            try:
                used += sum(p.cpu_times()[:2]) - c0
            except psutil.Error:
                pass
        out[label] = {'processes': len(ps), 'cpu_pct_of_one_core': round(100 * used / dt, 1),
                      'rss_mb_median': round(statistics.median(rss[label]), 0) if rss[label] else None}


def topic_rates(seconds, out):
    try:
        import rclpy
        from rclpy.qos import qos_profile_sensor_data
        from rosidl_runtime_py.utilities import get_message
    except ImportError:
        out['error'] = 'rclpy not importable (source ROS first)'
        return
    rclpy.init()
    node = rclpy.create_node('pipeline_load_probe')
    counts = {t: 0 for t, _ in TOPICS}
    for topic, kind in TOPICS:
        node.create_subscription(get_message(kind), topic, lambda m, t=topic: counts.__setitem__(t, counts[t] + 1),
                                 qos_profile_sensor_data)
    t0 = time.time()
    while time.time() - t0 < seconds:
        rclpy.spin_once(node, timeout_sec=0.05)
    dt = time.time() - t0
    out.update({t: round(c / dt, 2) for t, c in counts.items()})
    node.destroy_node()
    rclpy.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--seconds', type=float, default=60.0)
    parser.add_argument('--label', default='', help='what was running, e.g. "parked, full stack, centerpoint_ft"')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    out = args.out or ROOT / 'data' / f"pipeline_load_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    out.mkdir(parents=True, exist_ok=True)
    tegra, gpu, procs, rates = [], [], {}, {}
    workers = [threading.Thread(target=f, args=(args.seconds, o)) for f, o in
               ((tegrastats, tegra), (gpu_util, gpu), (processes, procs), (topic_rates, rates))]
    print(f'measuring for {args.seconds:g} s ...', flush=True)
    for w in workers:
        w.start()
    for w in workers:
        w.join()
    mode = subprocess.run(['nvpmodel', '-q'], capture_output=True, text=True).stdout.splitlines()
    loads = [statistics.mean(s['cpu_load']) for s in tegra if s['cpu_load']]
    mhz = [max(s['cpu_mhz']) for s in tegra if s['cpu_mhz']]
    power = {k: round(statistics.mean(s['power_mw'].get(k, 0) for s in tegra) / 1000, 1)
             for k in ('VDD_GPU', 'VDD_CPU_SOC_MSS', 'VIN')}
    summary = {
        'utc': datetime.now(timezone.utc).isoformat(timespec='seconds'), 'label': args.label, 'seconds': args.seconds,
        'power_mode': mode[0] if mode else None,
        'clocks_locked_guess': bool(mhz) and min(min(s['cpu_mhz']) for s in tegra if s['cpu_mhz']) >= 0.95 * max(mhz),
        'gpu_util_pct': {'mean': round(statistics.mean(gpu), 1), 'p95': round(sorted(gpu)[int(0.95 * (len(gpu) - 1))], 1)} if gpu else None,
        'cpu_load_pct_all_cores': {'mean': round(statistics.mean(loads), 1), 'max': round(max(loads), 1)} if loads else None,
        'cpu_cores': len(tegra[0]['cpu_load']) if tegra else None,
        'ram_used_mb': {'median': statistics.median(s['ram_mb'] for s in tegra), 'total': tegra[0]['ram_total_mb']} if tegra else None,
        'power_w_mean': power,
        'temp_c_max': {k: max(s['temp_c'].get(k, 0) for s in tegra) for k in ('cpu', 'gpu', 'tj')} if tegra else None,
        'processes': procs, 'topic_hz': rates,
    }
    (out / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
    lines = [f"# Pipeline load {summary['utc']} ({args.label or 'no label'})", '',
             f"{summary['power_mode']}; clocks locked: {summary['clocks_locked_guess']}; {args.seconds:g} s", '',
             '| System | Value |', '| --- | --- |',
             f"| GPU utilisation mean / p95 | {summary['gpu_util_pct']} |",
             f"| CPU load, all {summary['cpu_cores']} cores, mean / max | {summary['cpu_load_pct_all_cores']} |",
             f"| RAM used | {summary['ram_used_mb']} MB |",
             f"| Power (W): GPU / CPU+SOC+memory / input | {power['VDD_GPU']} / {power['VDD_CPU_SOC_MSS']} / {power['VIN']} |",
             f"| Max temperature (C) | {summary['temp_c_max']} |", '',
             '| Process | CPU (% of one core) | Memory (MB) |', '| --- | --- | --- |']
    lines += [f"| {k} ({v['processes']}) | {v['cpu_pct_of_one_core']} | {v['rss_mb_median']} |"
              for k, v in sorted(procs.items(), key=lambda kv: -kv[1]['cpu_pct_of_one_core'])]
    lines += ['', '| Topic | Hz |', '| --- | --- |'] + [f'| {k} | {v} |' for k, v in rates.items()]
    (out / 'summary.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    print(f'\nwrote {out}')


if __name__ == '__main__':
    main()
