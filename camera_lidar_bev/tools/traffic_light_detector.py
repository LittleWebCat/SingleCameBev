#!/usr/bin/env python3
"""Live traffic-light detection and colour on the narrow front camera with TLNet (TensorRT FP16).

Subscribes to the narrow camera (/camera/front_narrow/image_raw, 1024 x 768) keeping only the newest image: a worker
thread always takes the latest frame, so a slow moment drops frames instead of building a delay. Each frame goes
through tools/tlnet_trt.py (GPU pre-processing, the FP16 engine on a lowest-priority CUDA stream, GPU NMS; about
1-2 ms). Lights are followed frame to frame (box overlap): a light is 'stable' once seen in 2 of its last 3 frames,
and its colour is the majority of its last 5 detections (one misread frame does not flip it). Classes: red, yellow,
green (a vehicle signal facing the car with that lamp lit) and other (back / side, pedestrian, unlit). Yellow is not
validated yet (see models/tlnet/tlnet_n_all3y_README.md: one yellow-arrow label fixed, still few yellow examples).
--engine models/tlnet/tlnet_n_all3_fp16.engine or tlnet_n_full_fp16.engine runs an earlier model (full missed most red
lights on overcast days).

Publishes:
  /camera_lidar_bev/traffic_lights/detections  vision_msgs/Detection2DArray, every detection of the frame (image stamp)
  /camera_lidar_bev/traffic_lights/state       std_msgs/String JSON: lights with id, colour, score, box, stable; 'main'
                                               = the stable red / yellow / green light with the largest box; timing
  /camera_lidar_bev/traffic_lights/image       annotated image (--annotate-hz, 0 = off)
and logs rates, inference time and image-to-result latency every 5 s. Read-only: it commands nothing.

  source /opt/ros/jazzy/setup.bash && source install/setup.bash
  ../.venv/bin/python tools/traffic_light_detector.py [--image-topic /camera/front_narrow/image_raw] [--show]
"""
import argparse
from collections import Counter, deque
import json
import os
from pathlib import Path
import threading
import time

import cv2
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import String
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose

from tlnet_trt import STRIP_H, TLNet, default_engine

DRAW = {'red': (40, 40, 255), 'yellow': (0, 210, 255), 'green': (60, 220, 60), 'other': (200, 200, 200)}


def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


class Lights:
    """Frame-to-frame association of detections: stability and colour vote per light."""

    def __init__(self, history=5, max_missed=3):
        self.tracks, self.next_id, self.history, self.max_missed = [], 1, history, max_missed

    def update(self, dets):
        for t in self.tracks:
            t['seen'].append(False)
        used = set()
        for t in sorted(self.tracks, key=lambda t: -t['score']):
            best = max(((iou(t['box'], d[:4]), j) for j, d in enumerate(dets) if j not in used), default=(0.0, None))
            if best[1] is not None and best[0] >= 0.3:
                d = dets[best[1]]
                used.add(best[1])
                t['box'], t['score'] = list(d[:4]), d[5]
                t['colours'].append(d[4])
                t['seen'][-1] = True
        for j, d in enumerate(dets):
            if j not in used:
                self.tracks.append({'id': self.next_id, 'box': list(d[:4]), 'score': d[5],
                                    'colours': deque([d[4]], maxlen=self.history), 'seen': deque([True], maxlen=3)})
                self.next_id += 1
        self.tracks = [t for t in self.tracks if any(list(t['seen'])[-self.max_missed:])]
        out = []
        for t in self.tracks:
            if not t['seen'][-1]:
                continue
            colour = Counter(t['colours']).most_common(1)[0][0]
            out.append({'id': t['id'], 'colour': colour, 'score': round(t['score'], 3), 'box': [round(v, 1) for v in t['box']],
                        'stable': sum(t['seen']) >= 2, 'votes': dict(Counter(t['colours']))})
        return out


def to_bgr(msg):
    data = np.frombuffer(msg.data, np.uint8)
    if msg.encoding in ('bgr8', 'rgb8'):
        img = data.reshape(msg.height, msg.step)[:, :msg.width * 3].reshape(msg.height, msg.width, 3)
        return img if msg.encoding == 'bgr8' else img[:, :, ::-1]
    raise ValueError(f'unsupported encoding {msg.encoding}')


def annotate(img, lights, stats):
    view = img.copy()
    cv2.line(view, (0, STRIP_H), (view.shape[1], STRIP_H), (90, 90, 90), 1)  # what the network sees: above this line
    for L in lights:
        x0, y0, x1, y1 = (int(round(v)) for v in L['box'])
        c = DRAW[L['colour']]
        cv2.rectangle(view, (x0, y0), (x1, y1), c, 2 if L['stable'] else 1)
        cv2.putText(view, f"{L['colour']} {L['score']:.2f}" + ('' if L['stable'] else ' ?'), (x0, max(y0 - 4, 12)), 0, 0.45, c, 1)
    cv2.rectangle(view, (0, view.shape[0] - 24), (view.shape[1], view.shape[0]), (0, 0, 0), -1)
    cv2.putText(view, stats, (6, view.shape[0] - 7), 0, 0.5, (255, 255, 255), 1)
    return view


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--image-topic', default='/camera/front_narrow/image_raw')
    parser.add_argument('--engine', type=Path, default=default_engine())
    parser.add_argument('--conf', type=float, default=0.25)
    parser.add_argument('--iou', type=float, default=0.6)
    parser.add_argument('--max-hz', type=float, default=30.0, help='process at most this many frames per second')
    parser.add_argument('--annotate-hz', type=float, default=10.0, help='annotated image rate (0 = none)')
    parser.add_argument('--show', action='store_true', help='also show the annotated image in a window')
    parser.add_argument('--nice', type=int, default=5, help='lower this process CPU priority')
    args = parser.parse_args()
    if args.nice:
        os.nice(args.nice)
    det = TLNet(args.engine, args.conf, args.iou)
    rclpy.init()
    node = rclpy.create_node('traffic_light_detector')
    log = node.get_logger()
    det_pub = node.create_publisher(Detection2DArray, '/camera_lidar_bev/traffic_lights/detections', 5)
    state_pub = node.create_publisher(String, '/camera_lidar_bev/traffic_lights/state', 5)
    img_pub = node.create_publisher(Image, '/camera_lidar_bev/traffic_lights/image', 2)
    latest = {'msg': None, 'received': 0, 'at': time.monotonic()}
    cond = threading.Condition()

    def on_image(m):
        with cond:
            latest['msg'] = m
            latest['received'] += 1
            latest['at'] = time.monotonic()
            cond.notify()

    node.create_subscription(Image, args.image_topic, on_image, QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))
    lights = Lights()
    stats = {'processed': 0, 'infer': deque(maxlen=300), 'latency': deque(maxlen=300), 'total': deque(maxlen=300),
             't_log': time.monotonic(), 'received_at_log': 0, 'processed_at_log': 0, 'last_annot': 0.0, 'line': ''}
    stop = threading.Event()

    def worker():
        min_dt = 1.0 / args.max_hz if args.max_hz > 0 else 0.0
        last = 0.0
        while not stop.is_set():
            with cond:
                while latest['msg'] is None and not stop.is_set():
                    cond.wait(0.5)
                msg, latest['msg'] = latest['msg'], None
            if msg is None:
                continue
            if time.monotonic() - last < 0.7 * min_dt:  # slack: camera frames arrive with jitter around 1/fps
                continue
            last = time.monotonic()
            try:
                t0 = time.perf_counter()
                img = to_bgr(msg)
                t1 = time.perf_counter()
                dets = det(img)
                t2 = time.perf_counter()
                tracked = lights.update(dets)
                out = Detection2DArray()
                out.header = msg.header
                for x0, y0, x1, y1, c, s in dets:
                    d = Detection2D()
                    d.header = msg.header
                    d.bbox.center.position.x, d.bbox.center.position.y = (x0 + x1) / 2, (y0 + y1) / 2
                    d.bbox.size_x, d.bbox.size_y = x1 - x0, y1 - y0
                    h = ObjectHypothesisWithPose()
                    h.hypothesis.class_id, h.hypothesis.score = c, s
                    d.results.append(h)
                    out.detections.append(d)
                det_pub.publish(out)
                stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
                now = node.get_clock().now().nanoseconds * 1e-9
                latency = (now - stamp) * 1000
                main_light = max((L for L in tracked if L['stable'] and L['colour'] != 'other'),
                                 key=lambda L: L['box'][3] - L['box'][1], default=None)
                state_pub.publish(String(data=json.dumps({
                    'stamp': round(stamp, 3), 'lights': tracked, 'main': None if main_light is None else
                    {'id': main_light['id'], 'colour': main_light['colour'], 'score': main_light['score']},
                    'infer_ms': round((t2 - t1) * 1000, 2), 'latency_ms': round(latency, 1)})))
                stats['processed'] += 1
                stats['infer'].append((t2 - t1) * 1000)
                stats['total'].append((time.perf_counter() - t0) * 1000)
                stats['latency'].append(latency)
                if (args.annotate_hz > 0 or args.show) and now - stats['last_annot'] >= 1.0 / max(args.annotate_hz, 1e-3):
                    stats['last_annot'] = now
                    view = annotate(img, tracked, stats['line'])
                    if args.annotate_hz > 0:
                        im = Image()
                        im.header, im.height, im.width, im.encoding = msg.header, view.shape[0], view.shape[1], 'bgr8'
                        im.step, im.data = view.shape[1] * 3, view.tobytes()
                        img_pub.publish(im)
                    if args.show:
                        cv2.imshow('traffic lights (TLNet)', view)
                        if cv2.waitKey(1) in (27, ord('q')):
                            stop.set()
                dt = time.monotonic() - stats['t_log']
                if dt >= 5.0:
                    inf, lat, tot = (np.array(stats[k]) for k in ('infer', 'latency', 'total'))
                    rx = (latest['received'] - stats['received_at_log']) / dt
                    px = (stats['processed'] - stats['processed_at_log']) / dt
                    colours = Counter(L['colour'] for L in tracked if L['stable'])
                    stats['line'] = (f"in {rx:.1f} Hz  out {px:.1f} Hz  TLNet {np.median(inf):.1f} ms  "
                                     f"image->result {np.median(lat):.0f} ms  lights {dict(colours) or '-'}")
                    log.info(f'{stats["line"]} | per frame {np.median(tot):.1f} ms (p95 {np.percentile(tot, 95):.1f}), '
                             f'TLNet p95 {np.percentile(inf, 95):.1f} ms, latency p95 {np.percentile(lat, 95):.0f} ms')
                    stats['t_log'], stats['received_at_log'], stats['processed_at_log'] = time.monotonic(), latest['received'], stats['processed']
            except Exception:  # noqa: BLE001
                if stop.is_set() or not rclpy.ok():  # Ctrl+C shuts ROS down before stop is set: leave quietly
                    return
                raise

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    log.info(f'TLNet {args.engine.name} on {args.image_topic} (newest frame only, max {args.max_hz:g} Hz); '
             f'publishing /camera_lidar_bev/traffic_lights/{{detections,state,image}}')
    warned = 0.0
    try:
        while rclpy.ok() and not stop.is_set():
            rclpy.spin_once(node, timeout_sec=0.2)
            quiet = time.monotonic() - latest['at']
            if quiet > 2.0 and time.monotonic() - warned > 5.0:  # say so instead of going silent
                warned = time.monotonic()
                log.warn(f'no camera image for {quiet:.0f} s on {args.image_topic}: camera stopped, or the ROS (DDS) '
                         'network interface went away (e.g. Wi-Fi changed); restart this script')
    except (KeyboardInterrupt, ExternalShutdownException):  # Ctrl+C: stop quietly
        pass
    finally:
        stop.set()
        thread.join(timeout=2)
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
