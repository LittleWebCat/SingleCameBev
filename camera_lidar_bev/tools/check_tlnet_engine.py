#!/usr/bin/env python3
"""Compare the TLNet FP16 TensorRT engine with the FP32 ONNX model on the same frames (accuracy of the deployment).

Frames: JPEG/PNG files (--images 'dir/*.jpg') or, with --topic, --frames live images taken from the narrow camera
every --every-s seconds. For each frame both models run (the ONNX model through OpenCV DNN on the CPU, as in its
README) and the script reports: the largest difference of any class score and of the box values of confident
candidates (raw outputs), and whether the final detections (score >= 0.25, NMS per class) are the same boxes with
the same classes. Writes the frames it used to --save if given.

  ../.venv/bin/python tools/check_tlnet_engine.py --topic /camera/front_narrow/image_raw --frames 40
  ../.venv/bin/python tools/check_tlnet_engine.py --images 'frames/*.jpg'
"""
import argparse
import glob
from pathlib import Path
import time

import cv2
import numpy as np

from tlnet_trt import CLASSES, STRIP_H, STRIP_W, TLNet, default_engine

ROOT = Path(__file__).resolve().parents[1]


def onnx_boxes(out, conf=0.25, iou=0.6):
    p = out.T
    scores = p[:, 4:]
    cls, sc = scores.argmax(1), scores.max(1)
    keep = sc >= conf
    p, cls, sc = p[keep], cls[keep], sc[keep]
    boxes = np.stack([p[:, 0] - p[:, 2] / 2, p[:, 1] - p[:, 3] / 2, p[:, 0] + p[:, 2] / 2, p[:, 1] + p[:, 3] / 2], 1)
    res = []
    for c in np.unique(cls):
        idx = np.where(cls == c)[0]
        xywh = [[float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])] for b in boxes[idx]]
        for j in np.array(cv2.dnn.NMSBoxes(xywh, sc[idx].tolist(), conf, iou)).reshape(-1):
            res.append((*boxes[idx[j]].tolist(), CLASSES[c], float(sc[idx[j]])))
    return res


def same(a, b, tol_iou=0.9):
    """Final detections a and b: matched pairs with the same class and IoU >= tol_iou."""
    def iou(p, q):
        w = min(p[2], q[2]) - max(p[0], q[0]); h = min(p[3], q[3]) - max(p[1], q[1])
        if w <= 0 or h <= 0:
            return 0.0
        i = w * h
        return i / ((p[2] - p[0]) * (p[3] - p[1]) + (q[2] - q[0]) * (q[3] - q[1]) - i)
    used, match = set(), 0
    for x in a:
        best = max(((iou(x, y), j) for j, y in enumerate(b) if j not in used and y[4] == x[4]), default=(0, None))
        if best[1] is not None and best[0] >= tol_iou:
            used.add(best[1])
            match += 1
    return match


def live_frames(topic, n, every):
    import rclpy
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import Image
    from traffic_light_detector import to_bgr
    rclpy.init()
    node = rclpy.create_node('check_tlnet_engine')
    got, last = [], [0.0]

    def cb(m):
        if time.monotonic() - last[0] >= every and len(got) < n:
            last[0] = time.monotonic()
            got.append(to_bgr(m).copy())
    node.create_subscription(Image, topic, cb, QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))
    t0 = time.monotonic()
    while len(got) < n and time.monotonic() - t0 < n * every + 20:
        rclpy.spin_once(node, timeout_sec=0.1)
    node.destroy_node()
    rclpy.try_shutdown()
    return got


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--images')
    parser.add_argument('--topic')
    parser.add_argument('--frames', type=int, default=40)
    parser.add_argument('--every-s', type=float, default=0.5)
    parser.add_argument('--onnx', type=Path, default=ROOT.parent / 'models/tlnet/tlnet_n_all3y.onnx')
    parser.add_argument('--engine', type=Path, default=default_engine())
    parser.add_argument('--save', type=Path)
    args = parser.parse_args()
    frames = [cv2.imread(f) for f in sorted(glob.glob(args.images))] if args.images else live_frames(args.topic, args.frames, args.every_s)
    if not frames:
        raise SystemExit('no frames')
    if args.save:
        args.save.mkdir(parents=True, exist_ok=True)
        for k, f in enumerate(frames):
            cv2.imwrite(str(args.save / f'{k:04d}.jpg'), f)
    net = cv2.dnn.readNetFromONNX(str(args.onnx))
    det = TLNet(args.engine)
    d_score, d_box, n_a, n_b, n_match = 0.0, 0.0, 0, 0, 0
    for f in frames:
        strip = f[:STRIP_H, :STRIP_W][:, :, ::-1].astype(np.float32) / 255.0
        net.setInput(np.ascontiguousarray(strip.transpose(2, 0, 1)[None]))
        ref = net.forward()[0]
        eng = det.raw(f)
        d_score = max(d_score, float(np.abs(ref[4:] - eng[4:]).max()))
        conf = ref[4:].max(0) >= 0.1
        if conf.any():
            d_box = max(d_box, float(np.abs(ref[:4, conf] - eng[:4, conf]).max()))
        a, b = onnx_boxes(ref), det(f)
        n_a, n_b, n_match = n_a + len(a), n_b + len(b), n_match + same(a, b)
    print(f'{len(frames)} frames: largest score difference {d_score:.4f}, largest box difference (candidates scoring '
          f'>= 0.1) {d_box:.2f} px; final detections ONNX FP32 {n_a}, engine FP16 {n_b}, same box and class {n_match}')


if __name__ == '__main__':
    main()
