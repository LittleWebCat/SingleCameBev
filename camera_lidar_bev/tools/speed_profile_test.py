#!/usr/bin/env python3
"""One scripted speed test through the (unmodified) DBW bridge: smooth 0 -> peak -> 0 mph.

Relays /camera_lidar_bev/path_tracking/status to a test topic and replaces target_speed_mps with
a profile; steering and every other field stay the tracker's own, so the car still follows the
route. The profile starts on the first engage=True heartbeat (mila_run "drive") and is a raised
cosine: 0 -> peak over --up-s, then peak -> 0 over --down-s, then 0 for good. It never exceeds the
tracker's own speed (curves, route end) and never runs again until restarted.

    python3 tools/speed_profile_test.py --peak-mph 10 --up-s 5 --down-s 5
    # bridge: mila_run.py ... --topic /camera_lidar_bev/path_tracking/status_profile
"""
import argparse
import json
import math
import signal
import time

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import Bool, String

MPH = 0.44704


def profile(t, peak, up, down):
    """Raised-cosine ramp up then down; 0 before 0 and after up+down."""
    if t < 0 or t >= up+down:
        return 0.
    if t < up:
        return peak*.5*(1-math.cos(math.pi*t/up))
    return peak*.5*(1+math.cos(math.pi*(t-up)/down))


class SpeedProfile(Node):
    def __init__(self, a):
        super().__init__('speed_profile_test')
        self.a = a
        self.start = None
        self.last_print = 0.
        self.pub = self.create_publisher(String, a.out_topic, 10)
        self.create_subscription(String, a.in_topic, self.on_status, 10)
        self.create_subscription(Bool, a.engage_topic, self.on_engage, 10)
        self.get_logger().info(f'{a.in_topic} -> {a.out_topic}: 0 -> {a.peak_mph} mph in {a.up_s} s, '
                               f'-> 0 in {a.down_s} s, starting at the first engage=True')

    def on_engage(self, msg):
        if msg.data and self.start is None:
            self.start = time.monotonic()
            self.get_logger().info('engaged: profile started')

    def on_status(self, msg):
        try:
            fields = json.loads(msg.data)
        except ValueError:
            return
        t = -1. if self.start is None else time.monotonic()-self.start
        wanted = profile(t, self.a.peak_mph*MPH, self.a.up_s, self.a.down_s)
        tracker = fields.get('target_speed_mps')
        if isinstance(tracker, (int, float)) and fields.get('targets_valid') is True:
            fields['target_speed_mps'] = min(float(tracker), wanted)
        fields['speed_profile_mps'] = wanted
        self.pub.publish(String(data=json.dumps(fields)))
        now = time.monotonic()
        if now-self.last_print >= .5:
            est = fields.get('estimated_speed_mps')
            state = 'waiting for engage' if self.start is None else ('done, holding 0' if t >= self.a.up_s+self.a.down_s
                                                                    else f't={t:4.1f} s')
            print(f'  {state:18s} target {fields.get("target_speed_mps", 0)/MPH if tracker is not None else 0:5.1f} mph'
                  f'   car {est/MPH if isinstance(est, (int, float)) else float("nan"):5.1f} mph', flush=True)
            self.last_print = now


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--peak-mph', type=float, default=10.)
    p.add_argument('--up-s', type=float, default=5.)
    p.add_argument('--down-s', type=float, default=5.)
    p.add_argument('--in-topic', default='/camera_lidar_bev/path_tracking/status')
    p.add_argument('--out-topic', default='/camera_lidar_bev/path_tracking/status_profile')
    p.add_argument('--engage-topic', default='/bev_dbw/engage')
    a = p.parse_args()
    if not 0 < a.peak_mph <= 15:
        p.error('--peak-mph must be in (0, 15] (the bridge caps at 15 mph)')
    if not 1 <= a.up_s <= 30 or not 1 <= a.down_s <= 30:
        p.error('--up-s and --down-s must be 1..30 s')
    rclpy.init()
    signal.signal(signal.SIGTERM, signal.default_int_handler)  # TERM behaves like Ctrl-C
    node = SpeedProfile(a)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
