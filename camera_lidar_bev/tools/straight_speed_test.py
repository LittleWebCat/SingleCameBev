#!/usr/bin/env python3
"""Straight-line speed test through the (unmodified) DBW bridge, WITHOUT the BEV stack.

Publishes the path-tracking status message the bridge drives from, by itself: wheel straight
(steering 0), and a smooth raised-cosine speed profile 0 -> peak -> 0 that starts on the first
engage=True heartbeat (mila_run "drive"), then holds 0 for good.

There is no localization here. The fields the bridge checks for live localization are filled in
by this script, so that safety guarantee does NOT hold: use only on an empty, straight stretch with
the e-stop in hand. The car does not steer -- the wheel is held straight.

estimated_speed_mps echoes the board's measured speed from /bev_dbw/bridge_status (0x741) when the
board sends it, else 0 (and the printout says "no feedback").

    python3 tools/straight_speed_test.py --peak-mph 10 --up-s 2.5 --down-s 2.5
    # bridge: mila_run.py ... --topic /camera_lidar_bev/path_tracking/status_straight
"""
import argparse
import json
import math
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


class StraightSpeedTest(Node):
    def __init__(self, a):
        super().__init__('straight_speed_test')
        self.a = a
        self.start = None
        self.meas_mph = None
        self.meas_mono = None
        self.last_print = 0.
        self.pub = self.create_publisher(String, a.out_topic, 10)
        self.create_subscription(Bool, a.engage_topic, self.on_engage, 10)
        self.create_subscription(String, a.bridge_status_topic, self.on_bridge_status, 10)
        self.create_timer(1/a.rate, self.tick)
        self.get_logger().info(f'publishing {a.out_topic} at {a.rate:.0f} Hz: wheel straight, 0 -> {a.peak_mph} mph '
                               f'in {a.up_s} s -> 0 in {a.down_s} s, starting at the first engage=True')

    def on_engage(self, msg):
        if msg.data and self.start is None:
            self.start = time.monotonic()
            self.get_logger().info('engaged: profile started')

    def on_bridge_status(self, msg):
        try:
            mph = (json.loads(msg.data).get('telemetry') or {}).get('meas_mph')
        except (ValueError, AttributeError):
            return
        if isinstance(mph, (int, float)) and math.isfinite(mph) and mph >= 0:
            self.meas_mph, self.meas_mono = float(mph), time.monotonic()

    def tick(self):
        now = time.monotonic()
        t = -1. if self.start is None else now-self.start
        speed = profile(t, self.a.peak_mph*MPH, self.a.up_s, self.a.down_s)
        fresh = self.meas_mono is not None and now-self.meas_mono < .5
        estimated = self.meas_mph*MPH if fresh else 0.
        fields = {
            'frame': 'enu', 'source_stamp_ns': self.get_clock().now().nanoseconds,
            'source_mode': 'live_localization', 'pose_reference': 'rear_axle',
            'diagnostic_only': True, 'tracking_valid': True, 'targets_valid': True,
            'vehicle_transform_verified': True, 'state': 'tracking',
            'steering_rad': 0., 'curvature_per_m': 0., 'target_speed_mps': speed,
            'estimated_speed_mps': estimated, 'lateral_error_m': 0., 'heading_error_rad': 0.,
            'steering_saturated': False, 'straight_speed_test': True}
        self.pub.publish(String(data=json.dumps(fields)))
        if now-self.last_print >= .5:
            state = ('waiting for engage' if self.start is None else
                     'done, holding 0' if t >= self.a.up_s+self.a.down_s else f't={t:4.1f} s')
            car = f'{self.meas_mph:5.1f} mph' if fresh else 'no feedback'
            print(f'  {state:18s} target {speed/MPH:5.1f} mph   car {car}', flush=True)
            self.last_print = now


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--peak-mph', type=float, default=10.)
    p.add_argument('--up-s', type=float, default=2.5)
    p.add_argument('--down-s', type=float, default=2.5)
    p.add_argument('--rate', type=float, default=20.)
    p.add_argument('--out-topic', default='/camera_lidar_bev/path_tracking/status_straight')
    p.add_argument('--engage-topic', default='/bev_dbw/engage')
    p.add_argument('--bridge-status-topic', default='/bev_dbw/bridge_status')
    a = p.parse_args()
    if not 0 < a.peak_mph <= 15:
        p.error('--peak-mph must be in (0, 15] (the bridge caps at 15 mph)')
    if not 1 <= a.up_s <= 30 or not 1 <= a.down_s <= 30:
        p.error('--up-s and --down-s must be 1..30 s')
    if not 10 <= a.rate <= 50:
        p.error('--rate must be 10..50 Hz')
    rclpy.init()
    node = StraightSpeedTest(a)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
