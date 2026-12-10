#!/usr/bin/env python3
"""Speed-only planner output for the DBW bridge: the route planner's speed, no steering.

For driving with another steering controller (the MiLa steering device): this car's DBW board only does speed. The
planner (tools/route_planner.py) already plans speed only, along the route, from the localized pose: stop signs, the
cross-traffic wait at the T-junctions, lights, the car ahead, curves, turns and speed zones. This node republishes its
state in the message shape the bridge reads (the path tracker's status), without the Pure Pursuit tracker:

    target_speed_mps   = plan speed at (now - plan stamp) + --lookahead-s; 0 if the plan is stale
    steering_rad       = 0, steering_saturated = false, speed_only = true (the bridge's --speed-only ignores it)
    lateral_error_m, heading_error_rad = the planner's, for the bridge's start check (on the route, facing along it)
    estimated_speed_mps = the planner's measured speed
    tracking_valid     = false while the planner is off the route (the bridge then ramps down and latches a stop)

    python3 tools/speed_status.py
    # bridge: mila_run.py --speed-only ...   (reads /camera_lidar_bev/speed_planner/status)
"""
import argparse
import json
import time

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import String

from planner_relay import MPH, STOPPED, finite, parse_plan, plan_speed


def status_from_plan(fields, now_s, lookahead_s, timeout_s):
    """The bridge's status message for one planner state (dict), or None if it has no usable stamp."""
    stamp = fields.get('stamp')
    if not finite(stamp) or stamp <= 0:
        return None
    measured = fields.get('measured') or {}
    vx = measured.get('vx') if isinstance(measured, dict) else None
    out = {'frame': 'enu', 'source_mode': 'live_localization', 'pose_reference': 'rear_axle',
           'diagnostic_only': True, 'vehicle_transform_verified': True, 'targets_valid': True,
           'source_stamp_ns': int(round(float(stamp) * 1e9)), 'state': 'tracking',
           'steering_rad': 0.0, 'steering_saturated': False, 'speed_only': True,
           'estimated_speed_mps': max(0.0, float(vx)) if finite(vx) else 0.0,
           'lateral_error_m': fields.get('lateral_error') if finite(fields.get('lateral_error')) else None,
           'heading_error_rad': fields.get('heading_error') if finite(fields.get('heading_error')) else None}
    try:
        _, plan, mode = parse_plan(json.dumps(fields))
    except (ValueError, TypeError):
        out.update(tracking_valid=False, target_speed_mps=0.0, reason=fields.get('mode') or 'no_plan')
        return out
    age = now_s - float(stamp)
    if not -.05 <= age <= timeout_s:
        out.update(tracking_valid=True, target_speed_mps=0.0, reason='planner_stale')
        return out
    speed = plan_speed(plan, max(0.0, age) + lookahead_s)
    out.update(tracking_valid=True, target_speed_mps=0.0 if speed < STOPPED else float(speed), reason=mode)
    return out


class SpeedStatus(Node):
    def __init__(self, a):
        super().__init__('speed_status')
        self.a = a
        self.last_print = 0.
        self.pub = self.create_publisher(String, a.out_topic, 10)
        self.create_subscription(String, a.planner_topic, self.on_plan, 10)
        self.get_logger().info(f'{a.planner_topic} -> {a.out_topic} (speed only, lookahead {a.lookahead_s} s, '
                               f'0 if the plan is older than {a.planner_timeout_s} s)')

    def on_plan(self, msg):
        try:
            fields = json.loads(msg.data)
        except ValueError:
            return
        if not isinstance(fields, dict):
            return
        out = status_from_plan(fields, self.get_clock().now().nanoseconds / 1e9, self.a.lookahead_s,
                               self.a.planner_timeout_s)
        if out is None:
            return
        self.pub.publish(String(data=json.dumps(out)))
        now = time.monotonic()
        if now - self.last_print >= 1.:
            self.last_print = now
            print(f"  send {out['target_speed_mps'] / MPH:5.1f} mph   (car {out['estimated_speed_mps'] / MPH:5.1f} mph)  "
                  f"{out['reason']}{'' if out['tracking_valid'] else '  -> bridge stops'}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--planner-topic', default='/camera_lidar_bev/planner/state')
    p.add_argument('--out-topic', default='/camera_lidar_bev/speed_planner/status')
    p.add_argument('--lookahead-s', type=float, default=1.0,
                   help='take the plan speed this far ahead (the car answers ~1 s late)')
    p.add_argument('--planner-timeout-s', type=float, default=.5)
    a = p.parse_args()
    if not 0 <= a.lookahead_s <= 2:
        p.error('--lookahead-s must be 0..2')
    if not 0 < a.planner_timeout_s <= 1:
        p.error('--planner-timeout-s must be in (0, 1]')
    rclpy.init()
    node = SpeedStatus(a)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
