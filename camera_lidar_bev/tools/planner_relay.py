#!/usr/bin/env python3
"""Planner speed into the (unmodified) DBW bridge.

The bridge drives from one message, the path tracker's status, and its target_speed_mps only slows
for curves and the route end. This relay republishes that message with

    target_speed_mps = min(tracker target, planner plan speed at (now - plan stamp) + --lookahead-s)

so stop lines, traffic lights, the vehicle ahead and speed zones reach the bridge. Every other field
(steering, pose stamp, validity flags, estimated speed) passes through unchanged.

  * planner state missing, stale (> --planner-timeout-s) or off_route -> target_speed_mps = 0 (stop)
  * tracker status stops arriving -> nothing is published, and the bridge's own timeout stops the car

    python3 tools/planner_relay.py
    # bridge: mila_run.py ... --topic /camera_lidar_bev/path_tracking/status_planned
"""
import argparse
import json
import math
import time

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import String

MPH = 0.44704
STOPPED = .05  # m/s: planned speeds below this are sent as 0


def finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def plan_speed(plan, at):
    """Linear interpolation of the plan's v at time `at` (s from the plan stamp)."""
    t, v = plan
    if at <= t[0]:
        return v[0]
    if at >= t[-1]:
        return v[-1]
    i = next(k for k in range(1, len(t)) if t[k] >= at)
    a = (at-t[i-1])/(t[i]-t[i-1])
    return v[i-1]+a*(v[i]-v[i-1])


def parse_plan(payload):
    """(stamp_s, (t, v), mode) from the planner's JSON, or raise ValueError with the reason."""
    fields = json.loads(payload)
    mode = fields.get('mode')
    plan = fields.get('plan')
    if mode == 'off_route' or not isinstance(plan, dict):
        raise ValueError('off_route')
    t, v = plan.get('t'), plan.get('v')
    if not isinstance(t, list) or not isinstance(v, list) or len(t) != len(v) or len(t) < 2:
        raise ValueError('plan_shape')
    if not all(finite(x) for x in t+v) or any(b <= a for a, b in zip(t, t[1:])) or not all(0 <= x <= 40 for x in v):
        raise ValueError('plan_values')
    stamp = fields.get('stamp')
    if not finite(stamp) or stamp <= 0:
        raise ValueError('plan_stamp')
    return float(stamp), ([float(x) for x in t], [float(x) for x in v]), mode


class PlannerRelay(Node):
    def __init__(self, a):
        super().__init__('planner_relay')
        self.a = a
        self.plan = None            # (stamp_s, (t, v), mode, received_mono)
        self.reason = 'waiting_for_planner'
        self.last_print = 0.
        self.pub = self.create_publisher(String, a.out_topic, 10)
        self.create_subscription(String, a.planner_topic, self.on_plan, 10)
        self.create_subscription(String, a.in_topic, self.on_status, 10)
        self.get_logger().info(f'{a.in_topic} + {a.planner_topic} -> {a.out_topic} '
                               f'(planner lookahead {a.lookahead_s} s, stop if the plan is older than '
                               f'{a.planner_timeout_s} s)')

    def on_plan(self, msg):
        try:
            stamp, plan, mode = parse_plan(msg.data)
        except (ValueError, TypeError, AttributeError) as error:
            self.plan, self.reason = None, str(error)
            return
        self.plan, self.reason = (stamp, plan, mode, time.monotonic()), 'ok'

    def planner_speed(self):
        """(speed m/s or None, reason)."""
        if self.plan is None:
            return None, self.reason
        stamp, plan, mode, received = self.plan
        age = self.get_clock().now().nanoseconds/1e9-stamp
        if time.monotonic()-received > self.a.planner_timeout_s or not -.05 <= age <= self.a.planner_timeout_s:
            return None, 'planner_stale'
        speed = plan_speed(plan, max(0., age)+self.a.lookahead_s)
        return (0. if speed < STOPPED else speed), mode

    def on_status(self, msg):
        try:
            fields = json.loads(msg.data)
        except ValueError:
            return
        if not isinstance(fields, dict):
            return
        tracker = fields.get('target_speed_mps')
        planned, why = self.planner_speed()
        if finite(tracker):
            fields['target_speed_mps'] = min(float(tracker), planned) if planned is not None else 0.
        fields['planner_relay'] = {'planner_mps': planned, 'tracker_mps': tracker, 'reason': why}
        self.pub.publish(String(data=json.dumps(fields)))
        now = time.monotonic()
        if now-self.last_print >= 1.:
            out = fields.get('target_speed_mps')
            est = fields.get('estimated_speed_mps')
            fmt = lambda x: f'{x/MPH:5.1f}' if finite(x) else '  -  '
            print(f'  send {fmt(out)} mph   (planner {fmt(planned)}, tracker {fmt(tracker)}, car {fmt(est)})  {why}',
                  flush=True)
            self.last_print = now


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--in-topic', default='/camera_lidar_bev/path_tracking/status')
    p.add_argument('--planner-topic', default='/camera_lidar_bev/planner/state')
    p.add_argument('--out-topic', default='/camera_lidar_bev/path_tracking/status_planned')
    p.add_argument('--lookahead-s', type=float, default=1.0,
                   help='take the plan speed this far ahead (the car answers ~1 s late)')
    p.add_argument('--planner-timeout-s', type=float, default=.5)
    a = p.parse_args()
    if not 0 <= a.lookahead_s <= 2:
        p.error('--lookahead-s must be 0..2')
    if not 0 < a.planner_timeout_s <= 1:
        p.error('--planner-timeout-s must be in (0, 1]')
    rclpy.init()
    node = PlannerRelay(a)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
