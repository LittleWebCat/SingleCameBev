"""Read the MiLaRa target speed from a running ROS 2 stack."""

import json
import math
from time import monotonic_ns

from rclpy.node import Node
from std_msgs.msg import String

SPEED_ONLY_TOPIC = "/camera_lidar_bev/speed_planner/status"
PLANNER_RELAY_TOPIC = "/camera_lidar_bev/path_tracking/status_planned"

_MAX_TARGET_SPEED_MPS = 40.0
_FUTURE_TOLERANCE_NS = 50_000_000


class TargetSpeedReader:
    """Read target speed using a ROS node the caller spins in its executor."""

    def __init__(
        self,
        node: Node,
        *,
        topic: str = SPEED_ONLY_TOPIC,
        max_age_s: float = 0.5,
    ) -> None:
        self._max_age_ns = max_age_s * 1e9
        if not math.isfinite(self._max_age_ns) or self._max_age_ns <= 0:
            raise ValueError("max_age_s must be finite and positive")

        self._node = node
        self._latest: tuple[float, int, int] | None = None
        self._subscription = node.create_subscription(
            String, topic, self._on_status, 1
        )

    def _on_status(self, message: String) -> None:
        try:
            status = json.loads(message.data)
        except (ValueError, RecursionError):
            self._latest = None
            return

        if not isinstance(status, dict):
            self._latest = None
            return

        speed = status.get("target_speed_mps")
        stamp_ns = status.get("source_stamp_ns")
        if (
            status.get("tracking_valid") is True
            and status.get("targets_valid") is True
            and type(speed) in (int, float)
            and 0 <= speed <= _MAX_TARGET_SPEED_MPS
            and type(stamp_ns) is int
            and stamp_ns > 0
        ):
            self._latest = (float(speed), stamp_ns, monotonic_ns())
        else:
            self._latest = None

    def get_target_speed_mps(self) -> float | None:
        """Return a fresh target in m/s, or None if unavailable, invalid, or stale."""
        sample = self._latest
        if sample is None:
            return None

        speed, source_stamp_ns, received_ns = sample
        source_age_ns = self._node.get_clock().now().nanoseconds - source_stamp_ns
        receive_age_ns = monotonic_ns() - received_ns
        if (
            -_FUTURE_TOLERANCE_NS <= source_age_ns <= self._max_age_ns
            and receive_age_ns <= self._max_age_ns
        ):
            return speed
        return None
