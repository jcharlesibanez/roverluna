"""ROS 2 bridge. Needs a sourced ROS 2 installation (rclpy is not on PyPI).

Subscribes   scan_cloud (PointCloud2), imu (Imu), odom (Odometry), joint_states (JointState),
             battery_state (BatteryState), illuminance (Illuminance, optional)
Publishes    cmd_vel (Twist)

Conventions follow REP 103: x forward, y left, z up. joint_states must list the four wheels in
`wheel_names` order (left front, left rear, right front, right rear), with velocity and effort filled in.
"""

from __future__ import annotations

import time

import numpy as np
import torch

from ..robots import ROVERLING
from ..sensors import SensorFrame
from .interface import cloud_to_beams

WHEELS = ("wheel_left_front", "wheel_left_rear", "wheel_right_front", "wheel_right_rear")


def quat_to_up_yaw(x, y, z, w):
    """Body-frame up vector, and heading, from an orientation quaternion."""
    up = np.array([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], np.float32)
    return up / np.linalg.norm(up), float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def build_frame(cloud, up, gyro, wheel_rad_s, wheel_nm, soc, temp_k, light, position, yaw) -> SensorFrame:
    """Assemble readings in SI units into the frame the policy expects."""
    T = lambda a: torch.as_tensor(np.asarray(a, np.float32))
    v, t = np.asarray(wheel_rad_s) * ROVERLING.wheel_radius, np.asarray(wheel_nm) / ROVERLING.max_torque
    return SensorFrame(T(cloud_to_beams(cloud)), T(up), T(gyro), T([v[:2].mean(), v[2:].mean()]), T([t[:2].mean(), t[2:].mean()]),
                       T(soc), T(temp_k), T(light), T(position), T(yaw))


class Ros2Robot:
    period = 0.2

    def __init__(self, namespace="roverling0", stale_after=0.5):
        try:
            import rclpy
            from geometry_msgs.msg import Twist
            from nav_msgs.msg import Odometry
            from rclpy.qos import qos_profile_sensor_data as sensor_qos
            from sensor_msgs.msg import BatteryState, Illuminance, Imu, JointState, PointCloud2
        except ImportError as e:
            raise RuntimeError("ROS 2 was not found. Source your ROS 2 setup file first, for example /opt/ros/<distro>/setup.bash") from e
        self.rclpy, self.Twist, self.stale_after = rclpy, Twist, stale_after
        if not rclpy.ok():
            rclpy.init()
        self.node = rclpy.create_node("roverluna_pilot", namespace=namespace)
        self.msgs, self.when = {}, {}
        for topic, kind in (("scan_cloud", PointCloud2), ("imu", Imu), ("odom", Odometry), ("joint_states", JointState),
                            ("battery_state", BatteryState), ("illuminance", Illuminance)):
            self.node.create_subscription(kind, topic, lambda m, k=topic: self._store(k, m), sensor_qos)
        self.pub = self.node.create_publisher(Twist, "cmd_vel", 1)

    def _store(self, key, msg):
        self.msgs[key], self.when[key] = msg, time.monotonic()

    def read(self):
        self.rclpy.spin_once(self.node, timeout_sec=0.0)
        for _ in range(12):
            self.rclpy.spin_once(self.node, timeout_sec=0.001)
        now = time.monotonic()
        for k in ("scan_cloud", "imu", "odom", "joint_states"):
            if now - self.when.get(k, -1e9) > self.stale_after:
                return None
        if "battery_state" not in self.msgs:
            return None
        from sensor_msgs_py import point_cloud2

        m = self.msgs
        pts = point_cloud2.read_points_numpy(m["scan_cloud"], field_names=("x", "y", "z"), skip_nans=True)
        o, g = m["imu"].orientation, m["imu"].angular_velocity
        up, _ = quat_to_up_yaw(o.x, o.y, o.z, o.w)
        p, q = m["odom"].pose.pose.position, m["odom"].pose.pose.orientation
        _, yaw = quat_to_up_yaw(q.x, q.y, q.z, q.w)
        js = m["joint_states"]
        try:
            i = [list(js.name).index(n) for n in WHEELS]
            speed, torque = [js.velocity[k] for k in i], [js.effort[k] for k in i]
        except (ValueError, IndexError):
            return None  # a wheel is missing from the message
        b = m["battery_state"]
        light = m["illuminance"].illuminance / 98.0 if "illuminance" in m else 0.0  # lux to W/m^2 for sunlight
        temp = b.temperature + 273.15 if np.isfinite(b.temperature) else 285.0
        return build_frame(pts, up, [g.x, g.y, g.z], speed, torque, b.percentage, temp, light, [p.x, p.y, p.z], yaw)

    def send(self, v, w):
        t = self.Twist()
        t.linear.x, t.angular.z = float(v), float(w)
        self.pub.publish(t)

    def stop(self):
        self.send(0.0, 0.0)
