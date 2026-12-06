"""Read a ROS 2 bag (mcap) into plain numpy arrays. Only this module knows about ROS."""
from pathlib import Path

import numpy as np
from rosbags.highlevel import AnyReader
from rosbags.typesys import Stores, get_typestore


def _stamp(msg):
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


def quaternion_to_yaw(x, y, z, w):
    return np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


class SensorLog:
    """All signals of one bag as numpy arrays. Time is in seconds, relative to the first message."""

    def __init__(self, wheel_vels, imu, odom, wheel_ticks):
        self.wheel_vels = wheel_vels    # columns: t, left [rad/s], right [rad/s]
        self.imu = imu                  # columns: t, gyro_z [rad/s]
        self.odom = odom                # columns: t, x [m], y [m], yaw [rad]  (robot's own odom frame)
        self.wheel_ticks = wheel_ticks  # columns: t, ticks_left, ticks_right


class BagReader:
    """Reads the topics we need from a bag folder."""

    TOPICS = ('/robot_9/wheel_vels', '/robot_9/imu', '/robot_9/odom', '/robot_9/wheel_ticks')

    def __init__(self, ns='/robot_9'):
        self.ns = ns
        self.typestore = get_typestore(Stores.ROS2_JAZZY)

    def read(self, bag_dir):
        rows = {t: [] for t in self.TOPICS}
        with AnyReader([Path(bag_dir)], default_typestore=self.typestore) as reader:
            conns = [c for c in reader.connections if c.topic in self.TOPICS]
            for conn, _, raw in reader.messages(connections=conns):
                m = reader.deserialize(raw, conn.msgtype)
                if conn.topic.endswith('wheel_vels'):
                    rows[conn.topic].append((_stamp(m), m.velocity_left, m.velocity_right))
                elif conn.topic.endswith('imu'):
                    rows[conn.topic].append((_stamp(m), m.angular_velocity.z))
                elif conn.topic.endswith('odom'):
                    p, q = m.pose.pose.position, m.pose.pose.orientation
                    rows[conn.topic].append((_stamp(m), p.x, p.y, quaternion_to_yaw(q.x, q.y, q.z, q.w)))
                elif conn.topic.endswith('wheel_ticks'):
                    rows[conn.topic].append((_stamp(m), m.ticks_left, m.ticks_right))

        arrays = {t: np.array(sorted(r)) for t, r in rows.items()}
        t0 = min(a[0, 0] for a in arrays.values())
        for a in arrays.values():
            a[:, 0] -= t0
        log = SensorLog(*(arrays[t] for t in self.TOPICS))
        log.t0 = t0
        return log

    def read_scans(self, bag_dir, topic='/scan', t0=None):
        """LiDAR scans. t0: absolute start time to subtract (e.g. SensorLog.t0), default = first scan."""
        times, ranges = [], []
        with AnyReader([Path(bag_dir)], default_typestore=self.typestore) as reader:
            conns = [c for c in reader.connections if c.topic == topic]
            for conn, _, raw in reader.messages(connections=conns):
                m = reader.deserialize(raw, conn.msgtype)
                times.append(_stamp(m))
                ranges.append(np.asarray(m.ranges, dtype=float))
                angle_min, angle_inc = m.angle_min, m.angle_increment
                range_min, range_max = m.range_min, m.range_max
        times = np.array(times)
        angles = angle_min + angle_inc * np.arange(len(ranges[0]))
        return ScanLog(times - (times[0] if t0 is None else t0), angles, np.array(ranges),
                       range_min, range_max)


class ScanLog:
    """LiDAR scans: t (N,), angles (B,) [rad, 0 = robot forward, CCW], ranges (N, B) [m]."""

    def __init__(self, t, angles, ranges, range_min, range_max):
        self.t, self.angles, self.ranges = t, angles, ranges
        self.range_min, self.range_max = range_min, range_max

    def valid(self):
        """Boolean mask (N, B) of usable range readings."""
        r = self.ranges
        return np.isfinite(r) & (r > self.range_min) & (r < self.range_max)
