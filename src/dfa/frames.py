"""Express the robot's own /odom (baseline only, never a filter input) in our arena frame."""
import numpy as np

from .dead_reckoning import wrap_angle


def odom_to_arena(odom, start_pose):
    """odom: (N, 4) [t, x, y, yaw] in the robot's odom frame -> (N, 3) poses in the arena frame.
    The first odom pose is aligned with the known start pose."""
    x0, y0, yaw0 = odom[0, 1:4]
    dx, dy = odom[:, 1] - x0, odom[:, 2] - y0
    rot = start_pose[2] - yaw0
    c, s = np.cos(rot), np.sin(rot)
    x = start_pose[0] + c * dx - s * dy
    y = start_pose[1] + s * dx + c * dy
    th = wrap_angle(odom[:, 3] + rot)
    return np.column_stack([x, y, th])
