"""LiDAR geometry and measurement models. ROS-agnostic.

Frames
  robot frame : origin = robot centre, x forward, y left
  LiDAR       : mounted at (LIDAR_OFFSET_X, 0) in the robot frame, beam angle 0 = robot forward, CCW positive
  world frame : arena, origin = bottom-left inner corner

Range-bearing model for a point landmark L = (lx, ly), seen from the LiDAR at s = (x, y) + d (cos th, sin th):
  h(x, L) = [ sqrt(dx^2 + dy^2),  atan2(dy, dx) - th ],   dx = lx - sx,  dy = ly - sy
"""
import numpy as np

from . import robot_params as rp
from .dead_reckoning import wrap_angle


# ---------------------------------------------------------------- geometry
def scan_to_robot(ranges, angles, valid=None, d=rp.LIDAR_OFFSET_X):
    """Polar beams -> (N, 2) points in the robot frame (invalid beams dropped)."""
    if valid is None:
        valid = np.isfinite(ranges)
    r, a = ranges[valid], angles[valid]
    return np.column_stack([d + r * np.cos(a), r * np.sin(a)])


def robot_to_world(points, pose):
    """(N, 2) robot-frame points -> world frame for robot pose (x, y, theta)."""
    x, y, th = pose
    c, s = np.cos(th), np.sin(th)
    return np.column_stack([x + c * points[:, 0] - s * points[:, 1],
                            y + s * points[:, 0] + c * points[:, 1]])


# ---------------------------------------------------------------- range-bearing model (EKF)
def range_bearing(pose, landmark, d=rp.LIDAR_OFFSET_X):
    """Expected measurement z_hat = h(pose, landmark) = [range, bearing]."""
    x, y, th = pose
    sx, sy = x + d * np.cos(th), y + d * np.sin(th)
    dx, dy = landmark[0] - sx, landmark[1] - sy
    return np.array([np.hypot(dx, dy), wrap_angle(np.arctan2(dy, dx) - th)])


def range_bearing_jacobians(pose, landmark, d=rp.LIDAR_OFFSET_X):
    """H_x = dh/d(pose) (2x3) and H_l = dh/d(landmark) (2x2)."""
    x, y, th = pose
    c, s = np.cos(th), np.sin(th)
    dx, dy = landmark[0] - (x + d * c), landmark[1] - (y + d * s)
    q = dx * dx + dy * dy
    r = np.sqrt(q)
    H_x = np.array([[-dx / r, -dy / r, d * (dx * s - dy * c) / r],
                    [dy / q, -dx / q, -d * (dx * c + dy * s) / q - 1.0]])
    H_l = np.array([[dx / r, dy / r],
                    [-dy / q, dx / q]])
    return H_x, H_l


def inverse_range_bearing(pose, z, d=rp.LIDAR_OFFSET_X):
    """Landmark position from a measurement z = [range, bearing] (used to initialise new landmarks)."""
    x, y, th = pose
    sx, sy = x + d * np.cos(th), y + d * np.sin(th)
    return np.array([sx + z[0] * np.cos(th + z[1]), sy + z[0] * np.sin(th + z[1])])



def inverse_range_bearing_jacobians(pose, z, d=rp.LIDAR_OFFSET_X):
    """G_x = dg/d(pose) (2x3) and G_z = dg/dz (2x2) of the inverse model
    g(pose, z) = [x + d cos(th) + r cos(th + phi),  y + d sin(th) + r sin(th + phi)]  (EKF-SLAM, new landmark)."""
    th = pose[2]
    r, phi = z
    ca, sa = np.cos(th + phi), np.sin(th + phi)
    G_x = np.array([[1.0, 0.0, -d * np.sin(th) - r * sa],
                    [0.0, 1.0, d * np.cos(th) + r * ca]])
    G_z = np.array([[ca, -r * sa],
                    [sa, r * ca]])
    return G_x, G_z

# ---------------------------------------------------------------- heading from walls
def wall_direction(points, max_gap=0.05, max_range=3.0):
    """Dominant wall direction (mod 90 deg) of a scan in the robot frame.

    Every pair of neighbouring points closer than max_gap forms a short segment with angle psi.
    Walls of a rectangular arena are at 0 or 90 deg, so psi is periodic with 90 deg: we average
    4*psi on the circle (weighted by segment length) and divide by 4.
    Returns (psi_dom [rad, in (-45, 45] deg], concentration in [0, 1], number of segments).
    """
    near = np.hypot(points[:, 0], points[:, 1]) < max_range
    p = points[near]
    seg = np.diff(p, axis=0)
    length = np.hypot(seg[:, 0], seg[:, 1])
    keep = (length > 1e-4) & (length < max_gap)
    if keep.sum() < 20:
        return np.nan, 0.0, int(keep.sum())
    psi, w = np.arctan2(seg[keep, 1], seg[keep, 0]), length[keep]
    C, S = np.sum(w * np.cos(4 * psi)), np.sum(w * np.sin(4 * psi))
    return np.arctan2(S, C) / 4.0, float(np.hypot(C, S) / w.sum()), int(keep.sum())


def heading_from_walls(psi_dom, theta_ref):
    """Absolute heading consistent with walls at k*90 deg, choosing the k closest to theta_ref.
    In the world, wall angle = theta + psi = k*pi/2  ->  theta = k*pi/2 - psi."""
    k = np.round((theta_ref + psi_dom) / (np.pi / 2))
    return k * np.pi / 2 - psi_dom
