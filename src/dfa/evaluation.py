"""Common evaluation tools (step 27): alignment, errors against a reference, drift. ROS-agnostic.

Reference: ICP poses of step 23 (scans taken while not turning), in the arena frame.
Methods that start at the tape pose (dead reckoning, /odom, EKF-SLAM) are moved by one rigid transform that maps
the tape start pose onto the first ICP pose (the true start, the robot was placed by eye). The particle filter
localises in the registered map and is compared as it is.
"""
from dataclasses import dataclass, field

import numpy as np

from .dead_reckoning import wrap_angle


def se2(p):
    c, s = np.cos(p[2]), np.sin(p[2])
    return np.array([[c, -s, p[0]], [s, c, p[1]], [0.0, 0.0, 1.0]])


def transform(A, poses):
    out = np.array(poses, dtype=float, copy=True)
    out[:, :2] = poses[:, :2] @ A[:2, :2].T + A[:2, 2]
    out[:, 2] = wrap_angle(poses[:, 2] + np.arctan2(A[1, 0], A[0, 0]))
    return out


def interp_poses(t_new, t, poses):
    th = np.unwrap(poses[:, 2])
    return np.column_stack([np.interp(t_new, t, poses[:, 0]), np.interp(t_new, t, poses[:, 1]),
                            wrap_angle(np.interp(t_new, t, th))])


def start_alignment(ref_pose0, start_pose):
    return se2(ref_pose0) @ np.linalg.inv(se2(start_pose))


def path_length(xy):
    """Cumulative distance travelled along a sequence of positions."""
    return np.r_[0.0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]


@dataclass
class MethodResult:
    name: str
    t: np.ndarray            # ICP times
    err: np.ndarray          # (N, 3) error vs ICP [m, m, rad]
    end_tape: float          # LiDAR end point vs tape measure [m] (as run, from the tape start)
    extra: dict = field(default_factory=dict)

    @property
    def pos_err(self):
        return np.hypot(self.err[:, 0], self.err[:, 1])

    @property
    def rmse(self):
        return float(np.sqrt(np.mean(self.pos_err ** 2)))

    @property
    def max(self):
        return float(self.pos_err.max())

    @property
    def heading_rmse(self):
        return float(np.sqrt(np.mean(self.err[:, 2] ** 2)))


def errors_vs_reference(t_est, poses, t_ref, ref):
    """Error at the reference times; the estimate is interpolated (it is dense: >= 8 Hz)."""
    est = interp_poses(t_ref, t_est, poses)
    e = est - ref
    e[:, 2] = wrap_angle(e[:, 2])
    return e


def binned(x, y, edges):
    """Median and 90th percentile of y in bins of x (NaN where a bin has fewer than 10 samples)."""
    med, p90, mid = [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (x >= a) & (x < b)
        mid.append(0.5 * (a + b))
        med.append(np.median(y[m]) if m.sum() >= 10 else np.nan)
        p90.append(np.percentile(y[m], 90) if m.sum() >= 10 else np.nan)
    return np.array(mid), np.array(med), np.array(p90)
