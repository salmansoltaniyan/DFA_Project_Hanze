"""2D scan matching (point-to-point ICP) against a reference point cloud. ROS-agnostic.

Used as an independent LiDAR-based pose reference for evaluation (not inside the filters).
ICP repeats: transform scan with current pose -> nearest reference point for every scan point
-> drop pairs farther than max_dist -> best rigid transform (SVD) -> update pose.
"""
import numpy as np
from scipy.spatial import cKDTree

from .dead_reckoning import wrap_angle
from .lidar_model import robot_to_world


def best_rigid_transform(A, B):
    """R, t minimising sum |R a_i + t - b_i|^2 (Kabsch / SVD), for 2D point sets A, B of shape (N, 2)."""
    ca, cb = A.mean(axis=0), B.mean(axis=0)
    H = (A - ca).T @ (B - cb)
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:          # no reflections
        Vt[1] *= -1
        R = Vt.T @ U.T
    return R, cb - R @ ca


class ScanMatcher:

    def __init__(self, reference_points, max_dist=(0.30, 0.15, 0.08, 0.05), iters_per_level=8):
        self.ref = np.asarray(reference_points)
        self.tree = cKDTree(self.ref)
        self.max_dist = max_dist
        self.iters = iters_per_level

    def match(self, robot_points, init_pose):
        """Returns (pose [x, y, theta], inlier fraction, rms residual [m])."""
        pose = np.asarray(init_pose, dtype=float).copy()
        for md in self.max_dist:
            for _ in range(self.iters):
                W = robot_to_world(robot_points, pose)
                dist, idx = self.tree.query(W)
                ok = dist < md
                if ok.sum() < 30:
                    return pose, 0.0, np.inf
                R, t = best_rigid_transform(W[ok], self.ref[idx[ok]])
                # compose: new world point = R * (old world point) + t
                pose[:2] = R @ pose[:2] + t
                pose[2] = wrap_angle(pose[2] + np.arctan2(R[1, 0], R[0, 0]))
                if np.hypot(*t) < 1e-5 and abs(np.arctan2(R[1, 0], R[0, 0])) < 1e-6:
                    break
        W = robot_to_world(robot_points, pose)
        dist, _ = self.tree.query(W)
        ok = dist < self.max_dist[-1]
        return pose, float(ok.mean()), float(np.sqrt(np.mean(dist[ok] ** 2)))
