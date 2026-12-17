"""EKF-SLAM with corner landmarks and an unknown map (step 25). ROS-agnostic, numpy only.

State    x = [x, y, theta, L1x, L1y, ..., LNx, LNy]^T      (robot pose + every landmark found so far)
Input    u = [v, omega]  (wheels, gyro), noise M = diag(sigma_v^2, sigma_omega^2)
Motion   x_k = x + v dt cos(theta),  y_k = y + v dt sin(theta),  theta_k = theta + omega dt,  L_k = L
         -> F = df/dx (identity for the landmarks), V = df/du, Q = V M V^T  (course notation, Labbe ch. 11)
Measure  z = [r, phi] of one corner = h(pose, L_j) + noise, R(r) = diag(sigma_c^2, (sigma_c / r)^2)
         h, its Jacobians and the inverse model g (new landmark) are in lidar_model.py (step 23).

Data association (nearest neighbour with a Mahalanobis gate, one detection per landmark per scan):
  d^2 = y^T S^-1 y  for every landmark of the same corner type (room corner / box corner)
  d^2 < gate_assoc        -> update with that landmark
  d^2 > gate_new for all  -> new landmark (state grows by 2), unless an existing landmark of the same type is
                             closer than min_separation (then ambiguous: it is most likely that landmark, badly seen)
  otherwise               -> ambiguous, the detection is not used
A new landmark is tentative: if it is not used in at least min_seen updates within confirm_scans scans it is
removed from the state (deleting its rows and columns = marginalising it out of the Gaussian).
The filter never sees a map: it gets only the detections z of each scan.
"""
import numpy as np

from .dead_reckoning import wrap_angle
from .landmarks import corner_covariance
from .lidar_model import inverse_range_bearing, inverse_range_bearing_jacobians, range_bearing, range_bearing_jacobians

CHI2_2DOF_99 = 9.21      # 99 % of correct associations have d^2 below this (chi-square, 2 dof)
CHI2_2DOF_999 = 13.82    # 99.9 %


class EKFSlam:

    def __init__(self, pose0, P0, sigma_v, sigma_omega, sigma_c, gate_assoc=CHI2_2DOF_99,
                 gate_new=CHI2_2DOF_999, min_range=0.3, min_separation=0.25, min_seen=3, confirm_scans=24):
        self.x = np.asarray(pose0, dtype=float).copy()
        self.P = np.asarray(P0, dtype=float).copy()
        self.M = np.diag([sigma_v ** 2, sigma_omega ** 2])
        self.sigma_c = sigma_c
        self.gate_assoc, self.gate_new = gate_assoc, gate_new
        self.min_range = min_range
        self.min_separation = min_separation
        self.min_seen, self.confirm_scans = min_seen, confirm_scans
        self.scan_count = 0
        self.born = []             # scan number at which every landmark was added
        self.ids = []              # unique id of every landmark (indices shift when one is removed)
        self._next_id = 0
        self.n_removed = 0
        self.convex = []           # corner type of every landmark
        self.n_seen = []           # how many times every landmark was used in an update

    @property
    def n_landmarks(self):
        return (len(self.x) - 3) // 2

    def landmark(self, j):
        return self.x[3 + 2 * j: 5 + 2 * j]

    def landmarks(self):
        return self.x[3:].reshape(-1, 2)

    # ------------------------------------------------------------------ predict
    def predict(self, v, omega, dt):
        """Unicycle motion of the robot; landmarks do not move. Only the robot rows/columns of P change:
        P_rr <- F P_rr F^T + V M V^T,  P_rL <- F P_rL."""
        if dt <= 0:
            return
        th = self.x[2]
        c, s = np.cos(th), np.sin(th)
        self.x[0] += v * dt * c
        self.x[1] += v * dt * s
        self.x[2] = wrap_angle(th + omega * dt)
        F = np.array([[1.0, 0.0, -v * dt * s],
                      [0.0, 1.0, v * dt * c],
                      [0.0, 0.0, 1.0]])
        V = np.array([[dt * c, 0.0],
                      [dt * s, 0.0],
                      [0.0, dt]])
        P = self.P
        P[:3, :3] = F @ P[:3, :3] @ F.T + V @ self.M @ V.T
        P[:3, 3:] = F @ P[:3, 3:]
        P[3:, :3] = P[:3, 3:].T

    # ------------------------------------------------------------------ measurement model for landmark j
    def _innovation(self, j, z):
        """Innovation y, its covariance S, the full H (2 x n) and R for detection z vs landmark j."""
        L = self.landmark(j)
        zh = range_bearing(self.x[:3], L)
        H_x, H_l = range_bearing_jacobians(self.x[:3], L)
        H = np.zeros((2, len(self.x)))
        H[:, :3], H[:, 3 + 2 * j: 5 + 2 * j] = H_x, H_l
        R = corner_covariance(z[0], self.sigma_c)
        y = np.array([z[0] - zh[0], wrap_angle(z[1] - zh[1])])
        S = H @ self.P @ H.T + R
        return y, S, H, R

    def update(self, j, z):
        y, S, H, R = self._innovation(j, z)
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.x[2] = wrap_angle(self.x[2])
        I_KH = np.eye(len(self.x)) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T        # Joseph form
        self.P = 0.5 * (self.P + self.P.T)
        self.n_seen[j] += 1
        return y, S

    # ------------------------------------------------------------------ new landmark
    def add_landmark(self, z, convex):
        """State augmentation: L = g(pose, z) (inverse model), with
        P_LL = G_x P_rr G_x^T + G_z R G_z^T,  P_Lx = G_x P_r,:   (G = Jacobians of g)."""
        pose = self.x[:3]
        L = inverse_range_bearing(pose, z)
        G_x, G_z = inverse_range_bearing_jacobians(pose, z)
        R = corner_covariance(z[0], self.sigma_c)
        n = len(self.x)
        P = np.zeros((n + 2, n + 2))
        P[:n, :n] = self.P
        P[n:, :n] = G_x @ self.P[:3, :]
        P[:n, n:] = P[n:, :n].T
        P[n:, n:] = G_x @ self.P[:3, :3] @ G_x.T + G_z @ R @ G_z.T
        self.x, self.P = np.concatenate([self.x, L]), P
        self.convex.append(bool(convex))
        self.n_seen.append(0)
        self.born.append(self.scan_count)
        self.ids.append(self._next_id)
        self._next_id += 1
        return self.n_landmarks - 1

    def remove_landmark(self, j):
        keep = np.r_[0:3 + 2 * j, 5 + 2 * j:len(self.x)]
        self.x, self.P = self.x[keep], self.P[np.ix_(keep, keep)]
        for lst in (self.convex, self.n_seen, self.born, self.ids):
            del lst[j]
        self.n_removed += 1

    def prune(self):
        """Remove tentative landmarks that were not confirmed in time."""
        for j in reversed(range(self.n_landmarks)):
            if self.n_seen[j] < self.min_seen and self.scan_count - self.born[j] > self.confirm_scans:
                self.remove_landmark(j)

    def _too_near_existing(self, z, convex):
        if self.n_landmarks == 0:
            return False
        L = inverse_range_bearing(self.x[:3], z)
        same = np.array(self.convex) == convex
        d = np.hypot(*(self.landmarks()[same] - L).T)
        return bool(len(d)) and d.min() < self.min_separation

    # ------------------------------------------------------------------ one scan
    def process_scan(self, corners):
        """Associate the corners of one scan and update. Returns a list of (kind, j, y, S, d2) per corner,
        kind in {'update', 'new', 'ambiguous', 'too close'}. Landmark indices j are valid at that moment
        (a later prune can shift them)."""
        self.scan_count += 1
        events = []
        cands = []
        for i, c in enumerate(corners):
            if c.z[0] < self.min_range:
                events.append(('too close', -1, None, None, np.nan))
                continue
            for j in range(self.n_landmarks):
                if self.convex[j] != c.convex:
                    continue
                y, S, _, _ = self._innovation(j, c.z)
                cands.append((float(y @ np.linalg.solve(S, y)), i, j))
        best = {}
        for i in range(len(corners)):
            d = [k[0] for k in cands if k[1] == i]
            best[i] = min(d) if d else np.inf
        # greedy: smallest d^2 first, every landmark and every detection used at most once per scan
        used_i, used_j = set(), set()
        for d2, i, j in sorted(cands):
            if d2 >= self.gate_assoc or i in used_i or j in used_j:
                continue
            used_i.add(i), used_j.add(j)
            y, S = self.update(j, corners[i].z)
            events.append(('update', j, y, S, d2))
        for i, c in enumerate(corners):
            if i in used_i or c.z[0] < self.min_range:
                continue
            if best[i] > self.gate_new and not self._too_near_existing(c.z, c.convex):
                events.append(('new', self.add_landmark(c.z, c.convex), None, None, best[i]))
            else:
                events.append(('ambiguous', -1, None, None, best[i]))
        self.prune()
        return events


def run_ekf_slam(slam, t_in, v, omega, scan_t, corners_per_scan, on_scan=None):
    """Run one recording. Inputs (t_in, v, omega) at ~31 Hz are held constant until the next sample
    (zero-order hold); at every scan time the filter is predicted to that time and then updated.
    Returns a dict: pose (n_scans, 3), P_pose (n_scans, 3, 3), events per scan, and the pose at every input time."""
    n = len(scan_t)
    out = {'t': np.asarray(scan_t), 'pose': np.empty((n, 3)), 'P_pose': np.empty((n, 3, 3)), 'events': []}
    traj = np.empty((len(t_in), 3))
    tc, i = t_in[0], 0
    traj[0] = slam.x[:3]
    for k, ts in enumerate(scan_t):
        while i + 1 < len(t_in) and t_in[i + 1] <= ts:
            slam.predict(v[i], omega[i], t_in[i + 1] - tc)
            tc, i = t_in[i + 1], i + 1
            traj[i] = slam.x[:3]
        slam.predict(v[i], omega[i], ts - tc)
        tc = ts
        ev = slam.process_scan(corners_per_scan[k])
        out['pose'][k], out['P_pose'][k] = slam.x[:3], slam.P[:3, :3]
        out['events'].append(ev)
        if on_scan is not None:
            on_scan(k, slam)
    while i + 1 < len(t_in):
        slam.predict(v[i], omega[i], t_in[i + 1] - tc)
        tc, i = t_in[i + 1], i + 1
        traj[i] = slam.x[:3]
    out['traj'] = traj
    return out
