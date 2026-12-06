"""Linear Kalman filter for the robot heading. ROS-agnostic.

State      x = [theta, omega]^T          (heading [rad], turn rate [rad/s])
Motion     theta_k = theta_{k-1} + omega_{k-1} dt      (pure physics, no sensor)
           omega_k = omega_{k-1} + w,  w ~ angular acceleration noise
           -> F = [[1, dt], [0, 1]],  Q = sigma_alpha^2 * G G^T,  G = [dt^2/2, dt]^T
Measurement z = omega_gyro  (optionally also omega_enc from the wheels)
           -> H = [[0, 1]]   (or [[0, 1], [0, 1]] with two sensors),  R = diag(sigma^2)
Notation follows the course (Labbe): x, P, F, Q, H, R, K, y (innovation), S.
"""
import numpy as np


def wrap_angle(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class HeadingKalmanFilter:

    def __init__(self, sigma_alpha, sigma_gyro, sigma_enc=None, theta0=0.0, omega0=0.0,
                 var_theta0=1e-6, var_omega0=1e-4):
        self.sigma_alpha = sigma_alpha
        self.x = np.array([theta0, omega0], dtype=float)
        self.P = np.diag([var_theta0, var_omega0])
        self.use_enc = sigma_enc is not None
        if self.use_enc:
            self.H = np.array([[0.0, 1.0], [0.0, 1.0]])
            self.R = np.diag([sigma_gyro ** 2, sigma_enc ** 2])
        else:
            self.H = np.array([[0.0, 1.0]])
            self.R = np.array([[sigma_gyro ** 2]])

    def Q(self, dt):
        G = np.array([[0.5 * dt ** 2], [dt]])
        return self.sigma_alpha ** 2 * (G @ G.T)

    def predict(self, dt):
        F = np.array([[1.0, dt], [0.0, 1.0]])
        self.x = F @ self.x
        self.x[0] = wrap_angle(self.x[0])
        self.P = F @ self.P @ F.T + self.Q(dt)

    def update(self, z):
        z = np.atleast_1d(z).astype(float)
        y = z - self.H @ self.x                       # innovation
        S = self.H @ self.P @ self.H.T + self.R       # innovation covariance
        K = self.P @ self.H.T @ np.linalg.inv(S)      # Kalman gain
        self.x = self.x + K @ y
        self.x[0] = wrap_angle(self.x[0])
        I_KH = np.eye(2) - K @ self.H
        self.P = I_KH @ self.P @ I_KH.T + K @ self.R @ K.T   # Joseph form (numerically safe)
        return y, S, K

    def run(self, t, z):
        """Filter a whole recording. t: (N,), z: (N,) or (N, m). Returns a dict of arrays."""
        z = np.asarray(z, dtype=float).reshape(len(t), -1)
        n, m = len(t), z.shape[1]
        out = {'t': np.asarray(t), 'x': np.empty((n, 2)), 'P': np.empty((n, 2, 2)),
               'y': np.empty((n, m)), 'S': np.empty((n, m, m)), 'K': np.empty((n, 2, m))}
        for k in range(n):
            if k > 0:
                self.predict(t[k] - t[k - 1])
            y, S, K = self.update(z[k])
            out['x'][k], out['P'][k], out['y'][k], out['S'][k], out['K'][k] = self.x, self.P, y, S, K
        return out


def nis_inside_fraction(y, S, n_sigma=2.0):
    """Fraction of (scalar) innovations inside +-n_sigma*sqrt(S): ~95 % for n_sigma=2 if Q and R are right."""
    y0, s0 = y[:, 0], np.sqrt(S[:, 0, 0])
    return float(np.mean(np.abs(y0) <= n_sigma * s0))
