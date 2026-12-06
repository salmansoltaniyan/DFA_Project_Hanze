"""Quantify sensor noise from recorded data (ROS-agnostic, works on numpy arrays).

Idea: the noise of a signal is what is left after removing the slow, real motion.
    residual = signal - moving_average(signal)       ('high-pass' residual)
    sigma    = std(residual)
This is done only in segments where the true motion is (almost) constant:
steady straight driving and steady in-place turns.
"""
from dataclasses import dataclass

import numpy as np


def moving_average(x, n):
    """Centred moving average over n samples (same length as x)."""
    return np.convolve(x, np.ones(n) / n, mode='same')


def robust_std(x):
    """Standard deviation estimated from the median absolute deviation (insensitive to outliers)."""
    return 1.4826 * np.median(np.abs(x - np.median(x)))


@dataclass
class NoiseStat:
    name: str
    unit: str
    n: int
    mean: float
    std: float
    robust_std: float

    @classmethod
    def of(cls, name, unit, x):
        x = np.asarray(x)
        return cls(name, unit, int(x.size), float(x.mean()), float(x.std()), float(robust_std(x)))

    def row(self):
        return f'{self.name:34s} n={self.n:6d}  mean={self.mean:+.5f}  std={self.std:.5f}  robust={self.robust_std:.5f} {self.unit}'


class SensorNoiseAnalyzer:
    """Collects noise residuals over several recordings and summarises them."""

    def __init__(self, window=16, v_ref=0.15, w_ref=0.5, tol_v=0.01, tol_w=0.03):
        self.window = window            # samples (~0.5 s at 31 Hz) for the moving average
        self.v_ref, self.w_ref = v_ref, w_ref
        self.tol_v, self.tol_w = tol_v, tol_w
        self.residuals = {}             # key -> list of arrays
        self.means = {}                 # key -> list of arrays (raw values in the segment)

    # -- segment detection -------------------------------------------------
    def _shrink(self, mask):
        """Keep only samples whose whole window lies inside the segment (drop edges)."""
        n = self.window
        return mask & (np.convolve(mask, np.ones(n), 'same') >= n)

    def steady_masks(self, inputs):
        n = self.window
        v_s = moving_average(inputs.v, n)
        w_s = moving_average(inputs.omega_gyro, n)
        straight = (np.abs(v_s - self.v_ref) < self.tol_v) & (np.abs(w_s) < self.tol_w)
        turn = (np.abs(np.abs(w_s) - self.w_ref) < self.tol_w) & (np.abs(v_s) < 0.02)
        return self._shrink(straight), self._shrink(turn)

    # -- collection --------------------------------------------------------
    def _add(self, key, residual, raw):
        self.residuals.setdefault(key, []).append(residual)
        self.means.setdefault(key, []).append(raw)

    def add_motion_recording(self, inputs):
        straight, turn = self.steady_masks(inputs)
        n = self.window
        for seg, mask in (('straight', straight), ('turn', turn)):
            for sig in ('v', 'omega_enc', 'omega_gyro'):
                x = getattr(inputs, sig)
                self._add(f'{seg}/{sig}', (x - moving_average(x, n))[mask], x[mask])
        return straight, turn

    def angular_acceleration(self, inputs, smooth=8):
        """alpha = d(omega_gyro)/dt during motion (used for the process noise of the [theta, omega] filter)."""
        a = np.gradient(moving_average(inputs.omega_gyro, smooth), inputs.t)
        moving = (np.abs(inputs.v) + np.abs(inputs.omega_gyro)) > 0.02
        return a[moving]

    def stat(self, key, use='residuals'):
        src = self.residuals if use == 'residuals' else self.means
        return np.concatenate(src[key])

    # -- static sensors ----------------------------------------------------
    @staticmethod
    def static_gyro(log):
        return log.imu[:, 1]

    @staticmethod
    def lidar_static(scans):
        """Per-beam mean and std over time for a stationary robot, plus pooled residuals."""
        r = np.where(scans.valid(), scans.ranges, np.nan)
        good = np.isfinite(r).mean(axis=0) > 0.95          # beams that almost always return
        mean = np.nanmean(r, axis=0)
        std = np.nanstd(r, axis=0)
        res = (r - mean)[:, good].ravel()
        return mean, std, good, res[np.isfinite(res)]


def distance_scale(inputs, tape_forward_m):
    """Wheel-integrated distance divided by the tape-measured distance (1.0 = perfect)."""
    d = np.sum(inputs.v[:-1] * np.diff(inputs.t))
    return d, d / tape_forward_m
