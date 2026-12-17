"""Particle filter (Monte Carlo localisation) on a known occupancy map (step 26). ROS-agnostic, numpy only.

Every particle i is a pose hypothesis x_i = [x, y, theta] with a weight w_i (course notation, Labbe ch. 12).
Predict  : the same unicycle model as dead reckoning / EKF-SLAM, with input noise SAMPLED per particle:
           v_i = v + n_v,  omega_i = omega + n_omega,  n ~ N(0, sigma^2)
Update   : likelihood field. Every used LiDAR end point p_k (LiDAR frame) is placed on the map with the particle's
           pose; d_k = distance to the nearest wall in the map.
           p(z | x_i) = prod_k [ z_hit * N(d_k; 0, sigma_hit^2) + z_rand / range_max ]       (Thrun ch. 6.4)
           Beams are not independent (neighbours see the same wall), so only every beam_step-th beam is used and
           the log-likelihood is divided by `temper` (>= 1) to keep the weights from collapsing onto one particle.
Resample : systematic resampling when N_eff = 1 / sum(w^2) < resample_frac * N. After resampling, many particles
           are copies of each other; a small random jitter ('roughening', Gordon 1993) keeps the cloud diverse.
Estimate : weighted mean of x, y and the circular mean of theta; weighted covariance.
"""
import numpy as np

from . import robot_params as rp
from .dead_reckoning import wrap_angle


def systematic_resample(weights, rng):
    """N positions 1/N apart with one random offset (Lecture 6); returns the indices of the chosen particles."""
    n = len(weights)
    positions = (rng.random() + np.arange(n)) / n
    cs = np.cumsum(weights)
    cs[-1] = 1.0
    return np.searchsorted(cs, positions)


class ParticleFilter:

    def __init__(self, occ_map, n_particles=500, sigma_v=0.0064, sigma_omega=0.010, sigma_hit=0.05, z_hit=0.9,
                 z_rand=0.1, range_max=12.0, beam_step=8, temper=1.0, resample_frac=0.5, roughen=(0.0, 0.0),
                 lidar_offset=rp.LIDAR_OFFSET_X, seed=0):
        self.map = occ_map
        self.n = n_particles
        self.sigma_v, self.sigma_omega = sigma_v, sigma_omega
        self.sigma_hit, self.z_hit, self.z_rand, self.range_max = sigma_hit, z_hit, z_rand, range_max
        self.beam_step, self.temper, self.resample_frac = beam_step, temper, resample_frac
        self.roughen = roughen                # (position sd [m], heading sd [rad]) added after resampling
        self.d = lidar_offset
        self.rng = np.random.default_rng(seed)
        self.particles = np.zeros((n_particles, 3))
        self.weights = np.full(n_particles, 1.0 / n_particles)
        self.n_resample = 0

    # ------------------------------------------------------------------ initialisation
    def init_gaussian(self, mean, std):
        self.particles = np.asarray(mean) + self.rng.standard_normal((self.n, 3)) * np.asarray(std)
        self.particles[:, 2] = wrap_angle(self.particles[:, 2])
        self.weights[:] = 1.0 / self.n

    def init_uniform(self):
        """Global localisation: positions uniformly over the free cells of the map, any heading."""
        free = self.map.free_points('arena')
        pick = free[self.rng.integers(0, len(free), self.n)]
        jitter = (self.rng.random((self.n, 2)) - 0.5) * self.map.res
        self.particles = np.column_stack([pick + jitter, self.rng.uniform(-np.pi, np.pi, self.n)])
        self.weights[:] = 1.0 / self.n

    # ------------------------------------------------------------------ predict
    def predict(self, v, omega, dt):
        if dt <= 0:
            return
        n = self.n
        v_i = v + self.sigma_v * self.rng.standard_normal(n)
        w_i = omega + self.sigma_omega * self.rng.standard_normal(n)
        th = self.particles[:, 2]
        self.particles[:, 0] += v_i * dt * np.cos(th)
        self.particles[:, 1] += v_i * dt * np.sin(th)
        self.particles[:, 2] = wrap_angle(th + w_i * dt)

    # ------------------------------------------------------------------ update
    def log_likelihood(self, points):
        """log p(z | x_i) for every particle. points: (K, 2) LiDAR end points in the LiDAR frame."""
        p = points[::self.beam_step]
        x, y, th = self.particles.T
        c, s = np.cos(th), np.sin(th)
        sx, sy = x + self.d * c, y + self.d * s                           # LiDAR position of every particle
        wx = sx[:, None] + c[:, None] * p[None, :, 0] - s[:, None] * p[None, :, 1]
        wy = sy[:, None] + s[:, None] * p[None, :, 0] + c[:, None] * p[None, :, 1]
        dist = self.map.distance(np.stack([wx, wy], axis=-1))             # (N, K)
        g = np.exp(-0.5 * (dist / self.sigma_hit) ** 2) / (np.sqrt(2 * np.pi) * self.sigma_hit)
        return np.sum(np.log(self.z_hit * g + self.z_rand / self.range_max), axis=1) / self.temper

    def update(self, points):
        ll = self.log_likelihood(points)
        w = self.weights * np.exp(ll - ll.max())
        self.weights = w / w.sum()
        neff = self.n_eff()
        if neff < self.resample_frac * self.n:
            idx = systematic_resample(self.weights, self.rng)
            self.particles = self.particles[idx]
            self.weights[:] = 1.0 / self.n
            self.n_resample += 1
            if self.roughen[0] > 0 or self.roughen[1] > 0:
                jit = self.rng.standard_normal((self.n, 3)) * np.r_[self.roughen[0], self.roughen[0], self.roughen[1]]
                self.particles += jit
                self.particles[:, 2] = wrap_angle(self.particles[:, 2])
        return neff

    def n_eff(self):
        return 1.0 / np.sum(self.weights ** 2)

    # ------------------------------------------------------------------ estimate
    def estimate(self):
        w = self.weights
        xy = w @ self.particles[:, :2]
        th = np.arctan2(w @ np.sin(self.particles[:, 2]), w @ np.cos(self.particles[:, 2]))
        e = self.particles - np.r_[xy, th]
        e[:, 2] = wrap_angle(e[:, 2])
        cov = (e * w[:, None]).T @ e
        return np.r_[xy, th], cov


def run_particle_filter(pf, t_in, v, omega, scan_t, scan_points, on_scan=None):
    """Same timing as EKF-SLAM: inputs held until the next sample, predict to every scan time, then update.
    scan_points: list of (K, 2) deskewed LiDAR end points per scan. Returns pose, cov and N_eff per scan."""
    n = len(scan_t)
    out = {'t': np.asarray(scan_t), 'pose': np.empty((n, 3)), 'cov': np.empty((n, 3, 3)), 'neff': np.empty(n)}
    tc, i = t_in[0], 0
    for k, ts in enumerate(scan_t):
        while i + 1 < len(t_in) and t_in[i + 1] <= ts:
            pf.predict(v[i], omega[i], t_in[i + 1] - tc)
            tc, i = t_in[i + 1], i + 1
        pf.predict(v[i], omega[i], ts - tc)
        tc = ts
        out['neff'][k] = pf.update(scan_points[k])
        out['pose'][k], out['cov'][k] = pf.estimate()
        if on_scan is not None:
            on_scan(k, pf)
    return out
