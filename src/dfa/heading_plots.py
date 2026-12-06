"""Figures for the heading Kalman filter (step 22)."""
import matplotlib.pyplot as plt
import numpy as np

from .plotting import COLORS


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_omega_zoom(t, gyro, enc, kf_gyro, kf_both, t0, t1, path):
    m = (t >= t0) & (t <= t1)
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(t[m], enc[m], color=COLORS['A'], lw=0.8, alpha=0.6, label='omega_enc (wheels, raw)')
    ax.plot(t[m], gyro[m], '.', color=COLORS['B'], ms=3, label='omega_gyro (raw measurement z)')
    ax.plot(t[m], kf_gyro[m], 'k', lw=1.8, label='KF estimate (gyro only)')
    ax.plot(t[m], kf_both[m], color='#ff7f0e', lw=1.4, ls='--', label='KF estimate (gyro + wheels)')
    ax.set_xlabel('time [s]')
    ax.set_ylabel('omega [rad/s]')
    ax.set_title('Turn rate: raw sensors vs Kalman estimate (start of a 90 deg turn)')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    _save(fig, path)


def plot_theta_uncertainty(t, theta, var_theta, path, title):
    sd = np.degrees(np.sqrt(var_theta))
    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    th = np.degrees(np.unwrap(theta))
    ax[0].plot(t, th, 'k', lw=1.2, label='theta (KF)')
    ax[0].fill_between(t, th - 2 * sd, th + 2 * sd, color=COLORS['B'], alpha=0.3, label='+- 2 sigma')
    ax[0].set_xlabel('time [s]')
    ax[0].set_ylabel('theta [deg]')
    ax[0].set_title(title)
    ax[0].legend(fontsize=8)
    ax[1].plot(t, sd, color=COLORS['B'])
    ax[1].set_xlabel('time [s]')
    ax[1].set_ylabel('sigma_theta [deg]')
    ax[1].set_title('heading uncertainty sqrt(P[0,0]) grows: nothing measures theta directly')
    for a in ax:
        a.grid(alpha=0.3)
    _save(fig, path)


def plot_innovation(t, y, S, path, title):
    s2 = 2 * np.sqrt(S)
    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.plot(t, y, color=COLORS['B'], lw=0.7, label='innovation y = z - H x')
    ax.plot(t, s2, 'k--', lw=1, label='+- 2 sqrt(S)')
    ax.plot(t, -s2, 'k--', lw=1)
    inside = np.mean(np.abs(y) <= s2)
    ax.set_title(f'{title}: {100 * inside:.1f} % inside +-2 sqrt(S)  (ideal ~95 %)')
    ax.set_xlabel('time [s]')
    ax.set_ylabel('rad/s')
    ax.legend(fontsize=8, loc='upper right')
    ax.grid(alpha=0.3)
    _save(fig, path)
