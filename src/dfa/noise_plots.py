"""Figures for the sensor-noise analysis (step 21)."""
import matplotlib.pyplot as plt
import numpy as np

from .plotting import COLORS


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_static_gyro(t, gyro, path):
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8), gridspec_kw={'width_ratios': [3, 1]})
    ax[0].plot(t, gyro * 1e6, lw=0.6, color=COLORS['B'])
    ax[0].set_xlabel('time [s]')
    ax[0].set_ylabel('gyro z [micro rad/s]')
    ax[0].set_title('static_60s: gyro while the robot stands still (note the 1e-6 scale)')
    ax[1].hist(gyro * 1e6, bins=40, color=COLORS['B'], alpha=0.8)
    ax[1].set_xlabel('micro rad/s')
    for a in ax:
        a.grid(alpha=0.3)
    _save(fig, path)


def plot_residual_histograms(items, path, title):
    """items: list of (label, residual array, unit). Histogram + Gaussian with the same mean/std."""
    fig, axes = plt.subplots(1, len(items), figsize=(4.3 * len(items), 3.8))
    for ax, (label, r, unit) in zip(np.atleast_1d(axes), items):
        mu, sd = r.mean(), r.std()
        ax.hist(r, bins=60, density=True, color='#9ecae1', edgecolor='white')
        x = np.linspace(r.min(), r.max(), 300)
        ax.plot(x, np.exp(-0.5 * ((x - mu) / sd) ** 2) / (sd * np.sqrt(2 * np.pi)), 'k', lw=1.5,
                label=f'Gaussian, sigma={sd:.4f}')
        ax.set_title(label)
        ax.set_xlabel(f'residual [{unit}]')
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    fig.suptitle(title)
    _save(fig, path)


def plot_straight_zoom(inputs, mask, path, bag):
    idx = np.where(mask)[0]
    # first contiguous straight segment
    split = np.where(np.diff(idx) > 1)[0]
    seg = idx[: split[0] + 1] if len(split) else idx
    t = inputs.t[seg]
    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.plot(t, inputs.omega_enc[seg], color=COLORS['A'], lw=1, label='omega_enc (wheels)')
    ax.plot(t, inputs.omega_gyro[seg], color=COLORS['B'], lw=1.3, label='omega_gyro')
    ax.axhline(inputs.omega_gyro[seg].mean(), color=COLORS['B'], ls='--',
               label=f'gyro mean = {inputs.omega_gyro[seg].mean():+.4f} rad/s')
    ax.axhline(0, color='k', lw=0.8)
    ax.set_xlabel('time [s]')
    ax.set_ylabel('omega [rad/s]')
    ax.set_title(f'{bag}: one steady straight segment (true turn rate ~ 0)')
    ax.legend(fontsize=8, loc='upper right')
    ax.grid(alpha=0.3)
    _save(fig, path)


def plot_lidar_noise(angles, mean, std, good, residuals, path):
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
    a = np.degrees(angles)
    ax[0].plot(a[good], std[good] * 1000, '.', ms=3)
    ax[0].set_xlabel('beam angle [deg]')
    ax[0].set_ylabel('std over time [mm]')
    ax[0].set_title('per-beam range noise (robot static)')
    ax[0].set_yscale('log')
    ax[1].plot(mean[good], std[good] * 1000, '.', ms=3)
    ax[1].set_xlabel('mean range [m]')
    ax[1].set_ylabel('std [mm]')
    ax[1].set_yscale('log')
    ax[1].set_title('noise vs distance')
    r = residuals * 1000
    ax[2].hist(r, bins=np.linspace(-15, 15, 61), density=True, color='#9ecae1', edgecolor='white')
    sd = 1.4826 * np.median(np.abs(r - np.median(r)))
    x = np.linspace(-15, 15, 300)
    ax[2].plot(x, np.exp(-0.5 * (x / sd) ** 2) / (sd * np.sqrt(2 * np.pi)), 'k', label=f'Gaussian, sigma={sd:.1f} mm')
    ax[2].set_xlabel('range residual [mm]')
    ax[2].set_title(f'pooled residuals (|r|>15 mm: {100 * np.mean(np.abs(r) > 15):.1f}%)')
    ax[2].legend(fontsize=8)
    for x_ in ax:
        x_.grid(alpha=0.3)
    _save(fig, path)
