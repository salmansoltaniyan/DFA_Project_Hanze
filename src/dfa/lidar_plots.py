"""Figures for the LiDAR measurement model and scan matching (step 23)."""
import matplotlib.pyplot as plt
import numpy as np

from .plotting import COLORS


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_reference_scan(world_pts, lidar_xy, path):
    fig, ax = plt.subplots(figsize=(6.5, 8.5))
    ax.plot(world_pts[:, 0], world_pts[:, 1], '.', ms=2.5, color=COLORS['B'], label='start scan (median of 215 scans)')
    ax.plot([0, 2.865, 2.865, 0, 0], [0, 0, 4.685, 4.685, 0], 'k--', lw=0.8, label='tape-measure rectangle')
    ax.plot(*lidar_xy, 'r*', ms=12, label='LiDAR (start pose)')
    ax.set_aspect('equal')
    ax.set_xlabel('x [m]')
    ax.set_ylabel('y [m]')
    ax.set_title('Reference scan in the arena frame')
    ax.legend(fontsize=8, loc='lower center')
    ax.grid(alpha=0.3)
    _save(fig, path)


def plot_scan_maps(clouds, path, title):
    """clouds: list of (label, (N, 2) world points). One panel per cloud."""
    fig, axes = plt.subplots(1, len(clouds), figsize=(6 * len(clouds), 8))
    for ax, (label, pts) in zip(np.atleast_1d(axes), clouds):
        ax.plot(pts[:, 0], pts[:, 1], ',', color='k', alpha=0.25)
        ax.set_aspect('equal')
        ax.set_xlim(-0.3, 3.4)
        ax.set_ylim(-0.3, 4.9)
        ax.set_title(label)
        ax.grid(alpha=0.3)
    fig.suptitle(title)
    _save(fig, path)


def plot_heading_difference(series, path):
    """series: list of (label, t, dtheta_deg)."""
    fig, ax = plt.subplots(figsize=(11, 4))
    for label, t, d in series:
        ax.plot(t, d, '.', ms=2, label=label)
    ax.axhline(0, color='k', lw=0.8)
    ax.set_xlabel('time [s]')
    ax.set_ylabel('theta_ICP - theta_KF [deg]')
    ax.set_title('LiDAR heading minus gyro-KF heading: constant offset = start placed by eye, slope = gyro drift')
    ax.legend(fontsize=8, markerscale=5)
    ax.grid(alpha=0.3)
    _save(fig, path)
