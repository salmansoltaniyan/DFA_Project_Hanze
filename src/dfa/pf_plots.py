"""Figures for the particle filter (step 26)."""
import matplotlib.pyplot as plt
import numpy as np

from .plotting import COLORS


def plot_map_registration(occ_arena, scan_arena, start_xy, path, title):
    fig, ax = plt.subplots(figsize=(5.5, 7.5))
    ax.plot(occ_arena[:, 0], occ_arena[:, 1], 's', ms=2, color='k', label='slam_toolbox map (occupied cells)')
    ax.plot(scan_arena[:, 0], scan_arena[:, 1], '.', ms=2, color=COLORS['A'], label='start scan (arena frame)')
    ax.plot(*start_xy, '*', ms=12, color=COLORS['B'], label='start (tape)')
    ax.set_aspect('equal')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc='lower center')
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_global_localisation(occ_arena, snapshots, truth, path):
    """snapshots: list of (label, particles (N,3), estimate (3,)); truth: list of (3,) per snapshot."""
    fig, axes = plt.subplots(1, len(snapshots), figsize=(3.6 * len(snapshots), 5.2))
    for ax, (label, p, est), tr in zip(axes, snapshots, truth):
        ax.plot(occ_arena[:, 0], occ_arena[:, 1], 's', ms=1, color='0.4')
        ax.plot(p[:, 0], p[:, 1], '.', ms=1, color=COLORS['A'], alpha=0.4)
        ax.plot(*tr[:2], 'o', mfc='none', mec=COLORS['truth'], ms=12, mew=2)
        ax.plot(*est[:2], 'x', color=COLORS['B'], ms=10, mew=2)
        ax.set_aspect('equal')
        ax.set_xlim(-0.3, 3.4)
        ax.set_ylim(-0.4, 5.0)
        ax.set_title(label, fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle('global localisation: particles (red), estimate (blue x), ICP reference (green o)')
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_pf_vs_ekf(t, err_pf, sd_pf, t_ekf, err_ekf, t_dr, err_dr, path, title):
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.plot(t_dr, 100 * err_dr, color=COLORS['A'], lw=1, label='dead reckoning')
    ax.plot(t_ekf, 100 * err_ekf, '.', ms=2, color=COLORS['B'], label='EKF-SLAM')
    ax.plot(t, 100 * err_pf, '.', ms=2, color='k', label='particle filter')
    ax.plot(t, 200 * sd_pf, '--', color='k', lw=0.8, label='PF 2-sigma (particle cloud)')
    ax.set_xlabel('time [s]')
    ax.set_ylabel('position error vs ICP [cm]')
    ax.set_ylim(0, 8)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, ncol=4)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
