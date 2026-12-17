"""Figures for EKF-SLAM (step 25)."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse
from scipy.stats import chi2

from .plotting import COLORS


def _ellipse(ax, xy, P, n_sigma, **kw):
    w, V = np.linalg.eigh(P)
    w = np.clip(w, 0, None)
    ang = np.degrees(np.arctan2(V[1, 1], V[0, 1]))
    ax.add_patch(Ellipse(xy, 2 * n_sigma * np.sqrt(w[1]), 2 * n_sigma * np.sqrt(w[0]), angle=ang, fill=False, **kw))


def plot_slam_runs(runs, ref_xy, walls, path):
    """runs: list of dicts with name, icp (N,3), ekf (N,3), dr (N,3), odom (N,3), lm (K,2), P_lm (K,2,2)."""
    n = len(runs)
    cols = 3
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 6.2 * rows))
    for ax, r in zip(np.ravel(axes), runs):
        ax.plot(walls[:, 0], walls[:, 1], '.', ms=1, color='0.75')
        ax.plot(r['odom'][:, 0], r['odom'][:, 1], color=COLORS['odom'], lw=1, label='/odom (baseline)')
        ax.plot(r['dr'][:, 0], r['dr'][:, 1], color=COLORS['A'], lw=1, label='dead reckoning (wheels + gyro)')
        ax.plot(r['icp'][:, 0], r['icp'][:, 1], '.', ms=2, color=COLORS['truth'], label='ICP reference')
        ax.plot(r['ekf'][:, 0], r['ekf'][:, 1], color=COLORS['B'], lw=1.3, label='EKF-SLAM')
        ax.plot(ref_xy[:, 0], ref_xy[:, 1], 'kx', ms=9, mew=2, label='reference corners (evaluation)')
        ax.plot(r['lm'][:, 0], r['lm'][:, 1], 'o', mfc='none', mec=COLORS['B'], ms=8, mew=1.5,
                label='EKF-SLAM landmarks')
        for L, P in zip(r['lm'], r['P_lm']):
            _ellipse(ax, L, P, 3 * 10, color=COLORS['B'], lw=0.8)
        ax.set_aspect('equal')
        ax.set_xlim(-0.3, 3.4)
        ax.set_ylim(-0.4, 5.0)
        ax.set_title(r['name'])
        ax.grid(alpha=0.3)
    for ax in np.ravel(axes)[n:]:
        ax.axis('off')
    np.ravel(axes)[0].legend(fontsize=7, loc='lower right')
    fig.suptitle('EKF-SLAM vs dead reckoning and /odom (landmark ellipses: 3 sigma, drawn 10x larger)')
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_error_time(t, err, sd, t_dr, err_dr, t_odom, err_odom, path, title):
    """err, sd: (N, 3) EKF error vs ICP and EKF 1-sigma; err_dr/err_odom: (M, 3) baselines."""
    fig, ax = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    names = ('x error [cm]', 'y error [cm]', 'heading error [deg]')
    scale = (100, 100, np.degrees(1))
    for i in range(3):
        s = scale[i]
        ax[i].plot(t_odom, s * err_odom[:, i], color=COLORS['odom'], lw=1, label='/odom')
        ax[i].plot(t_dr, s * err_dr[:, i], color=COLORS['A'], lw=1, label='dead reckoning')
        ax[i].plot(t, s * err[:, i], '.', ms=2.5, color=COLORS['B'], label='EKF-SLAM')
        ax[i].fill_between(t, -2 * s * sd[:, i], 2 * s * sd[:, i], color=COLORS['B'], alpha=0.25,
                           label='EKF $\\pm2\\sigma$')
        ax[i].set_ylabel(names[i])
        ax[i].grid(alpha=0.3)
        lim = max(4 * s * np.percentile(np.abs(err[:, i]), 99), 1e-6)
        ax[i].set_ylim(-lim, lim)
    ax[0].legend(fontsize=8, ncol=4, loc='upper left')
    ax[2].set_xlabel('time [s]')
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_convergence(t, sd_pose, lm_sd, path, title):
    """sd_pose: (N,) robot position sd; lm_sd: list of (times, sd) per landmark."""
    fig, ax = plt.subplots(figsize=(11, 4.2))
    for k, (tt, s) in enumerate(lm_sd):
        ax.plot(tt, 100 * s, lw=1, label='landmarks' if k == 0 else None, color='0.4')
    ax.plot(t, 100 * sd_pose, color=COLORS['B'], lw=1.5, label='robot position')
    ax.set_yscale('log')
    ax.set_xlabel('time [s]')
    ax.set_ylabel('1-sigma position uncertainty [cm]')
    ax.set_title(title)
    ax.grid(alpha=0.3, which='both')
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_nis(nis, path):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(nis, bins=np.linspace(0, 15, 61), density=True, color=COLORS['B'], alpha=0.6, label='NIS of all updates')
    x = np.linspace(0.01, 15, 300)
    ax.plot(x, chi2.pdf(x, 2), 'k', lw=1.5, label='$\\chi^2$, 2 dof (expected)')
    ax.axvline(5.99, color='k', ls='--', lw=1, label='95 % gate 5.99')
    ax.set_xlabel('NIS = $y^T S^{-1} y$')
    ax.set_ylabel('density')
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_correlation(P, path, title):
    sd = np.sqrt(np.diag(P))
    C = P / np.outer(sd, sd)
    fig, ax = plt.subplots(figsize=(6, 5.2))
    im = ax.imshow(C, cmap='RdBu_r', vmin=-1, vmax=1)
    n = (len(P) - 3) // 2
    labels = ['x', 'y', 'th'] + [f'L{j + 1}{c}' for j in range(n) for c in 'xy']
    ax.set_xticks(range(len(P)), labels, rotation=90, fontsize=7)
    ax.set_yticks(range(len(P)), labels, fontsize=7)
    fig.colorbar(im, ax=ax, label='correlation coefficient')
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
