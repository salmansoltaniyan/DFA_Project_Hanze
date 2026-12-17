"""Report figures (step 27): compact, one colour per method everywhere."""
import matplotlib.pyplot as plt
import numpy as np

METHOD_STYLE = {
    'DR wheels only': dict(color='#ff7f0e', lw=1.0, ls='--'),
    'DR wheels + gyro': dict(color='#d62728', lw=1.0),
    '/odom': dict(color='#7f7f7f', lw=1.0),
    'EKF-SLAM': dict(color='#1f77b4', lw=1.3),
    'PF': dict(color='#000000', lw=1.0),
}
plt.rcParams.update({'font.size': 8, 'axes.titlesize': 8, 'legend.fontsize': 6.5})


def plot_trajectories(panels, walls, ref_corners, path):
    """panels: list of (title, icp_xy, {method: xy}, ekf_landmarks)."""
    fig, axes = plt.subplots(1, len(panels), figsize=(7.0, 4.6))
    for ax, (title, icp, tr, lm) in zip(np.atleast_1d(axes), panels):
        ax.plot(walls[:, 0], walls[:, 1], '.', ms=0.8, color='0.75')
        for name, xy in tr.items():
            ax.plot(xy[:, 0], xy[:, 1], label=name, **METHOD_STYLE[name])
        ax.plot(icp[:, 0], icp[:, 1], '.', ms=1.5, color='#2ca02c', label='ICP reference')
        ax.plot(ref_corners[:, 0], ref_corners[:, 1], 'kx', ms=6, mew=1.5, label='reference corners')
        ax.plot(lm[:, 0], lm[:, 1], 'o', mfc='none', mec='#1f77b4', ms=7, mew=1.2, label='EKF-SLAM landmarks')
        ax.set_aspect('equal')
        ax.set_xlim(-0.25, 3.35)
        ax.set_ylim(-0.3, 4.9)
        ax.set_title(title)
        ax.set_xlabel('x [m]')
        ax.grid(alpha=0.3)
    np.atleast_1d(axes)[0].set_ylabel('y [m]')
    # one legend for both panels, below them, so it covers no data
    handles, labels = np.atleast_1d(axes)[-1].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=4, frameon=False, markerscale=1.5)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_error_vs_distance(curves, path):
    """curves: {method: (dist_mid, median, p90)} pooled over all recordings."""
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    for name, (x, med, p90) in curves.items():
        st = METHOD_STYLE[name]
        ax.plot(x, 100 * med, label=name, **st)
        ax.fill_between(x, 100 * med, 100 * p90, color=st['color'], alpha=0.12, lw=0)
    ax.set_xlabel('distance travelled [m]')
    ax.set_ylabel('position error vs ICP [cm]')
    ax.set_yscale('log')
    ax.set_ylim(0.3, 100)
    ax.grid(alpha=0.3, which='both')
    ax.legend(ncol=2, loc='upper left')
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_error_time(t, errs, band, path, title):
    """errs: {method: (t, pos_err)}; band: (t, 2-sigma) of EKF-SLAM."""
    fig, ax = plt.subplots(figsize=(7.0, 2.6))
    for name, (tt, e) in errs.items():
        st = dict(METHOD_STYLE[name])
        if name in ('EKF-SLAM', 'PF'):
            ax.plot(tt, 100 * e, '.', ms=1.8, color=st['color'], label=name)
        else:
            ax.plot(tt, 100 * e, label=name, **st)
    ax.fill_between(band[0], 0.01, 100 * band[1], color='#1f77b4', alpha=0.15, lw=0, label='EKF-SLAM $2\\sigma$')
    ax.set_xlabel('time [s]')
    ax.set_ylabel('position error [cm]')
    # log scale: wheel-only DR reaches ~80 cm while the filters stay at ~1 cm; all curves must stay visible
    peak = max(np.nanmax(100 * e) for _, e in errs.values())
    ax.set_yscale('log')
    ax.set_ylim(0.1, 10 ** np.ceil(np.log10(peak)))
    ax.grid(alpha=0.3, which='both')
    # legend above the axes (no title there: the report caption names the run)
    ax.legend(ncol=6, loc='lower center', bbox_to_anchor=(0.5, 1.0), frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
