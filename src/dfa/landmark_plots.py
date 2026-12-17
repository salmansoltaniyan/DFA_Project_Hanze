"""Figures for corner landmark extraction (step 24)."""
import matplotlib.pyplot as plt
import numpy as np

from .plotting import COLORS


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _draw_extraction(ax, pts, lines, corners, title):
    ax.plot(pts[:, 0], pts[:, 1], '.', ms=2, color='0.65', label='scan points')
    for k, line in enumerate(lines):
        e = np.array([line.end0, line.end1])
        ax.plot(e[:, 0], e[:, 1], '-', lw=2.2, color=COLORS['B'], label='fitted lines' if k == 0 else None)
    for kind, conv, col in (('inside corner', False, COLORS['A']), ('box corner', True, COLORS['truth'])):
        xy = np.array([c.xy for c in corners if c.convex == conv]).reshape(-1, 2)
        ax.plot(xy[:, 0], xy[:, 1], 'o', mfc='none', ms=13, mew=2.2, color=col, label=f'{kind} ({len(xy)})')
    ax.plot(0, 0, 'k*', ms=12, label='LiDAR')
    ax.annotate('', xy=(0.4, 0), xytext=(0, 0), arrowprops=dict(arrowstyle='->', lw=1.5))
    ax.set_aspect('equal')
    ax.set_xlabel('x (robot forward) [m]')
    ax.set_ylabel('y (left) [m]')
    ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc='best')


def plot_extraction_examples(examples, path):
    """examples: list of (title, pts, lines, corners), drawn in the LiDAR frame."""
    fig, axes = plt.subplots(1, len(examples), figsize=(6.5 * len(examples), 7.5))
    for ax, (title, pts, lines, corners) in zip(np.atleast_1d(axes), examples):
        _draw_extraction(ax, pts, lines, corners, title)
    _save(fig, path)


def plot_landmark_map(world, label, ref, ref_cloud, path):
    """world: (N, 2) detections, label: landmark index per detection (-1 = not associated)."""
    fig, ax = plt.subplots(figsize=(7.5, 9.5))
    ax.plot(ref_cloud[:, 0], ref_cloud[:, 1], '.', ms=1.5, color='0.75', label='start scan (walls)')
    cmap = plt.get_cmap('tab10')
    for j in range(len(ref.xy)):
        m = label == j
        ax.plot(world[m, 0], world[m, 1], '.', ms=2, alpha=0.3, color=cmap(j % 10))
    m = label < 0
    ax.plot(world[m, 0], world[m, 1], 'kx', ms=5, label=f'not associated ({m.sum()})')
    for j, (xy, n, conv) in enumerate(zip(ref.xy, ref.count, ref.convex)):
        ax.plot(*xy, 's' if conv else 'o', mfc='none', mec='k', ms=11, mew=1.5)
        ax.annotate(f'L{j + 1}\n{n}', xy, xytext=(8, 4), textcoords='offset points', fontsize=8)
    ax.plot([], [], 'ko', mfc='none', label='inside corner (mean)')
    ax.plot([], [], 'ks', mfc='none', label='box corner (mean)')
    ax.set_aspect('equal')
    ax.set_xlim(-0.35, 3.45)
    ax.set_ylim(-0.4, 5.0)
    ax.set_xlabel('x [m]')
    ax.set_ylabel('y [m]')
    ax.set_title('Corner detections of all recordings, placed with ICP poses\n(label: landmark, number of detections)')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc='lower center')
    _save(fig, path)


def plot_turn_bias(omega, err_raw, err_deskew, path):
    """Bearing error of corners vs turn rate, before and after deskewing the scan."""
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.plot(omega, np.degrees(err_raw), '.', ms=2, alpha=0.25, color=COLORS['A'])
    ax.plot(omega, np.degrees(err_deskew), '.', ms=2, alpha=0.25, color=COLORS['B'])
    ax.plot([], [], '.', ms=8, color=COLORS['A'], label='raw scan (one dot per corner)')
    ax.plot([], [], '.', ms=8, color=COLORS['B'], label='deskewed scan')
    bins = np.linspace(-0.7, 0.7, 15)
    mid = 0.5 * (bins[1:] + bins[:-1])
    for err, col, lab in ((err_raw, COLORS['A'], 'raw: bin mean'), (err_deskew, COLORS['B'], 'deskewed: bin mean')):
        mean = [np.degrees(np.mean(err[(omega >= a) & (omega < b)])) if np.sum((omega >= a) & (omega < b)) > 10
                else np.nan for a, b in zip(bins[:-1], bins[1:])]
        ax.plot(mid, mean, 'o-', color=col, lw=2, label=lab)
    ax.axhline(0, color='k', lw=0.8)
    ax.set_ylim(-6, 6)
    ax.set_xlabel('turn rate omega [rad/s]')
    ax.set_ylabel('bearing error of corner [deg]')
    ax.set_title('Motion distortion: the robot turns during the 0.123 s sweep')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    _save(fig, path)


def plot_corner_noise(err_r, err_lat, r, err_phi, sigma_c, path):
    """Range and sideways (r * bearing) errors of a corner in cm, and the bearing spread vs range
    compared with the model sigma_c / r."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    lim = 6 * sigma_c * 100
    g = np.linspace(-lim, lim, 200)
    s = sigma_c * 100
    for ax, e, title in ((axes[0], err_r, 'range error'), (axes[1], err_lat, 'sideways error = range x bearing error')):
        ax.hist(100 * e, bins=np.linspace(-lim, lim, 61), density=True, color=COLORS['B'], alpha=0.6, label='corners')
        ax.plot(g, np.exp(-0.5 * (g / s) ** 2) / (s * np.sqrt(2 * np.pi)), color=COLORS['A'], lw=2,
                label=f'Gaussian, sigma_c = {s:.2f} cm')
        ax.set_xlabel('measured - predicted [cm]')
        ax.set_title(title)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    edges = np.array([0.3, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.5])
    mid, sd = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (r >= a) & (r < b)
        if m.sum() > 20:
            mid.append(np.mean(r[m]))
            sd.append(np.degrees(np.std(err_phi[m])))
    rr = np.linspace(0.3, 4.5, 100)
    axes[2].plot(mid, sd, 'o', color=COLORS['B'], ms=8, label='measured sd per range bin')
    axes[2].plot(rr, np.degrees(sigma_c / rr), color=COLORS['A'], lw=2, label='model sigma_c / r')
    axes[2].set_xlabel('range of the corner [m]')
    axes[2].set_ylabel('bearing error sd [deg]')
    axes[2].set_title('bearing noise grows for near corners')
    axes[2].legend(fontsize=8)
    axes[2].grid(alpha=0.3)
    _save(fig, path)
