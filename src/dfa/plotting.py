"""Figures for inspecting raw signals and comparing trajectories."""
import matplotlib.pyplot as plt
import numpy as np

COLORS = {'A': '#d62728', 'B': '#1f77b4', 'odom': '#7f7f7f', 'truth': '#2ca02c'}


def plot_raw_signals(log, inputs, path):
    fig, ax = plt.subplots(4, 1, figsize=(11, 11), sharex=True)
    ax[0].plot(log.wheel_vels[:, 0], log.wheel_vels[:, 1], lw=0.8, label='left')
    ax[0].plot(log.wheel_vels[:, 0], log.wheel_vels[:, 2], lw=0.8, label='right')
    ax[0].set_ylabel('wheel speed\n[rad/s] (raw)')
    ax[0].set_title('/robot_9/wheel_vels  (raw, as stored in the bag)')

    ax[1].plot(inputs.t, inputs.v, lw=0.8, color='k')
    ax[1].set_ylabel('v [m/s]')
    ax[1].set_title('forward speed  v = r (wL + wR) / 2')

    ax[2].plot(inputs.t, inputs.omega_enc, lw=0.8, color=COLORS['A'], label='omega_enc (wheels)')
    ax[2].plot(log.imu[:, 0], log.imu[:, 1], lw=0.8, color=COLORS['B'], label='omega_gyro (/robot_9/imu  angular_velocity.z)')
    ax[2].set_ylabel('omega [rad/s]')
    ax[2].set_title('turn rate: wheels vs gyro')

    ax[3].plot(log.odom[:, 0], log.odom[:, 1], label='x')
    ax[3].plot(log.odom[:, 0], log.odom[:, 2], label='y')
    ax[3].plot(log.odom[:, 0], log.odom[:, 3], label='yaw [rad]')
    ax[3].set_ylabel('odom (raw)')
    ax[3].set_title('/robot_9/odom  (robot\'s own frame, raw)')
    ax[3].set_xlabel('time since bag start [s]')
    for a in ax:
        a.grid(alpha=0.3)
        a.legend(loc='upper right', fontsize=8) if a.get_legend_handles_labels()[0] else None
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_trajectories(trajs, start_xy, truth_end_xy, arena_wh, path, title):
    """trajs: dict label -> (N, 2) LiDAR positions."""
    fig, ax = plt.subplots(figsize=(7, 9))
    w, h = arena_wh
    ax.plot([0, w, w, 0, 0], [0, 0, h, h, 0], color='k', lw=1.5, label='arena (approx.)')
    for label, (xy, color) in trajs.items():
        ax.plot(xy[:, 0], xy[:, 1], color=color, lw=1.4, label=label)
        ax.plot(*xy[-1], 'o', color=color, ms=6)
    ax.plot(*start_xy, 'k*', ms=14, label='start (tape)')
    ax.plot(*truth_end_xy, 'X', color=COLORS['truth'], ms=12, label='end (tape measure)')
    ax.set_aspect('equal')
    ax.set_xlabel('x [m]')
    ax.set_ylabel('y [m]')
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc='lower right')
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_headings(t_list, theta_list, labels, colors, path):
    fig, ax = plt.subplots(figsize=(11, 4))
    for t, th, lab, c in zip(t_list, theta_list, labels, colors):
        ax.plot(t, np.degrees(np.unwrap(th)), color=c, lw=1.2, label=lab)
    ax.set_xlabel('time [s]')
    ax.set_ylabel('heading theta [deg] (unwrapped)')
    ax.set_title('Heading over time')
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
