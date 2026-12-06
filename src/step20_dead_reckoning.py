"""Step 20: dead reckoning (wheels only vs wheels + gyro) compared with /odom and the tape measure.

Run from the repo root:  python src/step20_dead_reckoning.py [bag_name]
"""
import sys
from pathlib import Path

import numpy as np

from dfa import robot_params as rp
from dfa.bag_reader import BagReader
from dfa.dead_reckoning import DeadReckoning
from dfa.frames import odom_to_arena
from dfa.odometry import OdometryInputs
from dfa.plotting import COLORS, plot_headings, plot_raw_signals, plot_trajectories

ROOT = Path(__file__).resolve().parents[1]
TAPE_END_LIDAR = {'square_1lap': (0.355, 2.26), 'square_3laps': (0.35, 2.19),
                  'straight_1': (1.49, 2.15), 'straight_2': (1.445, 2.16), 'straight_3': (1.42, 2.22),
                  'free_drive': (0.41, 2.16), 'rotate_1': (0.40, 2.19), 'rotate_2': (0.40, 2.19)}
ARENA_WH = (2.865, 4.685)   # approx. (bottom wall, left wall)


def _pick(mask, n):
    """Index of the n-th sample where mask is True (or the last such one), None if there is none."""
    idx = np.where(mask)[0]
    return idx[min(n, len(idx) - 1)] if len(idx) else None


def print_samples(log, inputs):
    np.set_printoptions(suppress=True, precision=4)
    samples = {'at rest': 0,
               'straight': _pick(np.abs(inputs.v) > 0.1, 50),
               'turning': _pick(np.abs(inputs.omega_gyro) > 0.3, 30)}
    samples = {k: i for k, i in samples.items() if i is not None}
    print('\n--- raw /robot_9/wheel_vels  [t, left rad/s, right rad/s] ---')
    for name, i in samples.items():
        print(f'{name:10s}:', log.wheel_vels[i])
    print('\n--- raw /robot_9/imu  [t, angular_velocity.z rad/s] ---')
    for name, i in samples.items():
        print(f'{name:10s}:', log.imu[min(np.searchsorted(log.imu[:, 0], inputs.t[i]), len(log.imu) - 1)])
    print("\n--- raw /robot_9/odom  [t, x, y, yaw]  (robot's own frame) ---")
    print('first     :', log.odom[0])
    print('last      :', log.odom[-1])
    print('\n--- derived inputs  [v m/s, omega_enc, omega_gyro] ---')
    for name, i in samples.items():
        print(f'{name:10s}:', np.array([inputs.v[i], inputs.omega_enc[i], inputs.omega_gyro[i]]))


def main(bag='square_1lap'):
    out = ROOT / 'results' / 'step20' / bag
    out.mkdir(parents=True, exist_ok=True)

    log = BagReader().read(ROOT / 'data_raw' / bag)
    inputs = OdometryInputs(log)
    print(f'bag {bag}: {log.wheel_vels[-1, 0]:.1f} s, wheel_vels {len(log.wheel_vels)}, imu {len(log.imu)}, odom {len(log.odom)} msgs')
    print_samples(log, inputs)

    pose_A = DeadReckoning(rp.START_POSE).run(inputs.t, inputs.v, inputs.omega_enc)    # wheels only
    pose_B = DeadReckoning(rp.START_POSE).run(inputs.t, inputs.v, inputs.omega_gyro)   # wheels + gyro
    pose_O = odom_to_arena(log.odom, rp.START_POSE)                                     # baseline

    lidar = {name: rp.lidar_position(p) for name, p in (('A', pose_A), ('B', pose_B), ('odom', pose_O))}
    truth = np.array(TAPE_END_LIDAR[bag])
    print('\n--- end point of the LiDAR [m]   (tape measure:', truth, ') ---')
    for name, label in (('A', 'A wheels only  '), ('B', 'B wheels + gyro'), ('odom', '/odom          ')):
        end = lidar[name][-1]
        print(f'{label}: ({end[0]:.3f}, {end[1]:.3f})  error vs tape = {100 * np.linalg.norm(end - truth):5.1f} cm')
    print(f'total heading change: A {np.degrees(np.sum(inputs.omega_enc[:-1] * np.diff(inputs.t))):.1f} deg, '
          f'B {np.degrees(np.sum(inputs.omega_gyro[:-1] * np.diff(inputs.t))):.1f} deg')

    plot_raw_signals(log, inputs, out / 'raw_signals.png')
    plot_trajectories({'A: wheels only': (lidar['A'], COLORS['A']),
                       'B: wheels + gyro': (lidar['B'], COLORS['B']),
                       '/odom (robot internal)': (lidar['odom'], COLORS['odom'])},
                      rp.START_LIDAR_XY, truth, ARENA_WH, out / 'trajectories.png',
                      f'Dead reckoning - {bag}')
    plot_headings([inputs.t, inputs.t, log.odom[:, 0]], [pose_A[:, 2], pose_B[:, 2], pose_O[:, 2]],
                  ['A: wheels only', 'B: wheels + gyro', '/odom'],
                  [COLORS['A'], COLORS['B'], COLORS['odom']], out / 'headings.png')
    print(f'\nfigures saved in {out.relative_to(ROOT)}')


if __name__ == '__main__':
    main(*sys.argv[1:])
