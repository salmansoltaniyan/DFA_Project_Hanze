"""Step 22: Kalman filter for the heading [theta, omega], then dead reckoning with the filtered heading.

Run from the repo root:  python src/step22_heading_kf.py
"""
from pathlib import Path

import numpy as np

from dfa import noise_params as npar
from dfa import robot_params as rp
from dfa.bag_reader import BagReader
from dfa.dead_reckoning import DeadReckoning
from dfa.heading_kf import HeadingKalmanFilter, nis_inside_fraction
from dfa.heading_plots import plot_innovation, plot_omega_zoom, plot_theta_uncertainty
from dfa.odometry import OdometryInputs
from dfa.plotting import COLORS, plot_trajectories

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results' / 'step22'
TAPE_END_LIDAR = {'square_1lap': (0.355, 2.26), 'square_3laps': (0.35, 2.19), 'free_drive': (0.41, 2.16),
                  'straight_1': (1.49, 2.15), 'straight_2': (1.445, 2.16), 'straight_3': (1.42, 2.22),
                  'rotate_1': (0.40, 2.19), 'rotate_2': (0.40, 2.19)}
ARENA_WH = (2.865, 4.685)


def make_filter(with_wheels):
    return HeadingKalmanFilter(sigma_alpha=npar.SIGMA_ALPHA, sigma_gyro=npar.SIGMA_GYRO,
                               sigma_enc=npar.SIGMA_OMEGA_ENC if with_wheels else None,
                               theta0=rp.START_THETA)


def end_error(poses, truth):
    return 100 * np.linalg.norm(rp.lidar_position(poses)[-1] - np.asarray(truth))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    reader = BagReader()
    print(f'{"bag":13s} {"B: gyro integ.":>15s} {"B + calib r":>12s} {"KF gyro":>9s} {"KF gyro+wheels":>15s}'
          f' {"sigma_theta end":>16s} {"NIS inside 2s":>14s}')
    for bag, truth in TAPE_END_LIDAR.items():
        log = reader.read(ROOT / 'data_raw' / bag)
        raw = OdometryInputs(log)                                     # r = 36 mm (step 20)
        cal = OdometryInputs(log, wheel_radius=rp.WHEEL_RADIUS_CAL)   # r calibrated (step 21)
        t = cal.t

        kf1 = make_filter(False).run(t, cal.omega_gyro)
        kf2 = make_filter(True).run(t, np.column_stack([cal.omega_gyro, cal.omega_enc]))

        pose_B = DeadReckoning(rp.START_POSE).run(t, raw.v, raw.omega_gyro)
        pose_Bc = DeadReckoning(rp.START_POSE).run(t, cal.v, cal.omega_gyro)
        pose_K1 = DeadReckoning(rp.START_POSE).run_with_heading(t, cal.v, kf1['x'][:, 0])
        pose_K2 = DeadReckoning(rp.START_POSE).run_with_heading(t, cal.v, kf2['x'][:, 0])

        sig_end = np.degrees(np.sqrt(kf1['P'][-1, 0, 0]))
        nis = nis_inside_fraction(kf1['y'], kf1['S'])
        print(f'{bag:13s} {end_error(pose_B, truth):12.1f} cm {end_error(pose_Bc, truth):9.1f} cm'
              f' {end_error(pose_K1, truth):6.1f} cm {end_error(pose_K2, truth):12.1f} cm'
              f' {sig_end:13.2f} deg {100 * nis:12.1f} %')

        if bag == 'square_1lap':
            turn_start = t[np.argmax(np.abs(cal.omega_gyro) > 0.3)]
            plot_omega_zoom(t, cal.omega_gyro, cal.omega_enc, kf1['x'][:, 1], kf2['x'][:, 1],
                            turn_start - 1.0, turn_start + 2.5, OUT / 'omega_zoom.png')
            plot_innovation(t, kf1['y'][:, 0], kf1['S'][:, 0, 0], OUT / 'innovation.png', bag)
            k_gain = kf1['K'][:, :, 0]
            print(f'   steady-state Kalman gain K = [{k_gain[-1, 0]:.4f}, {k_gain[-1, 1]:.4f}]'
                  f'   (theta row, omega row)')
        if bag == 'free_drive':
            plot_theta_uncertainty(t, kf1['x'][:, 0], kf1['P'][:, 0, 0], OUT / 'theta_uncertainty.png',
                                   f'{bag}: heading from the Kalman filter')
        if bag in ('square_3laps', 'free_drive'):
            plot_trajectories({'B: gyro integration, r=36 mm': (rp.lidar_position(pose_B), COLORS['B']),
                               'KF gyro, calibrated r': (rp.lidar_position(pose_K1), 'k'),
                               'KF gyro + wheels, calibrated r': (rp.lidar_position(pose_K2), '#ff7f0e')},
                              rp.START_LIDAR_XY, truth, ARENA_WH, OUT / f'trajectories_{bag}.png',
                              f'Heading KF - {bag}')
    print(f'\nfigures saved in {OUT.relative_to(ROOT)}')


if __name__ == '__main__':
    main()
