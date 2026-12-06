"""Step 23: LiDAR measurement model.

1. scan -> points in the robot and arena frames (checked on the start scan)
2. range-bearing model h(x, L) and its Jacobians (checked numerically)
3. ICP scan matching against the start scan -> LiDAR reference trajectory (for evaluation only)
4. heading from LiDAR vs heading from the gyro Kalman filter

Run from the repo root:  python src/step23_lidar_model.py
"""
from pathlib import Path

import numpy as np

from dfa import noise_params as npar
from dfa import robot_params as rp
from dfa.bag_reader import BagReader
from dfa.dead_reckoning import DeadReckoning
from dfa.heading_kf import HeadingKalmanFilter
from dfa.lidar_model import (inverse_range_bearing, range_bearing, range_bearing_jacobians, robot_to_world,
                             scan_to_robot)
from dfa.lidar_plots import plot_heading_difference, plot_reference_scan, plot_scan_maps
from dfa.odometry import OdometryInputs
from dfa.scan_matching import ScanMatcher

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results' / 'step23'
TAPE_END_LIDAR = {'straight_1': (1.49, 2.15), 'straight_2': (1.445, 2.16), 'straight_3': (1.42, 2.22),
                  'square_1lap': (0.355, 2.26), 'square_3laps': (0.35, 2.19), 'free_drive': (0.41, 2.16)}
MAX_TURN_RATE = 0.1   # rad/s: skip scans taken while turning (a scan lasts 0.127 s -> motion distortion)


def reference_cloud(reader):
    scans = reader.read_scans(ROOT / 'data_raw' / 'map_scan_start')
    r_med = np.nanmedian(np.where(scans.valid(), scans.ranges, np.nan), axis=0)
    return robot_to_world(scan_to_robot(r_med, scans.angles, np.isfinite(r_med)), rp.START_POSE)


def check_jacobians():
    pose, lm, eps = np.array([1.2, 2.0, 0.7]), np.array([2.5, 3.1]), 1e-6
    H_x, H_l = range_bearing_jacobians(pose, lm)
    num_x = np.column_stack([(range_bearing(pose + eps * e, lm) - range_bearing(pose - eps * e, lm)) / (2 * eps)
                             for e in np.eye(3)])
    num_l = np.column_stack([(range_bearing(pose, lm + eps * e) - range_bearing(pose, lm - eps * e)) / (2 * eps)
                             for e in np.eye(2)])
    z = range_bearing(pose, lm)
    print('--- range-bearing model check (pose (1.2, 2.0, 0.7), landmark (2.5, 3.1)) ---')
    print(f'z = h(x, L) = [{z[0]:.4f} m, {np.degrees(z[1]):.2f} deg];  inverse -> {inverse_range_bearing(pose, z)}')
    print('H_x analytic:\n', np.round(H_x, 5), '\nmax |analytic - numeric|:', f'{np.abs(H_x - num_x).max():.1e}')
    print('H_l analytic:\n', np.round(H_l, 5), '\nmax |analytic - numeric|:', f'{np.abs(H_l - num_l).max():.1e}')


def icp_trajectory(reader, matcher, bag):
    """Dead reckoning with the gyro KF heading, and an ICP pose for every scan taken while not turning."""
    log = reader.read(ROOT / 'data_raw' / bag)
    scans = reader.read_scans(ROOT / 'data_raw' / bag, t0=log.t0)
    inp = OdometryInputs(log, wheel_radius=rp.WHEEL_RADIUS_CAL)
    kf = HeadingKalmanFilter(npar.SIGMA_ALPHA, npar.SIGMA_GYRO).run(inp.t, inp.omega_gyro)
    dr = DeadReckoning(rp.START_POSE).run_with_heading(inp.t, inp.v, kf['x'][:, 0])
    dr[:, 2] = np.unwrap(dr[:, 2])
    turn = np.abs(np.interp(scans.t, inp.t, inp.omega_gyro))
    valid = scans.valid()
    rows, dr_cloud, icp_cloud = [], [], []
    for k in np.where((turn < MAX_TURN_RATE) & (scans.t >= inp.t[0]) & (scans.t <= inp.t[-1]))[0]:
        init = np.array([np.interp(scans.t[k], inp.t, dr[:, i]) for i in range(3)])
        pts = scan_to_robot(scans.ranges[k], scans.angles, valid[k])
        pose, inlier, rms = matcher.match(pts, init)
        rows.append((scans.t[k], *pose, *init, inlier, rms))
        if k % 3 == 0:
            dr_cloud.append(robot_to_world(pts, init))
            icp_cloud.append(robot_to_world(pts, pose))
    res = np.array(rows)
    np.savez(OUT / f'icp_{bag}.npz', t=res[:, 0], pose_icp=res[:, 1:4], pose_dr=res[:, 4:7],
             inlier=res[:, 7], rms=res[:, 8])
    return res, np.vstack(dr_cloud), np.vstack(icp_cloud)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    reader = BagReader()
    ref = reference_cloud(reader)
    plot_reference_scan(ref, rp.START_LIDAR_XY, OUT / 'reference_scan.png')
    check_jacobians()

    matcher = ScanMatcher(ref)
    print('\n--- ICP against the start scan (scans with |omega| < 0.1 rad/s) ---')
    print(f'{"bag":13s} {"scans":>5s} {"inliers":>8s} {"rms":>8s} {"dtheta start":>13s} {"dtheta end":>11s}'
          f' {"ICP end err":>12s} {"DR end err":>11s}')
    series = []
    for bag, tape in TAPE_END_LIDAR.items():
        res, dr_cloud, icp_cloud = icp_trajectory(reader, matcher, bag)
        dth = np.degrees(np.angle(np.exp(1j * (res[:, 3] - res[:, 6]))))
        end_icp = rp.lidar_position(res[-5:, 1:4]).mean(axis=0)
        end_dr = rp.lidar_position(res[-1:, 4:7])
        print(f'{bag:13s} {len(res):5d} {np.median(res[:, 7]):8.2f} {1000 * np.median(res[:, 8]):6.1f}mm'
              f' {dth[:5].mean():+10.2f}deg {dth[-5:].mean():+8.2f}deg'
              f' {100 * np.linalg.norm(end_icp - tape):9.1f} cm {100 * np.linalg.norm(end_dr - tape):8.1f} cm')
        if bag in ('square_3laps', 'free_drive', 'square_1lap'):
            series.append((bag, res[:, 0], dth))
        if bag == 'free_drive':
            plot_scan_maps([('scans placed with dead-reckoning poses', dr_cloud),
                            ('scans placed with ICP poses', icp_cloud)], OUT / 'scan_maps_free_drive.png',
                           'free_drive: every 3rd scan in the arena frame')
    plot_heading_difference(series, OUT / 'heading_difference.png')
    print(f'\nresults and figures saved in {OUT.relative_to(ROOT)}')


if __name__ == '__main__':
    main()
