"""Step 24: corner landmarks from LiDAR scans (input for EKF-SLAM).

1. corners in single scans (the start scan and a scan near the boxes)            -> figure
2. every scan of every recording: corners with and without deskew; a reference pose per scan
   (dead reckoning with the gyro-KF heading, corrected by the nearest step-23 ICP pose)
3. reference landmarks: cluster all detections in the arena frame (evaluation only, not a filter input)
4. measurement noise of a corner: z - h(pose_ref, L) for associated detections   -> R for EKF-SLAM
5. motion distortion: bearing error vs turn rate, raw vs deskewed scans
6. static repeatability: robot standing still at the start (map_scan_start)

Needs the step-23 results (results/step23/icp_*.npz).  Run from the repo root:  python src/step24_landmarks.py
"""
from pathlib import Path

import numpy as np

from dfa import noise_params as npar
from dfa import robot_params as rp
from dfa.bag_reader import BagReader
from dfa.dead_reckoning import DeadReckoning, wrap_angle
from dfa.heading_kf import HeadingKalmanFilter
from dfa.landmark_plots import plot_corner_noise, plot_extraction_examples, plot_landmark_map, plot_turn_bias
from dfa.landmarks import CornerExtractor, ReferenceLandmarks, corners_to_world
from dfa.lidar_model import range_bearing, robot_to_world, scan_to_robot
from dfa.noise_analysis import robust_std
from dfa.odometry import OdometryInputs

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results' / 'step24'
ICP = ROOT / 'results' / 'step23'
BAGS = ('straight_1', 'straight_2', 'straight_3', 'square_1lap', 'square_3laps', 'free_drive')
MAX_ICP_AGE = 4.0     # s: use a scan only if an ICP pose exists within this time (dead reckoning bridges the gap)
GATE = 0.25           # m: a detection belongs to a reference landmark if it is closer than this
SLOW = 0.1            # rad/s: below this the robot counts as not turning


def reference_poses(inp, scan_t, icp):
    """Pose for every scan time: dead reckoning (gyro-KF heading), shifted by the offset ICP - DR of the
    nearest ICP pose. Over a few seconds dead reckoning drifts only millimetres, so this bridges turns,
    where step 23 skipped ICP. NaN where no ICP pose is within MAX_ICP_AGE."""
    kf = HeadingKalmanFilter(npar.SIGMA_ALPHA, npar.SIGMA_GYRO).run(inp.t, inp.omega_gyro)
    dr = DeadReckoning(rp.START_POSE).run_with_heading(inp.t, inp.v, kf['x'][:, 0])
    dr[:, 2] = np.unwrap(dr[:, 2])
    dr_at_icp = np.column_stack([np.interp(icp['t'], inp.t, dr[:, i]) for i in range(3)])
    offset = icp['pose_icp'] - dr_at_icp
    offset[:, 2] = wrap_angle(offset[:, 2])
    j = np.abs(scan_t[:, None] - icp['t'][None, :]).argmin(axis=1)
    poses = np.column_stack([np.interp(scan_t, inp.t, dr[:, i]) for i in range(3)]) + offset[j]
    poses[np.abs(icp['t'][j] - scan_t) > MAX_ICP_AGE] = np.nan
    return poses


def process_bag(reader, extractor, bag):
    """Corners of every scan of one recording. Returns a dict of per-detection arrays."""
    log = reader.read(ROOT / 'data_raw' / bag)
    scans = reader.read_scans(ROOT / 'data_raw' / bag, t0=log.t0)
    inp = OdometryInputs(log, wheel_radius=rp.WHEEL_RADIUS_CAL)
    inside = (scans.t >= inp.t[0]) & (scans.t <= inp.t[-1])
    t = scans.t[inside]
    ranges, valid = scans.ranges[inside], scans.valid()[inside]
    poses = reference_poses(inp, t, np.load(ICP / f'icp_{bag}.npz'))
    omega, v = np.interp(t, inp.t, inp.omega_gyro), np.interp(t, inp.t, inp.v)

    det = {key: [] for key in ('scan', 'z', 'world', 'convex', 'omega', 'pose', 'z_raw_phi', 'world_raw')}
    n_corners = np.zeros(len(t), int)
    for k in range(len(t)):
        corners, _, _ = extractor.extract(ranges[k], scans.angles, valid[k], omega=omega[k], v=v[k])
        raw, _, _ = extractor.extract(ranges[k], scans.angles, valid[k])
        n_corners[k] = len(corners)
        if np.isnan(poses[k, 0]):
            continue
        world = corners_to_world(corners, poses[k])
        world_raw = corners_to_world(raw, poses[k])
        for c, w in zip(corners, world):
            # the same corner in the raw scan (for the motion-distortion figure), NaN if it was not found
            near = np.hypot(*(world_raw - w).T) if len(raw) else np.array([np.inf])
            i = int(np.argmin(near))
            det['scan'].append(k)
            det['z'].append(c.z)
            det['world'].append(w)
            det['convex'].append(c.convex)
            det['omega'].append(omega[k])
            det['pose'].append(poses[k])
            det['z_raw_phi'].append(raw[i].z[1] if near[i] < 0.10 else np.nan)
            det['world_raw'].append(world_raw[i] if near[i] < 0.10 else (np.nan, np.nan))
    det = {key: np.array(val) for key, val in det.items()}
    det['n_scans'], det['n_corners'], det['omega_scan'] = len(t), n_corners, omega
    det['have_pose'] = ~np.isnan(poses[:, 0])
    return det


def residuals(det, ref):
    """Associate every detection with the nearest reference landmark and return z - h(pose, L)."""
    label = ref.nearest(det['world'], GATE)
    err = np.full((len(label), 2), np.nan)
    err_raw_phi = np.full(len(label), np.nan)
    for i in np.flatnonzero(label >= 0):
        zh = range_bearing(det['pose'][i], ref.xy[label[i]])
        err[i] = det['z'][i][0] - zh[0], wrap_angle(det['z'][i][1] - zh[1])
        err_raw_phi[i] = wrap_angle(det['z_raw_phi'][i] - zh[1])
    return label, err, err_raw_phi


def static_repeatability(reader, extractor, ref):
    """Robot still at the start pose: spread of z for every landmark seen in map_scan_start."""
    scans = reader.read_scans(ROOT / 'data_raw' / 'map_scan_start')
    valid = scans.valid()
    rows = []
    for k in range(len(scans.t)):
        corners, _, _ = extractor.extract(scans.ranges[k], scans.angles, valid[k])
        label = ref.nearest(corners_to_world(corners, rp.START_POSE), GATE)
        rows += [(j, *c.z) for j, c in zip(label, corners) if j >= 0]
    rows = np.array(rows)
    print(f'\n--- static repeatability: robot still at the start, {len(scans.t)} scans ---')
    print(f'{"landmark":>8s} {"seen":>5s} {"range":>8s} {"sd range":>9s} {"sd bearing":>11s}')
    for j in np.unique(rows[:, 0]).astype(int):
        m = rows[:, 0] == j
        print(f'{"L" + str(j + 1):>8s} {m.sum():5d} {rows[m, 1].mean():7.3f}m {1000 * rows[m, 1].std():7.1f}mm'
              f' {np.degrees(rows[m, 2].std()):9.3f}deg')
    return scans, valid


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    reader, extractor = BagReader(), CornerExtractor()

    # 2. all recordings
    dets = {bag: process_bag(reader, extractor, bag) for bag in BAGS}
    world = np.vstack([d['world'] for d in dets.values()])
    convex = np.concatenate([d['convex'] for d in dets.values()])

    # 3. reference landmarks (evaluation only)
    ref = ReferenceLandmarks().build(world, convex)
    np.savez(OUT / 'reference_landmarks.npz', xy=ref.xy, count=ref.count, convex=ref.convex, spread=ref.spread)
    print('--- reference landmarks (clusters of all detections, arena frame; evaluation only) ---')
    print(f'{"":4s} {"x [m]":>7s} {"y [m]":>7s} {"type":>13s} {"detections":>10s} {"spread x,y [cm]":>16s}')
    for j, (xy, n, conv, sd) in enumerate(zip(ref.xy, ref.count, ref.convex, ref.spread)):
        print(f'L{j + 1:<3d} {xy[0]:7.3f} {xy[1]:7.3f} {"box corner" if conv else "inside corner":>13s} {n:10d}'
              f' {100 * sd[0]:7.1f},{100 * sd[1]:4.1f}')

    # 4. detection statistics and measurement noise
    print('\n--- detections per recording ---')
    print(f'{"bag":13s} {"scans":>6s} {"corners/scan":>13s} {">=1 corner":>11s} {">=2 corners":>12s} {"associated":>11s}')
    all_err, all_raw, all_om, all_label = [], [], [], []
    for bag, d in dets.items():
        label, err, err_raw = residuals(d, ref)
        nc = d['n_corners'][d['have_pose']]
        print(f'{bag:13s} {d["n_scans"]:6d} {nc.mean():13.2f} {100 * np.mean(nc >= 1):10.0f}% {100 * np.mean(nc >= 2):11.0f}%'
              f' {100 * np.mean(label >= 0):10.1f}%')
        all_err.append(err), all_raw.append(err_raw), all_om.append(d['omega']), all_label.append(label)
    err, err_raw, om, label = np.vstack(all_err), np.concatenate(all_raw), np.concatenate(all_om), np.concatenate(all_label)
    ok = label >= 0
    slow = ok & (np.abs(om) < SLOW)
    turn = ok & (np.abs(om) >= SLOW)
    print('\n--- corner measurement noise z - h(pose_ref, L) (deskewed scans) ---')
    for name, m in (('not turning', slow), ('turning', turn), ('all', ok)):
        print(f'{name:12s} n={m.sum():6d}  range: mean {100 * err[m, 0].mean():+5.2f} cm, sd {100 * err[m, 0].std():5.2f} cm,'
              f' robust {100 * robust_std(err[m, 0]):5.2f} cm   bearing: mean {np.degrees(err[m, 1].mean()):+5.2f} deg,'
              f' sd {np.degrees(err[m, 1].std()):5.2f} deg, robust {np.degrees(robust_std(err[m, 1])):5.2f} deg')
    r = np.concatenate([d['z'][:, 0] for d in dets.values()])
    lat = err[:, 1] * r                               # sideways error in metres
    print('\n--- the same in metres, by range (corner position error is about the same in every direction) ---')
    print(f'{"range":>10s} {"n":>6s} {"sd range":>9s} {"sd sideways":>12s} {"sd bearing":>11s}')
    for a, b in zip((0.3, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5), (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.5)):
        m = ok & (r >= a) & (r < b)
        print(f'{a:4.1f}-{b:<4.1f}m {m.sum():6d} {100 * err[m, 0].std():7.2f}cm {100 * lat[m].std():10.2f}cm'
              f' {np.degrees(err[m, 1].std()):9.2f}deg')
    sigma_c = float(np.sqrt(np.mean(err[ok, 0] ** 2 + lat[ok] ** 2) / 2))   # rms over both directions
    d2 = (err[ok, 0] ** 2 + lat[ok] ** 2) / sigma_c ** 2                   # Mahalanobis distance with R(r)
    print(f'sigma_c = {100 * sigma_c:.2f} cm  ->  R(r) = diag(sigma_c^2, (sigma_c/r)^2);'
          f' {100 * np.mean(d2 < 5.99):.1f}% of detections inside the 95% gate (chi2, 2 dof: 5.99)')

    # 5. motion distortion
    m = ok & ~np.isnan(err_raw)
    fit = lambda e: np.polyfit(om[m], e[m], 1)[0]
    print(f'\n--- motion distortion: bearing error = tau * omega ---\n'
          f'raw scans      : tau = {fit(err_raw):+.4f} s  (half a sweep = {rp.LIDAR_SCAN_PERIOD / 2:.4f} s)\n'
          f'deskewed scans : tau = {fit(err[:, 1]):+.4f} s')
    plot_turn_bias(om[m], err_raw[m], err[m, 1], OUT / 'turn_bias.png')
    plot_corner_noise(err[ok, 0], lat[ok], r[ok], err[ok, 1], sigma_c, OUT / 'corner_noise.png')
    plot_landmark_map(world, label, ref, robot_to_world(*_start_cloud(reader)), OUT / 'landmark_map.png')

    # 6. static repeatability, 1. example figure
    scans, valid = static_repeatability(reader, extractor, ref)
    c0, l0, p0 = extractor.extract(scans.ranges[100], scans.angles, valid[100])
    fd = dets['free_drive']
    k = int(np.argmax(np.bincount(fd['scan'][fd['convex']]))) if fd['convex'].any() else 0
    fd_log = reader.read(ROOT / 'data_raw' / 'free_drive')
    fd_scans = reader.read_scans(ROOT / 'data_raw' / 'free_drive', t0=fd_log.t0)
    inp = OdometryInputs(fd_log, wheel_radius=rp.WHEEL_RADIUS_CAL)
    kk = np.flatnonzero((fd_scans.t >= inp.t[0]) & (fd_scans.t <= inp.t[-1]))[k]
    c1, l1, p1 = extractor.extract(fd_scans.ranges[kk], fd_scans.angles, fd_scans.valid()[kk],
                                   omega=fd['omega_scan'][k], v=float(np.interp(fd_scans.t[kk], inp.t, inp.v)))
    plot_extraction_examples([('start scan (robot still, facing +x)', p0, l0, c0),
                              (f'free_drive, t = {fd_scans.t[kk]:.1f} s (most box corners)', p1, l1, c1)],
                             OUT / 'extraction_examples.png')
    print(f'\nR for EKF-SLAM: R(r) = diag(sigma_c^2, (sigma_c / r)^2) with sigma_c = {sigma_c:.4f} m'
          f' (e.g. r = 3 m: sigma_bearing = {np.degrees(sigma_c / 3):.2f} deg)')
    print(f'results and figures saved in {OUT.relative_to(ROOT)}')


def _start_cloud(reader):
    """Median start scan as robot-frame points and the start pose (for the background of the map figure)."""
    scans = reader.read_scans(ROOT / 'data_raw' / 'map_scan_start')
    r = np.nanmedian(np.where(scans.valid(), scans.ranges, np.nan), axis=0)
    return scan_to_robot(r, scans.angles, np.isfinite(r)), rp.START_POSE


if __name__ == '__main__':
    main()
