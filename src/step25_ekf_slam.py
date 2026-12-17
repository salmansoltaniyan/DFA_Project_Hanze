"""Step 25: EKF-SLAM with corner landmarks (unknown map), compared with dead reckoning and /odom.

1. check the Jacobians of the inverse model (new landmark) numerically
2. run EKF-SLAM on every recording: inputs v (wheels) and omega (gyro), measurements = corners of each scan
3. evaluate against the ICP reference trajectory (step 23), the tape measure (end point) and the
   reference corners (step 24); the references are never filter inputs
4. consistency (NIS), sensitivity (Q scale, omega input, deskew), run time
Frames: the filter starts at the tape start pose. The robot was placed by eye (heading off by up to 2.6 deg),
so for the comparison with ICP every estimate is moved by the same rigid transform that maps the tape start
pose onto the ICP start pose (true start). End-point errors vs the tape are given both ways.

Needs results/step23/icp_*.npz and results/step24/reference_landmarks.npz.
Run from the repo root:  python src/step25_ekf_slam.py
"""
import time
from pathlib import Path

import numpy as np

from dfa import noise_params as npar
from dfa import robot_params as rp
from dfa.bag_reader import BagReader
from dfa.dead_reckoning import DeadReckoning, wrap_angle
from dfa.ekf_slam import EKFSlam, run_ekf_slam
from dfa.frames import odom_to_arena
from dfa.heading_kf import HeadingKalmanFilter
from dfa.landmarks import CornerExtractor
from dfa.lidar_model import (inverse_range_bearing, inverse_range_bearing_jacobians, robot_to_world,
                             scan_to_robot)
from dfa.odometry import OdometryInputs
from dfa.slam_plots import plot_convergence, plot_correlation, plot_error_time, plot_nis, plot_slam_runs

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results' / 'step25'
TAPE_END_LIDAR = {'straight_1': (1.49, 2.15), 'straight_2': (1.445, 2.16), 'straight_3': (1.42, 2.22),
                  'square_1lap': (0.355, 2.26), 'square_3laps': (0.35, 2.19), 'free_drive': (0.41, 2.16)}
MATCH = 0.10   # m: an EKF landmark 'is' a reference corner if it is closer than this


# ---------------------------------------------------------------- helpers
def se2(p):
    c, s = np.cos(p[2]), np.sin(p[2])
    return np.array([[c, -s, p[0]], [s, c, p[1]], [0.0, 0.0, 1.0]])


def transform(A, poses):
    out = np.array(poses, dtype=float, copy=True)
    out[:, :2] = poses[:, :2] @ A[:2, :2].T + A[:2, 2]
    out[:, 2] = wrap_angle(poses[:, 2] + np.arctan2(A[1, 0], A[0, 0]))
    return out


def interp_poses(t_new, t, poses):
    th = np.unwrap(poses[:, 2])
    return np.column_stack([np.interp(t_new, t, poses[:, 0]), np.interp(t_new, t, poses[:, 1]),
                            wrap_angle(np.interp(t_new, t, th))])


def pose_error(est, ref):
    e = est - ref
    e[:, 2] = wrap_angle(e[:, 2])
    return e


def rmse_pos(e):
    return float(np.sqrt(np.mean(e[:, 0] ** 2 + e[:, 1] ** 2)))


def check_inverse_jacobians():
    pose, z, eps = np.array([1.2, 2.0, 0.7]), np.array([1.6, -0.4]), 1e-6
    G_x, G_z = inverse_range_bearing_jacobians(pose, z)
    num_x = np.column_stack([(inverse_range_bearing(pose + eps * e, z) - inverse_range_bearing(pose - eps * e, z))
                             / (2 * eps) for e in np.eye(3)])
    num_z = np.column_stack([(inverse_range_bearing(pose, z + eps * e) - inverse_range_bearing(pose, z - eps * e))
                             / (2 * eps) for e in np.eye(2)])
    print('--- inverse model g(pose, z) (new landmark): Jacobians, analytic vs numeric ---')
    print('G_x:\n', np.round(G_x, 5), f'\nmax |analytic - numeric| = {np.abs(G_x - num_x).max():.1e}')
    print('G_z:\n', np.round(G_z, 5), f'\nmax |analytic - numeric| = {np.abs(G_z - num_z).max():.1e}')


# ---------------------------------------------------------------- data
def load_bag(reader, extractor, bag):
    """Inputs, scans and the corners of every scan (deskewed and raw)."""
    log = reader.read(ROOT / 'data_raw' / bag)
    scans = reader.read_scans(ROOT / 'data_raw' / bag, t0=log.t0)
    inp = OdometryInputs(log, wheel_radius=rp.WHEEL_RADIUS_CAL)
    keep = (scans.t >= inp.t[0]) & (scans.t <= inp.t[-1])
    st, ranges, valid = scans.t[keep], scans.ranges[keep], scans.valid()[keep]
    om, v = np.interp(st, inp.t, inp.omega_gyro), np.interp(st, inp.t, inp.v)
    t0 = time.perf_counter()
    corners = [extractor.extract(ranges[k], scans.angles, valid[k], omega=om[k], v=v[k])[0] for k in range(len(st))]
    t_extract = (time.perf_counter() - t0) / len(st)
    corners_raw = [extractor.extract(ranges[k], scans.angles, valid[k])[0] for k in range(len(st))]
    return dict(log=log, inp=inp, st=st, corners=corners, corners_raw=corners_raw, t_extract=t_extract,
                icp=np.load(ROOT / 'results' / 'step23' / f'icp_{bag}.npz'))


def new_filter(q_scale=1.0, r_scale=1.0, min_range=0.3):
    """P0 = 0: the map frame is defined by the start pose (tape). q_scale/r_scale multiply the measured sigmas."""
    return EKFSlam(rp.START_POSE, np.zeros((3, 3)), q_scale * npar.SIGMA_V, q_scale * npar.SIGMA_GYRO,
                   r_scale * npar.SIGMA_CORNER, min_range=min_range)


def evaluate(d, out, slam):
    """EKF pose error vs ICP (aligned with the true start pose), NIS of all updates."""
    icp = d['icp']
    A = se2(icp['pose_icp'][0]) @ np.linalg.inv(se2(rp.START_POSE))
    k = np.searchsorted(out['t'], icp['t']).clip(0, len(out['t']) - 1)
    ok = np.abs(out['t'][k] - icp['t']) < 1e-3
    err = pose_error(transform(A, out['pose'][k[ok]]), icp['pose_icp'][ok])
    nis = np.array([e[4] for ev in out['events'] for e in ev if e[0] == 'update'])
    return A, k[ok], ok, err, nis


def run_once(d, q_scale=1.0, r_scale=1.0, min_range=0.3, omega=None, corners=None, on_scan=None):
    slam = new_filter(q_scale, r_scale, min_range)
    inp = d['inp']
    out = run_ekf_slam(slam, inp.t, inp.v, inp.omega_gyro if omega is None else omega, d['st'],
                       d['corners'] if corners is None else corners, on_scan=on_scan)
    return slam, out


# ---------------------------------------------------------------- main
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    check_inverse_jacobians()
    reader, extractor = BagReader(), CornerExtractor()
    ref = np.load(ROOT / 'results' / 'step24' / 'reference_landmarks.npz')
    data = {bag: load_bag(reader, extractor, bag) for bag in TAPE_END_LIDAR}

    print('\n--- EKF-SLAM vs ICP reference (all estimates moved to the true start pose) ---')
    print(f'{"bag":13s} {"scans":>5s} | {"pos RMSE [cm]":>22s} | {"max [cm]":>8s} | {"heading RMSE [deg]":>20s} |'
          f' {"NIS<5.99":>8s}')
    print(f'{"":13s} {"":5s} | {"EKF":>6s} {"DR":>6s} {"odom":>6s}   | {"EKF":>8s} | {"EKF":>6s} {"DR":>6s} {"odom":>6s} |')
    runs, all_nis, summary = [], [], {}
    for bag, d in data.items():
        lm_hist = {}

        def record(k, s, hist=lm_hist):
            for j in range(s.n_landmarks):
                hist.setdefault(s.ids[j], []).append((k, np.sqrt(np.trace(s.P[3 + 2 * j:5 + 2 * j, 3 + 2 * j:5 + 2 * j]) / 2)))

        t0 = time.perf_counter()
        slam, out = run_once(d, on_scan=record)
        t_ekf = (time.perf_counter() - t0) / len(d['st'])
        A, k, ok, err, nis = evaluate(d, out, slam)
        icp, inp, log = d['icp'], d['inp'], d['log']
        dr = DeadReckoning(rp.START_POSE).run(inp.t, inp.v, inp.omega_gyro)
        odom = odom_to_arena(log.odom, rp.START_POSE)
        err_dr = pose_error(transform(A, interp_poses(icp['t'], inp.t, dr)), icp['pose_icp'])
        err_od = pose_error(transform(A, interp_poses(icp['t'], log.odom[:, 0], odom)), icp['pose_icp'])
        all_nis.append(nis)
        lm = slam.landmarks() @ A[:2, :2].T + A[:2, 2]
        P_lm = np.array([A[:2, :2] @ slam.P[3 + 2 * j:5 + 2 * j, 3 + 2 * j:5 + 2 * j] @ A[:2, :2].T
                         for j in range(slam.n_landmarks)]).reshape(-1, 2, 2)
        dist = np.hypot(lm[:, None, 0] - ref['xy'][None, :, 0], lm[:, None, 1] - ref['xy'][None, :, 1])
        nearest = dist.min(axis=1) if len(lm) else np.zeros(0)
        tape = np.array(TAPE_END_LIDAR[bag])
        end = {'EKF': out['traj'][-1], 'DR': dr[-1], 'odom': odom[-1]}
        summary[bag] = dict(
            rmse=(rmse_pos(err), rmse_pos(err_dr), rmse_pos(err_od)), max=float(np.hypot(*err[:, :2].T).max()),
            th=tuple(float(np.degrees(np.sqrt(np.mean(e[:, 2] ** 2)))) for e in (err, err_dr, err_od)),
            nis=float(np.mean(nis < 5.99)), n_lm=slam.n_landmarks, n_removed=slam.n_removed,
            lm_err=nearest, n_ref_found=int((dist.min(axis=0) < MATCH).sum()) if len(lm) else 0,
            end_tape={k_: float(np.linalg.norm(rp.lidar_position(p) - tape)) for k_, p in end.items()},
            end_tape_al={k_: float(np.linalg.norm(rp.lidar_position(transform(A, p[None])[0]) - tape))
                         for k_, p in end.items()},
            events={kind: sum(1 for ev in out['events'] for e in ev if e[0] == kind)
                    for kind in ('update', 'new', 'ambiguous', 'too close')},
            t_extract=d['t_extract'], t_ekf=t_ekf, sd=np.sqrt(np.array([np.diag(P) for P in out['P_pose']])))
        s = summary[bag]
        print(f'{bag:13s} {len(d["st"]):5d} | {100 * s["rmse"][0]:6.2f} {100 * s["rmse"][1]:6.2f} {100 * s["rmse"][2]:6.2f}   |'
              f' {100 * s["max"]:8.2f} | {s["th"][0]:6.2f} {s["th"][1]:6.2f} {s["th"][2]:6.2f} | {100 * s["nis"]:7.1f}%')
        runs.append(dict(name=bag, icp=icp['pose_icp'], ekf=transform(A, out['traj']), dr=transform(A, dr),
                         odom=transform(A, odom), lm=lm, P_lm=P_lm))
        np.savez(OUT / f'ekf_{bag}.npz', t=out['t'], pose=out['pose'], P_pose=out['P_pose'], t_in=inp.t,
                 traj=out['traj'], landmarks=slam.landmarks(), P=slam.P, convex=np.array(slam.convex),
                 n_seen=np.array(slam.n_seen), align=A)
        if bag == 'free_drive':
            sd = summary[bag]['sd'][k]
            plot_error_time(icp['t'][ok], err, sd, icp['t'], err_dr, icp['t'], err_od, OUT / 'error_free_drive.png',
                            'free_drive: error vs ICP reference (EKF-SLAM with its own 2-sigma band)')
            lm_sd = [(out['t'][np.array([h[0] for h in v_])], np.array([h[1] for h in v_]))
                     for v_ in lm_hist.values() if len(v_) > 30]
            sd_pos = np.sqrt((summary[bag]['sd'][:, 0] ** 2 + summary[bag]['sd'][:, 1] ** 2) / 2)
            plot_convergence(out['t'], sd_pos, lm_sd, OUT / 'uncertainty_free_drive.png',
                             'free_drive: uncertainty of the robot and of every landmark (log scale)')
            plot_correlation(slam.P, OUT / 'correlation_free_drive.png', 'free_drive: final correlation matrix of P')

    print('\n--- end point of the LiDAR vs tape measure [cm] (independent of the LiDAR) ---')
    print(f'{"bag":13s} {"as run (tape start)":>24s}   {"moved to true start":>24s}')
    print(f'{"":13s} {"EKF":>8s}{"DR":>8s}{"odom":>8s}   {"EKF":>8s}{"DR":>8s}{"odom":>8s}')
    for bag, s in summary.items():
        a, b = s['end_tape'], s['end_tape_al']
        print(f'{bag:13s} {100 * a["EKF"]:8.1f}{100 * a["DR"]:8.1f}{100 * a["odom"]:8.1f}'
              f'   {100 * b["EKF"]:8.1f}{100 * b["DR"]:8.1f}{100 * b["odom"]:8.1f}')

    print('\n--- map: landmarks of EKF-SLAM vs reference corners (step 24) ---')
    print(f'{"bag":13s} {"landmarks":>9s} {"removed":>8s} {"ref found":>9s} {"error to nearest ref [cm]":>30s}'
          f'   {"update":>6s} {"new":>4s} {"ambig.":>6s} {"<0.3m":>5s}')
    for bag, s in summary.items():
        e = s['events']
        print(f'{bag:13s} {s["n_lm"]:9d} {s["n_removed"]:8d} {s["n_ref_found"]:6d}/{len(ref["xy"])}'
              f'   {" ".join(f"{100 * x:.1f}" for x in s["lm_err"]):>28s}   {e["update"]:6d} {e["new"]:4d}'
              f' {e["ambiguous"]:6d} {e["too close"]:5d}')

    nis = np.concatenate(all_nis)
    print(f'\n--- consistency: NIS of {len(nis)} updates: mean {nis.mean():.2f} (expected 2.00),'
          f' {100 * np.mean(nis < 5.99):.1f}% below 5.99 (expected 95%) ---')
    plot_nis(nis, OUT / 'nis.png')

    print('\n--- sensitivity (mean over the 6 recordings) ---')
    print(f'{"variant":38s} {"pos RMSE [cm]":>14s} {"worst RMSE":>11s} {"heading [deg]":>14s} {"NIS mean":>9s} {"NIS<5.99":>9s} {"landmarks":>10s}')

    def variant(name, **kw):
        r, th, ni, nl, nm = [], [], [], [], []
        for d in data.values():
            slam, out = run_once(d, **{k_: (v_(d) if callable(v_) else v_) for k_, v_ in kw.items()})
            _, _, _, err, nis_ = evaluate(d, out, slam)
            r.append(rmse_pos(err)), th.append(np.degrees(np.sqrt(np.mean(err[:, 2] ** 2))))
            ni.append(np.mean(nis_ < 5.99)), nl.append(slam.n_landmarks), nm.append(nis_.mean())
        print(f'{name:38s} {100 * np.mean(r):14.2f} {100 * np.max(r):11.2f} {np.mean(th):14.2f}'
              f' {np.mean(nm):9.2f} {100 * np.mean(ni):8.1f}% {np.mean(nl):10.1f}')

    for q in (0.5, 1.0, 2.0, 4.0):
        variant(f'Q x {q:g}' + ('  (measured noise, chosen)' if q == 1 else ''), q_scale=q)
    for f in (0.7, 1.5):
        variant(f'R: sigma_c x {f:g}', r_scale=f)
    variant('corners closer than 1.0 m not used', min_range=1.0)
    variant('omega = heading-KF estimate (not gyro)',
            omega=lambda d: HeadingKalmanFilter(npar.SIGMA_ALPHA, npar.SIGMA_GYRO).run(d['inp'].t, d['inp'].omega_gyro)['x'][:, 1])
    variant('corners from raw scans (no deskew)', corners=lambda d: d['corners_raw'])

    te = np.mean([s['t_extract'] for s in summary.values()])
    tk = np.mean([s['t_ekf'] for s in summary.values()])
    print(f'\n--- run time per scan: corner extraction {1000 * te:.1f} ms + EKF-SLAM {1000 * tk:.2f} ms'
          f' (a scan arrives every {1000 * rp.LIDAR_SCAN_PERIOD:.0f} ms) ---')

    scans = reader.read_scans(ROOT / 'data_raw' / 'map_scan_start')
    r_med = np.nanmedian(np.where(scans.valid(), scans.ranges, np.nan), axis=0)
    walls = robot_to_world(scan_to_robot(r_med, scans.angles, np.isfinite(r_med)), rp.START_POSE)
    plot_slam_runs(runs, ref['xy'], walls, OUT / 'slam_runs.png')
    print(f'results and figures saved in {OUT.relative_to(ROOT)}')


if __name__ == '__main__':
    main()
