"""Step 27: final comparison of all methods with the same metrics, drift analysis, figures for the report.

Methods: dead reckoning with wheels only, dead reckoning with v from the wheels and the heading from the
[theta, omega] Kalman filter (step 22), the robot's own /odom (baseline), EKF-SLAM (step 25), particle filter (step 26).
Reference: ICP (step 23) during the run, the tape measure at the end.

Needs results/step23, step24, step25, step26.  Run from the repo root:  python src/step27_evaluation.py
"""
from pathlib import Path

import numpy as np

from dfa import noise_params as npar
from dfa import robot_params as rp
from dfa.bag_reader import BagReader
from dfa.dead_reckoning import DeadReckoning
from dfa.evaluation import (MethodResult, binned, errors_vs_reference, path_length, start_alignment, transform)
from dfa.frames import odom_to_arena
from dfa.heading_kf import HeadingKalmanFilter
from dfa.lidar_model import robot_to_world, scan_to_robot
from dfa.odometry import OdometryInputs
from dfa.report_plots import plot_error_time, plot_error_vs_distance, plot_trajectories

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / 'results'
OUT = RES / 'step27'
TAPE_END_LIDAR = {'straight_1': (1.49, 2.15), 'straight_2': (1.445, 2.16), 'straight_3': (1.42, 2.22),
                  'square_1lap': (0.355, 2.26), 'square_3laps': (0.35, 2.19), 'free_drive': (0.41, 2.16)}
METHODS = ('DR wheels only', 'DR wheels + gyro', '/odom', 'EKF-SLAM', 'PF')


def evaluate_bag(reader, bag):
    """All methods of one recording -> {method: MethodResult}, plus trajectories for the figures."""
    log = reader.read(ROOT / 'data_raw' / bag)
    inp = OdometryInputs(log, wheel_radius=rp.WHEEL_RADIUS_CAL)
    icp = np.load(RES / 'step23' / f'icp_{bag}.npz')
    t_ref, ref = icp['t'], icp['pose_icp']
    A = start_alignment(ref[0], rp.START_POSE)
    kf = HeadingKalmanFilter(npar.SIGMA_ALPHA, npar.SIGMA_GYRO).run(inp.t, inp.omega_gyro)
    ekf = np.load(RES / 'step25' / f'ekf_{bag}.npz')
    pf = np.load(RES / 'step26' / f'pf_{bag}.npz')
    traj = {   # (times, poses as run from the tape start, alignment to apply for the comparison)
        'DR wheels only': (inp.t, DeadReckoning(rp.START_POSE).run(inp.t, inp.v, inp.omega_enc), A),
        'DR wheels + gyro': (inp.t, DeadReckoning(rp.START_POSE).run_with_heading(inp.t, inp.v, kf['x'][:, 0]), A),
        '/odom': (log.odom[:, 0], odom_to_arena(log.odom, rp.START_POSE), A),
        'EKF-SLAM': (ekf['t_in'], ekf['traj'], ekf['align']),
        'PF': (pf['t'], pf['pose'], np.eye(3)),
    }
    tape = np.array(TAPE_END_LIDAR[bag])
    res, aligned = {}, {}
    for name, (t, poses, T) in traj.items():
        al = transform(T, poses)
        aligned[name] = rp.lidar_position(al)
        e = errors_vs_reference(t, al, t_ref, ref)
        res[name] = MethodResult(name, t_ref, e, float(np.linalg.norm(rp.lidar_position(poses[-1]) - tape)))
    # distance travelled (wheels) at the reference times, and the EKF 2-sigma band
    dist = np.interp(t_ref, inp.t, path_length(traj['DR wheels + gyro'][1][:, :2]))
    k = np.searchsorted(ekf['t'], t_ref).clip(0, len(ekf['t']) - 1)
    band = 2 * np.sqrt(ekf['P_pose'][k, 0, 0] + ekf['P_pose'][k, 1, 1])
    lm = ekf['landmarks'] @ ekf['align'][:2, :2].T + ekf['align'][:2, 2]
    return dict(res=res, dist=dist, t_ref=t_ref, icp_xy=rp.lidar_position(ref), traj=aligned, band=band, lm=lm,
                duration=float(inp.t[-1] - inp.t[0]), length=float(dist[-1]))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    reader = BagReader()
    bags = {bag: evaluate_bag(reader, bag) for bag in TAPE_END_LIDAR}

    print('--- recordings ---')
    for bag, b in bags.items():
        print(f'{bag:13s} {b["duration"]:6.1f} s  {b["length"]:5.2f} m travelled  {len(b["t_ref"]):5d} ICP poses')

    for title, key, scale, unit in (('position RMSE vs ICP', 'rmse', 100, 'cm'), ('max position error vs ICP', 'max', 100, 'cm'),
                                    ('heading RMSE vs ICP', 'heading_rmse', np.degrees(1), 'deg'),
                                    ('end point vs tape (as run)', 'end_tape', 100, 'cm')):
        print(f'\n--- {title} [{unit}] ---')
        print(f'{"bag":13s}' + ''.join(f'{m:>18s}' for m in METHODS))
        for bag, b in bags.items():
            print(f'{bag:13s}' + ''.join(f'{scale * getattr(b["res"][m], key):18.2f}' for m in METHODS))
        allv = {m: np.array([getattr(b['res'][m], key) for b in bags.values()]) for m in METHODS}
        print(f'{"mean":13s}' + ''.join(f'{scale * allv[m].mean():18.2f}' for m in METHODS))

    # pooled over all recordings: overall RMSE, drift per metre, error vs distance
    print('\n--- pooled over all recordings ---')
    print(f'{"method":18s} {"RMSE [cm]":>10s} {"95% [cm]":>9s} {"max [cm]":>9s} {"heading RMSE [deg]":>19s}'
          f' {"end err / length":>17s}')
    curves = {}
    edges = np.arange(1.0, 13.5, 1.0)          # from 1 m: at the start every method is still at the true pose
    for m in METHODS:
        e = np.concatenate([b['res'][m].pos_err for b in bags.values()])
        h = np.concatenate([b['res'][m].err[:, 2] for b in bags.values()])
        d = np.concatenate([b['dist'] for b in bags.values()])
        drift = np.mean([b['res'][m].end_tape / b['length'] for b in bags.values()])
        print(f'{m:18s} {100 * np.sqrt(np.mean(e ** 2)):10.2f} {100 * np.percentile(e, 95):9.2f} {100 * e.max():9.2f}'
              f' {np.degrees(np.sqrt(np.mean(h ** 2))):19.2f} {100 * drift:16.2f}%')
        curves[m] = binned(d, e, edges)
    print('\n--- median position error [cm] by distance travelled (all recordings) ---')
    x = curves[METHODS[0]][0]
    print(f'{"distance":>9s}' + ''.join(f'{m:>18s}' for m in METHODS))
    for i, xm in enumerate(x):
        if np.isnan(curves['PF'][1][i]):
            continue
        print(f'{xm:8.1f}m' + ''.join(f'{100 * curves[m][1][i]:18.2f}' for m in METHODS))

    # EKF-SLAM vs PF: which is closer to ICP, scan by scan?
    ek = np.concatenate([b['res']['EKF-SLAM'].pos_err for b in bags.values()])
    pfe = np.concatenate([b['res']['PF'].pos_err for b in bags.values()])
    print(f'\nEKF-SLAM vs PF at the same ICP times: PF closer in {100 * np.mean(pfe < ek):.0f}% of the poses;'
          f' median |EKF - PF| difference {100 * np.median(np.abs(ek - pfe)):.2f} cm')

    # figures
    scans = reader.read_scans(ROOT / 'data_raw' / 'map_scan_start')
    r_med = np.nanmedian(np.where(scans.valid(), scans.ranges, np.nan), axis=0)
    walls = robot_to_world(scan_to_robot(r_med, scans.angles, np.isfinite(r_med)), rp.START_POSE)
    ref_corners = np.load(RES / 'step24' / 'reference_landmarks.npz')['xy']
    panels = [(f'{bag} ({bags[bag]["length"]:.1f} m)', bags[bag]['icp_xy'], bags[bag]['traj'], bags[bag]['lm'])
              for bag in ('square_3laps', 'free_drive')]
    plot_trajectories(panels, walls, ref_corners, OUT / 'fig_trajectories.png')
    plot_error_vs_distance(curves, OUT / 'fig_error_vs_distance.png')
    fd = bags['free_drive']
    plot_error_time(fd['t_ref'], {m: (fd['t_ref'], fd['res'][m].pos_err) for m in METHODS}, (fd['t_ref'], fd['band']),
                    OUT / 'fig_error_time_free_drive.png', 'free_drive: position error vs ICP')
    print(f'\nfigures saved in {OUT.relative_to(ROOT)}')


if __name__ == '__main__':
    main()
