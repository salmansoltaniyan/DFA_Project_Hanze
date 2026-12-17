"""Step 26: particle filter (Monte Carlo localisation) on the known slam_toolbox map.

1. load the map, register it to the arena frame with the start scan (offline, once)
2. track every recording from the tape start pose (3 random seeds), compare with ICP, the tape measure,
   EKF-SLAM (step 25), dead reckoning and /odom
3. global localisation: no start pose, particles spread over the whole free space
4. walls only: boxes removed from the map (they may be moved before the demo)
5. sensitivity of the settings, run time
The PF works in the arena frame of the map, so its poses are absolute and are compared with ICP directly
(EKF-SLAM, DR and /odom start at the tape pose and are moved to the true start as in step 25).

Needs results/step23 (ICP) and results/step25 (EKF-SLAM).  Run from the repo root:  python src/step26_particle_filter.py
"""
import time
from pathlib import Path

import numpy as np

from dfa import noise_params as npar
from dfa import robot_params as rp
from dfa.bag_reader import BagReader
from dfa.dead_reckoning import DeadReckoning, wrap_angle
from dfa.frames import odom_to_arena
from dfa.landmarks import CornerExtractor
from dfa.lidar_model import robot_to_world, scan_to_robot
from dfa.occupancy_map import OccupancyMap, apply_se2, se2
from dfa.odometry import OdometryInputs
from dfa.particle_filter import ParticleFilter, run_particle_filter
from dfa.pf_plots import plot_global_localisation, plot_map_registration, plot_pf_vs_ekf
from dfa.scan_matching import ScanMatcher

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results' / 'step26'
TAPE_END_LIDAR = {'straight_1': (1.49, 2.15), 'straight_2': (1.445, 2.16), 'straight_3': (1.42, 2.22),
                  'square_1lap': (0.355, 2.26), 'square_3laps': (0.35, 2.19), 'free_drive': (0.41, 2.16)}
BOXES = ((0.55, 1.15, 3.85, 4.25), (2.35, 2.70, 1.45, 2.10))   # arena-frame rectangles around box 1 and box 2

# Settings (chosen in step 26, see the sensitivity table):
PF = dict(n_particles=500,
          sigma_v=10 * npar.SIGMA_V,          # measured per-sample noise x 10: the real wheel/gyro error is slow
          sigma_omega=10 * npar.SIGMA_GYRO,   # (slip, scale) and is not covered by the white per-sample noise
          sigma_hit=0.10,                     # m: map cell 2.5 cm, wall thickness and map error, beam correlation
          beam_step=8,                        # 90 of the 720 beams
          temper=10.0,                        # log-likelihood / 10: neighbouring beams are not independent
          roughen=(0.01, np.radians(0.5)))    # jitter after resampling
INIT_STD = (0.05, 0.05, np.radians(3.0))      # robot placed by eye on the tape mark
N_GLOBAL = 5000
SEEDS = (0, 1, 2)


def load(reader, extractor, bag):
    log = reader.read(ROOT / 'data_raw' / bag)
    scans = reader.read_scans(ROOT / 'data_raw' / bag, t0=log.t0)
    inp = OdometryInputs(log, wheel_radius=rp.WHEEL_RADIUS_CAL)
    keep = (scans.t >= inp.t[0]) & (scans.t <= inp.t[-1])
    st, ranges, valid = scans.t[keep], scans.ranges[keep], scans.valid()[keep]
    om, v = np.interp(st, inp.t, inp.omega_gyro), np.interp(st, inp.t, inp.v)
    pts = [extractor.deskew(ranges[k], scans.angles, om[k], v[k])[valid[k]] for k in range(len(st))]
    return dict(log=log, inp=inp, st=st, pts=pts, icp=np.load(ROOT / 'results' / 'step23' / f'icp_{bag}.npz'))


def run_pf(occ, d, seed=0, init='gaussian', t_max=None, on_scan=None, **over):
    cfg = {**PF, **over}
    pf = ParticleFilter(occ, seed=seed, **cfg)
    if init == 'gaussian':
        pf.init_gaussian(rp.START_POSE, INIT_STD)
    else:
        pf.init_uniform()
    ks = np.arange(len(d['st'])) if t_max is None else np.flatnonzero(d['st'] < t_max)
    t0 = time.perf_counter()
    out = run_particle_filter(pf, d['inp'].t, d['inp'].v, d['inp'].omega_gyro, d['st'][ks], [d['pts'][k] for k in ks],
                              on_scan=on_scan)
    out['ms'] = 1000 * (time.perf_counter() - t0) / len(ks)
    return pf, out


def err_vs_icp(out, icp):
    k = np.searchsorted(out['t'], icp['t']).clip(0, len(out['t']) - 1)
    ok = np.abs(out['t'][k] - icp['t']) < 1e-3
    e = out['pose'][k[ok]] - icp['pose_icp'][ok]
    e[:, 2] = wrap_angle(e[:, 2])
    return icp['t'][ok], e, k[ok]


def rmse(e):
    return float(np.sqrt(np.mean(e[:, 0] ** 2 + e[:, 1] ** 2)))


def transform(A, poses):
    out = np.array(poses, dtype=float, copy=True)
    out[:, :2] = apply_se2(A, poses[:, :2])
    out[:, 2] = wrap_angle(poses[:, 2] + np.arctan2(A[1, 0], A[0, 0]))
    return out


def interp_poses(t_new, t, poses):
    th = np.unwrap(poses[:, 2])
    return np.column_stack([np.interp(t_new, t, poses[:, 0]), np.interp(t_new, t, poses[:, 1]),
                            wrap_angle(np.interp(t_new, t, th))])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    reader, extractor = BagReader(), CornerExtractor()

    # 1. map + registration
    occ = OccupancyMap.load(ROOT / 'maps' / 'arena_map.yaml')
    scans = reader.read_scans(ROOT / 'data_raw' / 'map_scan_start')
    r_med = np.nanmedian(np.where(scans.valid(), scans.ranges, np.nan), axis=0)
    start_cloud = robot_to_world(scan_to_robot(r_med, scans.angles, np.isfinite(r_med)), rp.START_POSE)
    pose, inlier, rms, coarse = occ.register(start_cloud, ScanMatcher)
    print('--- map registration (arena frame -> slam_toolbox map frame) ---')
    print(f'arena origin in the map frame: x {pose[0]:.3f} m, y {pose[1]:.3f} m, rotation {np.degrees(pose[2]):.2f} deg;'
          f' ICP inliers {100 * inlier:.0f}%, rms {1000 * rms:.1f} mm')
    print(f'map: {occ.occupied.shape[1]} x {occ.occupied.shape[0]} cells of {occ.res * 100:.1f} cm,'
          f' {occ.occupied.sum()} occupied, {occ.free.sum()} free')
    plot_map_registration(occ.occupied_points('arena'), start_cloud, rp.START_LIDAR_XY, OUT / 'map_registration.png',
                          f'slam_toolbox map in the arena frame (rotation {np.degrees(pose[2]):.1f} deg, rms {1000 * rms:.0f} mm)')
    np.savez(OUT / 'map_transform.npz', pose_arena_in_map=pose)

    data = {bag: load(reader, extractor, bag) for bag in TAPE_END_LIDAR}

    # 2. tracking
    print(f'\n--- tracking from the tape start pose: position RMSE vs ICP [cm] (PF: mean +- sd over {len(SEEDS)} seeds) ---')
    print(f'{"bag":13s} {"PF":>13s} {"EKF-SLAM":>9s} {"DR":>6s} {"odom":>6s} | {"PF max":>6s} {"PF head.":>8s}'
          f' {"in 2sigma":>9s} | {"end vs tape: PF":>15s} {"EKF":>5s} {"DR":>5s} {"odom":>5s}')
    summary = {}
    for bag, d in data.items():
        icp, inp, log = d['icp'], d['inp'], d['log']
        res = []
        for seed in SEEDS:
            pf, out = run_pf(occ, d, seed)
            t, e, k = err_vs_icp(out, icp)
            res.append((rmse(e), out, t, e, k))
        r = np.array([x[0] for x in res])
        _, out, t, e, k = res[0]
        sd = np.sqrt(out['cov'][k, 0, 0] + out['cov'][k, 1, 1])
        inside = np.mean(np.hypot(*e[:, :2].T) < 2 * np.sqrt(sd ** 2 + 0.01 ** 2))   # +1 cm ICP error
        A = se2(icp['pose_icp'][0]) @ np.linalg.inv(se2(rp.START_POSE))
        ekf = np.load(ROOT / 'results' / 'step25' / f'ekf_{bag}.npz')
        ekf_pose = transform(ekf['align'], ekf['pose'])
        kk = np.searchsorted(ekf['t'], icp['t']).clip(0, len(ekf['t']) - 1)
        e_ekf = ekf_pose[kk] - icp['pose_icp']
        dr = DeadReckoning(rp.START_POSE).run(inp.t, inp.v, inp.omega_gyro)
        e_dr = transform(A, interp_poses(icp['t'], inp.t, dr)) - icp['pose_icp']
        odom = odom_to_arena(log.odom, rp.START_POSE)
        e_od = transform(A, interp_poses(icp['t'], log.odom[:, 0], odom)) - icp['pose_icp']
        tape = np.array(TAPE_END_LIDAR[bag])
        end = lambda p: 100 * np.linalg.norm(rp.lidar_position(p) - tape)
        s = summary[bag] = dict(
            pf=r, ekf=rmse(e_ekf), dr=rmse(e_dr), odom=rmse(e_od), max=float(np.hypot(*e[:, :2].T).max()),
            head=float(np.degrees(np.sqrt(np.mean(e[:, 2] ** 2)))), inside=float(inside),
            end_pf=end(out['pose'][-1]), end_ekf=end(ekf['traj'][-1]), end_dr=end(dr[-1]), end_odom=end(odom[-1]),
            ms=float(np.mean([x[1]['ms'] for x in res])), neff=float(np.median(out['neff'])))
        print(f'{bag:13s} {100 * r.mean():6.2f} +-{100 * r.std():4.2f} {100 * s["ekf"]:9.2f} {100 * s["dr"]:6.2f}'
              f' {100 * s["odom"]:6.2f} | {100 * s["max"]:6.2f} {s["head"]:7.2f}d {100 * inside:8.0f}% |'
              f' {s["end_pf"]:15.1f} {s["end_ekf"]:5.1f} {s["end_dr"]:5.1f} {s["end_odom"]:5.1f}')
        np.savez(OUT / f'pf_{bag}.npz', t=out['t'], pose=out['pose'], cov=out['cov'], neff=out['neff'])
        if bag == 'free_drive':
            te = icp['t']
            plot_pf_vs_ekf(t, np.hypot(*e[:, :2].T), sd, te, np.hypot(*e_ekf[:, :2].T), te, np.hypot(*e_dr[:, :2].T),
                           OUT / 'error_free_drive.png', 'free_drive: particle filter vs EKF-SLAM vs dead reckoning')
    print(f'run time: {np.mean([s["ms"] for s in summary.values()]):.1f} ms per scan with {PF["n_particles"]} particles;'
          f' median N_eff {np.median([s["neff"] for s in summary.values()]):.0f}')

    # 3. global localisation
    print(f'\n--- global localisation: {N_GLOBAL} particles spread over the free space, any heading; first 40 s ---')
    print(f'{"bag":13s} {"seed":>4s} {"first < 5 cm":>12s} {"stays < 5 cm from":>18s} {"time > 5 cm after first":>24s} {"last error":>13s}')
    snaps, glob = [], []
    for bag in ('straight_2', 'square_1lap', 'free_drive'):
        d = data[bag]
        for seed in range(4):
            keep = {}

            def grab(k, pf, keep=keep):
                if bag == 'square_1lap' and seed == 0 and k in (0, 2, 6, 15):
                    keep[k] = (pf.particles.copy(), pf.estimate()[0])

            pf, out = run_pf(occ, d, seed, init='uniform', t_max=40.0, on_scan=grab, n_particles=N_GLOBAL)
            t_e, e3, _ = err_vs_icp(out, d['icp'])             # only at ICP times (no interpolation through arcs)
            e = np.hypot(*e3[:, :2].T)
            good = e < 0.05
            first = t_e[np.argmax(good)] if good.any() else np.inf
            bad = np.flatnonzero(~good)
            stays = t_e[0] if not len(bad) else (t_e[bad[-1] + 1] if bad[-1] + 1 < len(e) else np.inf)
            frac = np.mean(~good[np.argmax(good):]) if good.any() else 1.0
            print(f'{bag:13s} {seed:4d} {first:11.1f}s {stays:17.1f}s {100 * frac:23.1f}% {100 * e[-1]:12.1f}cm')
            glob.append((bag, seed, first, stays, frac, e[-1]))
            if keep:
                tr = np.column_stack([np.interp(out['t'], d['icp']['t'], d['icp']['pose_icp'][:, i]) for i in range(3)])
                snaps = [(f'scan {k + 1}, t = {out["t"][k]:.1f} s', keep[k][0], keep[k][1]) for k in sorted(keep)]
                snap_truth = [tr[k] for k in sorted(keep)]
    plot_global_localisation(occ.occupied_points('arena'), snaps, snap_truth, OUT / 'global_localisation.png')

    # 4. walls only
    walls = OccupancyMap.load(ROOT / 'maps' / 'arena_map.yaml')
    walls.set_transform(pose)
    removed = sum(walls.remove_cells(b) for b in BOXES)
    print(f'\n--- walls only: {removed} box cells removed from the map; position RMSE vs ICP [cm] ---')
    for bag, d in data.items():
        _, out = run_pf(walls, d, 0)
        _, e, _ = err_vs_icp(out, d['icp'])
        print(f'{bag:13s} full map {100 * summary[bag]["pf"][0]:5.2f}   walls only {100 * rmse(e):5.2f}'
              f'   (max {100 * np.hypot(*e[:, :2].T).max():.2f}, heading {np.degrees(np.sqrt(np.mean(e[:, 2] ** 2))):.2f} deg)')

    # 5. sensitivity
    print('\n--- sensitivity (seed 0, mean over the 6 recordings) ---')
    print(f'{"variant":44s} {"pos RMSE":>9s} {"worst":>6s} {"heading":>8s} {"cloud sd":>9s} {"ms/scan":>8s}')
    variants = [('chosen settings', {}),
                ('100 particles', dict(n_particles=100)), ('2000 particles', dict(n_particles=2000)),
                ('motion noise x1 (measured)', dict(sigma_v=npar.SIGMA_V, sigma_omega=npar.SIGMA_GYRO)),
                ('motion noise x3', dict(sigma_v=3 * npar.SIGMA_V, sigma_omega=3 * npar.SIGMA_GYRO)),
                ('sigma_hit 5 cm', dict(sigma_hit=0.05)), ('sigma_hit 20 cm', dict(sigma_hit=0.20)),
                ('no tempering (temper 1)', dict(temper=1.0)), ('no roughening', dict(roughen=(0.0, 0.0))),
                ('every 4th beam (180 beams)', dict(beam_step=4)), ('every 16th beam (45 beams)', dict(beam_step=16))]
    for name, over in variants:
        r_, h_, s_, w_, m_ = [], [], [], [], []
        for d in data.values():
            _, out = run_pf(occ, d, 0, **over)
            _, e, k = err_vs_icp(out, d['icp'])
            r_.append(rmse(e)), h_.append(np.degrees(np.sqrt(np.mean(e[:, 2] ** 2))))
            s_.append(np.median(np.sqrt(out['cov'][:, 0, 0] + out['cov'][:, 1, 1]))), m_.append(out['ms'])
        print(f'{name:44s} {100 * np.mean(r_):8.2f}cm {100 * np.max(r_):5.2f} {np.mean(h_):7.2f}d'
              f' {100 * np.mean(s_):8.2f}cm {np.mean(m_):8.1f}')
    print(f'results and figures saved in {OUT.relative_to(ROOT)}')


if __name__ == '__main__':
    main()
