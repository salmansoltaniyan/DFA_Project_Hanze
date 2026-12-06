"""Step 21: quantify sensor noise (the numbers behind Q, M and R) from the recorded bags.

Run from the repo root:  python src/step21_sensor_noise.py
"""
import json
from pathlib import Path

import numpy as np

from dfa.bag_reader import BagReader
from dfa.noise_analysis import NoiseStat, SensorNoiseAnalyzer, distance_scale, robust_std
from dfa.noise_plots import plot_lidar_noise, plot_residual_histograms, plot_static_gyro, plot_straight_zoom
from dfa.odometry import OdometryInputs

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results' / 'step21'
MOTION_BAGS = ['square_1lap', 'square_3laps', 'straight_1', 'straight_2', 'straight_3']
TAPE_FORWARD = {'straight_1': 1.09, 'straight_2': 1.045, 'straight_3': 1.02}   # m, docs/lab_measurements.md


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    reader, an = BagReader(), SensorNoiseAnalyzer()
    params = {}

    # 1. gyro while standing still
    static = reader.read(ROOT / 'data_raw' / 'static_60s')
    g = an.static_gyro(static)
    s = NoiseStat.of('static gyro (static_60s)', 'rad/s', g)
    print('--- 1. gyro at rest ---\n' + s.row())
    plot_static_gyro(static.imu[:, 0], g, OUT / 'static_gyro.png')
    params['gyro_static_std'] = s.std

    # 2. wheels and gyro while moving (steady straight segments and steady turns)
    print('\n--- 2. noise while moving (residual = signal - 0.5 s moving average) ---')
    alphas, dts = [], []
    for bag in MOTION_BAGS:
        inputs = OdometryInputs(reader.read(ROOT / 'data_raw' / bag))
        straight, _ = an.add_motion_recording(inputs)
        alphas.append(an.angular_acceleration(inputs))
        dts.append(np.diff(inputs.t))
        if bag == 'square_1lap':
            plot_straight_zoom(inputs, straight, OUT / 'straight_zoom.png', bag)
    stats = {}
    for key, unit in [('straight/v', 'm/s'), ('straight/omega_enc', 'rad/s'), ('straight/omega_gyro', 'rad/s'),
                      ('turn/v', 'm/s'), ('turn/omega_enc', 'rad/s'), ('turn/omega_gyro', 'rad/s')]:
        stats[key] = NoiseStat.of(key, unit, an.stat(key))
        print(stats[key].row())
    print('\nsegment means (raw values, not residuals):')
    for key in ('straight/omega_enc', 'straight/omega_gyro', 'turn/omega_enc', 'turn/omega_gyro'):
        print(f'  {key:22s} mean = {an.stat(key, "raw").mean():+.5f} rad/s')
    plot_residual_histograms([('v (straight)', an.stat('straight/v'), 'm/s'),
                              ('omega_enc (straight)', an.stat('straight/omega_enc'), 'rad/s'),
                              ('omega_gyro (straight)', an.stat('straight/omega_gyro'), 'rad/s')],
                             OUT / 'motion_noise_hist.png', 'Noise while driving straight (5 bags pooled)')

    alpha = np.concatenate(alphas)
    dt = np.concatenate(dts)
    print(f'\nangular acceleration during motion: std = {alpha.std():.3f} rad/s^2, 99th pct |alpha| = '
          f'{np.percentile(np.abs(alpha), 99):.3f}')
    print(f'time step dt: median = {np.median(dt):.4f} s, std = {dt.std():.4f} s, max = {dt.max():.3f} s')

    params.update(sigma_v=stats['straight/v'].std,
                  sigma_omega_enc=stats['straight/omega_enc'].std,
                  sigma_gyro=stats['straight/omega_gyro'].std,
                  gyro_mean_straight=float(an.stat('straight/omega_gyro', 'raw').mean()),
                  sigma_alpha=float(alpha.std()),
                  dt=float(np.median(dt)))

    # 3. distance scale (wheels vs tape measure)
    print('\n--- 3. distance: wheels vs tape measure ---')
    ratios = []
    for bag, tape in TAPE_FORWARD.items():
        d, ratio = distance_scale(OdometryInputs(reader.read(ROOT / 'data_raw' / bag)), tape)
        ratios.append(ratio)
        print(f'  {bag}: wheels {d:.3f} m, tape {tape:.3f} m, ratio {ratio:.3f}')
    params.update(distance_ratio_mean=float(np.mean(ratios)), distance_ratio_std=float(np.std(ratios, ddof=1)))
    print(f'  mean ratio {np.mean(ratios):.3f}, std {np.std(ratios, ddof=1):.3f}')

    # 4. LiDAR range noise while static
    print('\n--- 4. LiDAR range noise (static_60s) ---')
    scans = reader.read_scans(ROOT / 'data_raw' / 'static_60s')
    mean, std, good, res = an.lidar_static(scans)
    print(f'  {scans.ranges.shape[0]} scans x {scans.ranges.shape[1]} beams, beams used: {good.sum()}')
    print(f'  per-beam std [mm]: median {1000 * np.median(std[good]):.2f}, 90th pct {1000 * np.percentile(std[good], 90):.2f}')
    print(f'  pooled residuals: std {1000 * res.std():.2f} mm, robust std {1000 * robust_std(res):.2f} mm, '
          f'|r| > 15 mm: {100 * np.mean(np.abs(res) > 0.015):.2f} %')
    inc = np.diff(scans.angles).mean()
    print(f'  beam spacing {np.degrees(inc):.4f} deg -> bearing quantisation std = inc/sqrt(12) = {np.degrees(inc) / np.sqrt(12):.4f} deg')
    plot_lidar_noise(scans.angles, mean, std, good, res, OUT / 'lidar_noise.png')
    params.update(sigma_range=float(robust_std(res)), sigma_range_std=float(res.std()),
                  beam_spacing=float(inc), sigma_bearing_quant=float(inc / np.sqrt(12)))

    (OUT / 'noise_params.json').write_text(json.dumps(params, indent=2))
    print(f'\nsaved {OUT.relative_to(ROOT)}/noise_params.json and figures')


if __name__ == '__main__':
    main()
