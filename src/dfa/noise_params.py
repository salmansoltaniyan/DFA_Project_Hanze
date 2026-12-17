"""Sensor noise values measured in step 21 (src/step21_sensor_noise.py, 5 motion bags + static_60s).

All sigmas are per sample (wheel/IMU ~31 Hz, dt ~ 0.032 s). Notation follows the course (Labbe):
  M = diag(sigma_v^2, sigma_omega^2)  noise of the control inputs (v, omega)  -> Q = V M V^T  (EKF)
  R                                   noise of a measurement z
"""
import numpy as np

# --- motion inputs (high-pass residuals in steady straight driving) ---
SIGMA_V = 0.0064            # m/s    forward speed from the wheels
SIGMA_OMEGA_ENC = 0.053     # rad/s  turn rate from the wheels (about 5x worse than the gyro)
SIGMA_GYRO = 0.010          # rad/s  gyro z while moving (at rest the firmware outputs ~0, so not usable)
SIGMA_ALPHA = 0.31          # rad/s^2 std of angular acceleration d(omega)/dt during motion

# --- systematic errors (not noise: these are offsets / scale factors) ---
GYRO_MEAN_STRAIGHT = -0.0029   # rad/s  gyro mean while the wheels say 'straight' (step 23 LiDAR/ICP: a real slight curve, NOT gyro bias)
DISTANCE_RATIO = 1.016         # wheel distance / tape distance (3 straight runs, std 0.004)

# --- LiDAR (robot static, 736 scans) ---
SIGMA_RANGE = 0.002            # m    robust (MAD) std of a single beam; grows with distance and grazing angle
BEAM_SPACING = np.radians(0.4993)
SIGMA_BEARING_QUANT = BEAM_SPACING / np.sqrt(12)   # rad  bearing quantisation of a single beam (~0.14 deg)

M_CONTROL = np.diag([SIGMA_V ** 2, SIGMA_GYRO ** 2])   # control-space noise for EKF / PF with gyro heading

# --- corner landmarks (step 24: 15 491 detections in 6 recordings vs ICP reference poses) ---
SIGMA_CORNER = 0.017           # m    position error of an extracted corner, about the same in every direction
                               #      -> R(r) = diag(SIGMA_CORNER^2, (SIGMA_CORNER / r)^2)  (landmarks.corner_covariance)
