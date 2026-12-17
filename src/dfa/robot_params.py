"""Fixed robot and arena constants (measured in the lab, see docs/lab_measurements.md)."""
import numpy as np

WHEEL_RADIUS = 0.036       # m   (wheel_vels are in rad/s -> multiply by this to get m/s)
WHEEL_RADIUS_CAL = WHEEL_RADIUS / 1.016   # m   calibrated in step 21 (wheels over-count distance by 1.6 %)
WHEEL_BASE = 0.233        # m   distance between the wheels (tf_static: wheels at y = +-0.1165)
LIDAR_OFFSET_X = -0.035    # m   LiDAR is 3.5 cm behind the robot centre
LIDAR_SCAN_PERIOD = 0.123  # s   one full sweep (median time between scan stamps, step 24)
LIDAR_SWEEP = -1           # beam at +180 deg is measured first and the stamp is at the end of the sweep:
                           # beam j is measured at stamp + LIDAR_SWEEP * (angle_j - angle_0) / 2pi * period
                           # (found in step 24 from the bearing bias of corners while turning)

# Start pose in the arena frame (origin = bottom-left inner corner, x along bottom wall)
START_LIDAR_XY = np.array([0.40, 2.19])
START_THETA = 0.0
START_POSE = np.array([START_LIDAR_XY[0] - LIDAR_OFFSET_X, START_LIDAR_XY[1], START_THETA])  # robot centre


def lidar_position(pose):
    """LiDAR (x, y) for robot-centre pose(s) [x, y, theta] (works on arrays of shape (N, 3))."""
    pose = np.atleast_2d(pose)
    x = pose[:, 0] + LIDAR_OFFSET_X * np.cos(pose[:, 2])
    y = pose[:, 1] + LIDAR_OFFSET_X * np.sin(pose[:, 2])
    return np.column_stack([x, y]).squeeze()
