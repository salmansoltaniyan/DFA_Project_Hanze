"""Fixed robot and arena constants (measured in the lab, see docs/lab_measurements.md)."""
import numpy as np

WHEEL_RADIUS = 0.036       # m   (wheel_vels are in rad/s -> multiply by this to get m/s)
WHEEL_RADIUS_CAL = WHEEL_RADIUS / 1.016   # m   calibrated in step 21 (wheels over-count distance by 1.6 %)
WHEEL_BASE = 0.233        # m   distance between the wheels (tf_static: wheels at y = +-0.1165)
LIDAR_OFFSET_X = -0.035    # m   LiDAR is 3.5 cm behind the robot centre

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
