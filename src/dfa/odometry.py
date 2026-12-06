"""Turn raw wheel and gyro signals into the motion inputs v and omega (ROS-agnostic)."""
import numpy as np

from . import robot_params as rp


class OdometryInputs:
    """Motion inputs sampled at the wheel_vels timestamps."""

    def __init__(self, log, wheel_radius=rp.WHEEL_RADIUS, wheel_base=rp.WHEEL_BASE):
        self.t = log.wheel_vels[:, 0]
        self.v_left = log.wheel_vels[:, 1] * wheel_radius     # rad/s -> m/s
        self.v_right = log.wheel_vels[:, 2] * wheel_radius
        self.v = (self.v_right + self.v_left) / 2.0
        self.omega_enc = (self.v_right - self.v_left) / wheel_base
        # gyro runs on its own clock: interpolate it onto the wheel timestamps
        self.omega_gyro = np.interp(self.t, log.imu[:, 0], log.imu[:, 1])
