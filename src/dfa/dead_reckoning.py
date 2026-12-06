"""Dead reckoning: integrate (v, omega) into a pose [x, y, theta]. ROS-agnostic."""
import numpy as np


def wrap_angle(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class DeadReckoning:
    """Unicycle model:  theta += w*dt,  x += v*cos(theta)*dt,  y += v*sin(theta)*dt."""

    def __init__(self, initial_pose):
        self.pose = np.asarray(initial_pose, dtype=float).copy()

    def step(self, v, omega, dt):
        x, y, th = self.pose
        x += v * np.cos(th) * dt
        y += v * np.sin(th) * dt
        th = wrap_angle(th + omega * dt)
        self.pose = np.array([x, y, th])
        return self.pose

    def run_with_heading(self, t, v, theta):
        """Integrate position using a heading that was estimated elsewhere (e.g. a Kalman filter)."""
        poses = np.empty((len(t), 3))
        poses[0] = self.pose
        x, y = self.pose[:2]
        for k in range(1, len(t)):
            dt = t[k] - t[k - 1]
            x += v[k - 1] * np.cos(theta[k - 1]) * dt
            y += v[k - 1] * np.sin(theta[k - 1]) * dt
            poses[k] = (x, y, theta[k])
        self.pose = poses[-1].copy()
        return poses

    def run(self, t, v, omega):
        """Integrate a whole recording. Returns poses of shape (N, 3), one per timestamp."""
        poses = np.empty((len(t), 3))
        poses[0] = self.pose
        for k in range(1, len(t)):
            dt = t[k] - t[k - 1]
            poses[k] = self.step(v[k - 1], omega[k - 1], dt)
        return poses
