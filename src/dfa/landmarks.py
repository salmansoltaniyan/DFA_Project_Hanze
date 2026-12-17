"""Corner landmarks from one 2D LiDAR scan (step 24). ROS-agnostic, numpy only.

A corner is a point where two straight walls meet at about 90 deg: the 4 inner corners of the arena,
a jog in a wall, or the outer corners of a box. It is a fixed point (L_x, L_y) that can be seen again
from many places, which is what EKF-SLAM needs as a landmark.

Pipeline for one scan (all in the LiDAR frame: origin = LiDAR, x = robot forward, y = left):
  1. deskew   : move every beam to the scan time stamp, correcting for the robot motion during the sweep
  2. segment  : cut the ordered points where two neighbours are further apart than an adaptive threshold
  3. split    : iterative end-point fit (split-and-merge) until every piece is straight within split_tol
  4. fit      : total-least-squares line per piece; keep pieces with >= min_points and >= min_length
  5. corners  : intersect two lines that are 90 +- angle_tol deg apart and whose ends are close to the
                intersection; keep it only if the LiDAR beam at that bearing really ends there and, when a
                line stops short of the corner, the beam to the middle of that gap ends there too
                (otherwise a box face extended to a wall behind it would give a false corner)
Output per corner: z = [range, bearing] from the LiDAR, the same quantity as h(x, L) in lidar_model.py.

The extractor never sees a map: EKF-SLAM gets only z. ReferenceLandmarks (a map built offline from all
recordings with ICP poses) is for evaluating the extractor, never an input of a filter.
"""
from dataclasses import dataclass

import numpy as np

from . import robot_params as rp
from .dead_reckoning import wrap_angle


@dataclass
class Line:
    centre: np.ndarray      # (2,) mean of the points
    direction: np.ndarray   # (2,) unit vector along the line
    end0: np.ndarray        # (2,) first end (points projected on the line)
    end1: np.ndarray        # (2,) last end
    n_points: int
    rms: float              # rms distance of the points from the line [m]

    @property
    def length(self):
        return float(np.hypot(*(self.end1 - self.end0)))

    def gap_to(self, p):
        """Distance from point p to the nearest end of the segment."""
        return min(np.hypot(*(p - self.end0)), np.hypot(*(p - self.end1)))

    def overlap(self, p):
        """How far p lies inside the segment along its direction (<= 0: p is beyond an end)."""
        t = (p - self.centre) @ self.direction
        t0, t1 = sorted(((self.end0 - self.centre) @ self.direction, (self.end1 - self.centre) @ self.direction))
        return min(t - t0, t1 - t)


@dataclass
class Corner:
    xy: np.ndarray          # (2,) position in the LiDAR frame [m]
    z: np.ndarray           # (2,) measurement [range m, bearing rad]
    angle_deg: float        # angle between the two lines (90 = perfect corner)
    convex: bool            # True = box corner pointing at the robot, False = inside (room) corner
    gap: float              # largest distance from the corner to the end of one of its lines [m]
    near_ends: np.ndarray   # (2, 2) the end of each line that is closest to the corner


class CornerExtractor:
    """Finds corners in one scan. All thresholds are in metres / degrees and were tuned in step 24."""

    def __init__(self, break_angle_deg=10.0, break_noise=0.01, split_tol=0.02, min_points=5,
                 min_length=0.10, max_rms=0.01, angle_tol_deg=25.0, max_gap=0.50, visibility_tol=0.10,
                 merge_dist=0.10, scan_period=rp.LIDAR_SCAN_PERIOD, sweep=rp.LIDAR_SWEEP,
                 lidar_offset=rp.LIDAR_OFFSET_X):
        self.break_angle = np.radians(break_angle_deg)
        self.break_noise = break_noise
        self.split_tol = split_tol
        self.min_points = min_points
        self.min_length = min_length
        self.max_rms = max_rms
        self.cos_max = np.cos(np.radians(90.0 - angle_tol_deg))   # |cos| of the angle must be below this
        self.max_gap = max_gap
        self.visibility_tol = visibility_tol
        self.merge_dist = merge_dist
        self.scan_period = scan_period
        self.sweep = sweep
        self.d = lidar_offset

    # ------------------------------------------------------------------ public
    def extract(self, ranges, angles, valid, omega=0.0, v=0.0):
        """Corners of one scan. omega [rad/s], v [m/s]: robot motion during the scan (0 = no deskew).
        Returns (list of Corner, list of Line, (N, 2) deskewed valid points)."""
        pts = self.deskew(ranges, angles, omega, v)[valid]
        r = ranges[valid]
        lines = []
        for seg in self.segments(pts, r, angles[1] - angles[0]):
            for piece in self.split(pts, seg):
                line = self.fit_line(pts[piece])
                if line is not None:
                    lines.append(line)
        corners = [c for c in self.corner_candidates(lines) if self.visible(c, ranges, angles, valid)]
        corners = [c for c in corners if self.gaps_are_walls(c, ranges, angles, valid)]
        return self.merge(corners), lines, pts

    # ------------------------------------------------------------------ 1. deskew
    def deskew(self, ranges, angles, omega, v):
        """Beam j is measured at stamp + dt_j, dt_j = sweep * (angle_j - angle_0) / 2pi * period
        (sweep = -1: dt_j <= 0, the beam at +180 deg first, the stamp at the end of the sweep).
        The LiDAR frame at the beam time is the frame at the stamp rotated by omega*dt_j and moved by
        (v*dt_j, d*omega*dt_j), so a point p measured by that beam is p_stamp = R(omega*dt_j) p + [v*dt_j, d*omega*dt_j]."""
        r = np.where(np.isfinite(ranges), ranges, 0.0)      # invalid beams are dropped later by `valid`
        x, y = r * np.cos(angles), r * np.sin(angles)
        if omega == 0.0 and v == 0.0:
            return np.column_stack([x, y])
        dt = self.sweep * (angles - angles[0]) / (2 * np.pi) * self.scan_period
        th = omega * dt
        c, s = np.cos(th), np.sin(th)
        return np.column_stack([c * x - s * y + v * dt, s * x + c * y + self.d * th])

    # ------------------------------------------------------------------ 2. segment
    def segments(self, pts, r, beam_step):
        """Index arrays of consecutive points without a jump. Adaptive threshold (Borges & Aldon):
        a wall seen at break_angle from the beam has neighbour spacing r*sin(step)/sin(angle - step)."""
        n = len(pts)
        if n < 2:
            return []
        limit = r * np.sin(beam_step) / np.sin(self.break_angle - beam_step) + self.break_noise
        gap = np.hypot(*np.diff(pts, axis=0).T)
        segs = np.split(np.arange(n), np.where(gap > limit[:-1])[0] + 1)
        # the scan is a full circle: join the last and the first segment if they touch
        if len(segs) > 1 and np.hypot(*(pts[0] - pts[-1])) < limit[-1]:
            segs[0] = np.concatenate([segs[-1], segs[0]])
            segs.pop()
        return segs

    # ------------------------------------------------------------------ 3. split
    def split(self, pts, idx):
        """Iterative end-point fit: split at the point furthest from the chord until all are straight."""
        if len(idx) < 3:
            return [idx]
        p = pts[idx]
        a, b = p[0], p[-1]
        d = b - a
        dist = np.abs(d[0] * (p[:, 1] - a[1]) - d[1] * (p[:, 0] - a[0])) / max(np.hypot(*d), 1e-9)
        i = int(np.argmax(dist))
        if dist[i] > self.split_tol and 0 < i < len(idx) - 1:
            return self.split(pts, idx[:i + 1]) + self.split(pts, idx[i:])
        return [idx]

    # ------------------------------------------------------------------ 4. fit
    def fit_line(self, p):
        """Total least squares: the line through the mean along the main principal direction."""
        if len(p) < self.min_points:
            return None
        c = p.mean(axis=0)
        _, sv, vt = np.linalg.svd(p - c, full_matrices=False)
        u = vt[0]
        t = (p - c) @ u
        line = Line(c, u, c + t.min() * u, c + t.max() * u, len(p), float(sv[1] / np.sqrt(len(p))))
        if line.length < self.min_length or line.rms > self.max_rms:
            return None
        return line

    # ------------------------------------------------------------------ 5. corners
    def corner_candidates(self, lines):
        out = []
        for i in range(len(lines)):
            for j in range(i + 1, len(lines)):
                a, b = lines[i], lines[j]
                cos_ab = abs(a.direction @ b.direction)
                if cos_ab > self.cos_max:
                    continue
                s, _ = np.linalg.solve(np.column_stack([a.direction, -b.direction]), b.centre - a.centre)
                x = a.centre + s * a.direction
                gap = max(a.gap_to(x), b.gap_to(x))
                # the corner must be near an end of both lines, not in the middle of one of them
                if gap > self.max_gap or a.overlap(x) > 0.05 or b.overlap(x) > 0.05:
                    continue
                near = np.array([min((a.end0, a.end1), key=lambda e: np.hypot(*(x - e))),
                                 min((b.end0, b.end1), key=lambda e: np.hypot(*(x - e)))])
                out.append(Corner(x, np.array([np.hypot(*x), np.arctan2(x[1], x[0])]),
                                  float(np.degrees(np.arccos(cos_ab))), self._is_convex(x, a, b), gap, near))
        return out

    @staticmethod
    def _is_convex(x, a, b):
        """Bisector of the two walls (from the corner toward their far ends): pointing back at the LiDAR
        means an inside (room) corner, pointing away means a box corner."""
        bis = np.zeros(2)
        for line in (a, b):
            far = line.end0 if np.hypot(*(x - line.end0)) > np.hypot(*(x - line.end1)) else line.end1
            bis += (far - x) / np.hypot(*(far - x))
        return bool(bis @ (-x) < 0)

    def beam_ends_at(self, p, ranges, angles, valid):
        """True if one of the 5 beams around the bearing of point p ends within visibility_tol of p."""
        k = int(np.argmin(np.abs(wrap_angle(angles - np.arctan2(p[1], p[0])))))
        nb = np.arange(k - 2, k + 3) % len(angles)
        r = ranges[nb][valid[nb]]
        return r.size > 0 and np.min(np.abs(r - np.hypot(*p))) < self.visibility_tol

    def visible(self, corner, ranges, angles, valid):
        """The beams around the corner bearing must end close to the corner. A shorter beam means the
        corner is hidden behind something, a longer one that there is no corner (two lines that only
        meet in empty space)."""
        return self.beam_ends_at(corner.xy, ranges, angles, valid)

    def gaps_are_walls(self, corner, ranges, angles, valid):
        """If a line stops before the corner (sparse points on a wall seen at a grazing angle), the beam to
        the middle of that gap must end there too: then the wall continues to the corner. If it passes
        through the gap, the line really ends there (e.g. a box face) and the corner is not real."""
        for end in corner.near_ends:
            if np.hypot(*(corner.xy - end)) > 0.10:
                if not self.beam_ends_at(0.5 * (corner.xy + end), ranges, angles, valid):
                    return False
        return True

    def merge(self, corners):
        """Two line pairs can give the same corner: keep the one with the smallest gap."""
        out = []
        for c in sorted(corners, key=lambda c: c.gap):
            if all(np.hypot(*(c.xy - o.xy)) > self.merge_dist for o in out):
                out.append(c)
        return out


def corner_covariance(r, sigma_c):
    """R for one corner z = [range, bearing] at range r. The corner position error is about the same in
    every direction (sigma_c metres, step 24), so the bearing error is sigma_c / r radians."""
    return np.diag([sigma_c ** 2, (sigma_c / r) ** 2])


def corners_to_world(corners, pose):
    """(K, 2) world positions of corners seen from robot pose [x, y, theta]: L = s + R(theta) xy."""
    if not corners:
        return np.zeros((0, 2))
    s = rp.lidar_position(pose)
    c, si = np.cos(pose[2]), np.sin(pose[2])
    xy = np.array([k.xy for k in corners])
    return np.column_stack([s[0] + c * xy[:, 0] - si * xy[:, 1], s[1] + si * xy[:, 0] + c * xy[:, 1]])


class ReferenceLandmarks:
    """Evaluation only: landmark positions found by clustering many world-frame detections
    (corners placed with ICP poses). NOT an input of EKF-SLAM, which must build its own map."""

    def __init__(self, radius=0.15, min_count=20):
        self.radius = radius
        self.min_count = min_count
        self.xy = np.zeros((0, 2))
        self.count = np.zeros(0, int)
        self.convex = np.zeros(0, bool)
        self.spread = np.zeros((0, 2))

    def build(self, world, convex):
        """Greedy clustering: take the first unused detection, average its neighbours within radius,
        re-collect around that mean, repeat. Clusters with fewer than min_count detections are dropped."""
        left = np.ones(len(world), bool)
        found = []
        while left.any():
            i = np.flatnonzero(left)[0]
            m = left & (np.hypot(*(world - world[i]).T) < self.radius)
            c = world[m].mean(axis=0)
            m = left & (np.hypot(*(world - c).T) < self.radius)
            left &= ~m
            if m.sum() >= self.min_count:
                found.append((world[m].mean(axis=0), int(m.sum()), convex[m].mean() > 0.5, world[m].std(axis=0)))
        found.sort(key=lambda f: -f[1])
        self.xy = np.array([f[0] for f in found])
        self.count = np.array([f[1] for f in found])
        self.convex = np.array([f[2] for f in found])
        self.spread = np.array([f[3] for f in found])
        return self

    def nearest(self, world, gate):
        """Index of the nearest landmark for every world point, -1 if none within gate [m]."""
        if len(world) == 0:
            return np.zeros(0, int)
        d = np.hypot(world[:, None, 0] - self.xy[None, :, 0], world[:, None, 1] - self.xy[None, :, 1])
        idx = d.argmin(axis=1)
        idx[d[np.arange(len(world)), idx] > gate] = -1
        return idx
