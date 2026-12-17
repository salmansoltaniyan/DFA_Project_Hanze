"""Known occupancy-grid map (built once with slam_toolbox, allowed ONLY for the particle filter). ROS-agnostic.

The map is a ROS map_server image (pgm + yaml): 0 = occupied, 254 = free, 205 = unknown; row 0 is the top row.
Its frame is the odom frame of the robot when slam_toolbox started, so it is rotated and shifted relative to our
arena frame. `register` finds the rigid transform arena -> map once, offline, from the start scan.

Likelihood field (Thrun, Probabilistic Robotics ch. 6.4): for every cell the distance to the nearest occupied cell.
A LiDAR end point that falls on a wall has distance ~0; the particle filter turns this distance into a weight.
"""
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

from .dead_reckoning import wrap_angle


def se2(p):
    c, s = np.cos(p[2]), np.sin(p[2])
    return np.array([[c, -s, p[0]], [s, c, p[1]], [0.0, 0.0, 1.0]])


def apply_se2(T, xy):
    return xy @ T[:2, :2].T + T[:2, 2]


class OccupancyMap:

    def __init__(self, occupied, free, resolution, origin_xy, max_dist=1.0):
        self.occupied = occupied              # (H, W) bool, row 0 = lowest y (flipped from the image)
        self.free = free
        self.res = resolution
        self.origin = np.asarray(origin_xy, dtype=float)   # map-frame (x, y) of the centre... corner of cell (0, 0)
        self.max_dist = max_dist
        self.T_map_arena = np.eye(3)          # arena -> map frame (set by register / set_transform)
        self._field()

    @classmethod
    def load(cls, yaml_path, **kw):
        meta = {}
        for line in Path(yaml_path).read_text().splitlines():
            if ':' in line:
                k, v = line.split(':', 1)
                meta[k.strip()] = v.strip()
        img = np.array(Image.open(Path(yaml_path).parent / meta['image']))[::-1]   # flip: row 0 = bottom
        origin = [float(v) for v in meta['origin'].strip('[]').split(',')][:2]
        return cls(img < 50, img > 250, float(meta['resolution']), origin, **kw)

    def _field(self):
        self.dist = np.minimum(distance_transform_edt(~self.occupied) * self.res, self.max_dist)

    # ------------------------------------------------------------------ geometry
    def occupied_points(self, frame='map'):
        r, c = np.nonzero(self.occupied)
        xy = self.origin + (np.column_stack([c, r]) + 0.5) * self.res
        return xy if frame == 'map' else apply_se2(np.linalg.inv(self.T_map_arena), xy)

    def free_points(self, frame='arena'):
        r, c = np.nonzero(self.free)
        xy = self.origin + (np.column_stack([c, r]) + 0.5) * self.res
        return xy if frame == 'map' else apply_se2(np.linalg.inv(self.T_map_arena), xy)

    def distance(self, xy_arena):
        """Distance [m] from arena-frame points (..., 2) to the nearest occupied cell (max_dist outside the map)."""
        xy = apply_se2(self.T_map_arena, xy_arena.reshape(-1, 2))
        ij = np.floor((xy - self.origin) / self.res).astype(int)
        h, w = self.dist.shape
        inside = (ij[:, 0] >= 0) & (ij[:, 0] < w) & (ij[:, 1] >= 0) & (ij[:, 1] < h)
        d = np.full(len(xy), self.max_dist)
        d[inside] = self.dist[ij[inside, 1], ij[inside, 0]]
        return d.reshape(xy_arena.shape[:-1])

    def remove_cells(self, rect_arena):
        """Clear occupied cells inside an arena-frame rectangle (xmin, xmax, ymin, ymax), e.g. a moved box."""
        r, c = np.nonzero(self.occupied)
        xy = apply_se2(np.linalg.inv(self.T_map_arena), self.origin + (np.column_stack([c, r]) + 0.5) * self.res)
        x0, x1, y0, y1 = rect_arena
        m = (xy[:, 0] > x0) & (xy[:, 0] < x1) & (xy[:, 1] > y0) & (xy[:, 1] < y1)
        self.occupied[r[m], c[m]] = False
        self._field()
        return int(m.sum())

    # ------------------------------------------------------------------ registration arena -> map
    def score(self, T, pts_arena):
        return float(np.mean(np.minimum(self.distance_map(apply_se2(T, pts_arena)), 0.2) ** 2))

    def distance_map(self, xy_map):
        ij = np.floor((xy_map - self.origin) / self.res).astype(int)
        h, w = self.dist.shape
        inside = (ij[:, 0] >= 0) & (ij[:, 0] < w) & (ij[:, 1] >= 0) & (ij[:, 1] < h)
        d = np.full(len(xy_map), self.max_dist)
        d[inside] = self.dist[ij[inside, 1], ij[inside, 0]]
        return d

    def register(self, pts_arena, matcher_cls):
        """Rigid transform arena -> map that puts the arena-frame points (start scan) on the map walls.
        1) brute force over heading (2 deg steps) and the centroid shift, scored with the likelihood field;
        2) refined with ICP (step 23 ScanMatcher) against the occupied cells."""
        occ = self.occupied_points('map')
        c_map, c_pts = occ.mean(axis=0), pts_arena.mean(axis=0)
        best = (np.inf, None)
        for th in np.radians(np.arange(0, 360, 2.0)):
            R = se2([0, 0, th])[:2, :2]
            for dx in np.arange(-0.6, 0.61, 0.05):
                for dy in np.arange(-0.6, 0.61, 0.05):
                    t = c_map + np.array([dx, dy]) - R @ c_pts
                    T = np.array([[R[0, 0], R[0, 1], t[0]], [R[1, 0], R[1, 1], t[1]], [0, 0, 1.0]])
                    s = self.score(T, pts_arena)
                    if s < best[0]:
                        best = (s, T)
        T0 = best[1]
        # ICP: treat the arena frame as a 'robot' frame and find its pose in the map frame
        pose0 = np.array([T0[0, 2], T0[1, 2], np.arctan2(T0[1, 0], T0[0, 0])])
        pose, inlier, rms = matcher_cls(occ).match(pts_arena, pose0)
        self.T_map_arena = se2(pose)
        return pose, inlier, rms, best[0]

    def set_transform(self, pose_arena_in_map):
        self.T_map_arena = se2(pose_arena_in_map)

    def arena_heading_offset(self):
        return float(wrap_angle(np.arctan2(self.T_map_arena[1, 0], self.T_map_arena[0, 0])))
