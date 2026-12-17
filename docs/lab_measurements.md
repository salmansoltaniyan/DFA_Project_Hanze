# Lab measurements — 2026-12-04 (robot_9)

Photos: `pics/` (arena overview x2, hand sketch of robot + arena).

## System
- ROS 2 Jazzy, bags stored as mcap, bridge computer hostname `create3`
- Robot namespace: `/robot_9/...`, LiDAR topic: `/scan` (no namespace)
- Measured rates: `/scan` ~7.9 Hz, `/robot_9/imu` ~33.6 Hz, `/robot_9/wheel_vels` ~31.2 Hz

## Robot
- Diameter ~34 cm
- LiDAR on top, 13.5 cm from rear edge, 20.5 cm from front edge, centred left/right
  -> LiDAR is ~3.5 cm BEHIND robot centre (x_offset = -0.035 m, y_offset = 0)
- LiDAR 0-degree direction = robot forward (yaw 0), angles CCW positive. Verified from `map_scan_start`:
  180 deg -> 0.413 m (left wall behind), -90 deg -> 2.21 m (bottom wall), +90 deg -> 2.51 m (top wall),
  box 2 seen at ~-15 deg, box 1 at ~+75 deg.
- Scan: frame_id `laser`, 720 beams, angle_increment 0.5 deg, range 0.15-12 m, ~7.9 Hz.
  Static range noise (std over 215 scans): ~1-4 mm on walls, ~10 mm at grazing angles/edges.
- TF: Create 3 publishes `odom -> base_link` on `/robot_9/tf`; there is NO `base_link -> laser` transform
  (must be added: x=-0.035, y=0, yaw=0).

## Sensor units (checked offline on square_1lap)
- `/robot_9/wheel_vels` (`velocity_left/right`) are WHEEL ANGULAR speeds in rad/s, not m/s.
  Multiply by wheel radius r = 0.036 m: driving at commanded 0.15 m/s gives ~4.17 rad/s -> 0.149 m/s.
- `/robot_9/imu` `angular_velocity.z` is the yaw rate in rad/s (CCW positive); turns at commanded 0.5 rad/s read ~0.50.
- `/robot_9/wheel_ticks`: ~2240 ticks per metre of wheel travel (consistent with 508.8 ticks/rev, r = 0.036).
- `/robot_9/odom` yaw starts at ~2.87 rad (~164 deg) in the robot's own odom frame; it wraps from +pi to -pi.

## Arena (not a perfect rectangle: walls have small jogs)
Frame: origin = bottom-left inner corner, x along bottom wall (to the right), y along left wall (up).
- Top wall: 311 cm
- Bottom wall: 286.5 cm
- Left wall: 468.5 cm
- Right wall: 454.5 cm

## Start pose (marked with tape)
- LiDAR centre: 40 cm from left wall, 219 cm from bottom wall -> LiDAR at (0.40, 2.19)
- Robot faces the right wall (+x), theta = 0
- Robot centre ~ (0.435, 2.19)

## Boxes (both taller than the LiDAR), each 36 x 21 cm
- Box 1 (long side horizontal): left edge 64 cm from left wall, top edge 53 cm from top wall
- Box 2 (long side vertical): right edge 45 cm from right wall, bottom edge 165 cm from bottom wall

Wall jogs and exact corner coordinates to be refined from the `map_scan_start` LiDAR scan.

## Bags recorded
| Bag | What | Notes |
|---|---|---|
| static_60s | robot stationary ~94 s inside arena | sensor noise / gyro bias |
| map_scan_start | stationary at start pose, 27 s (scan, tf, odom only) | build known map for PF |
| straight_1..3 | drive_distance 1.0 m @ 0.15 m/s from start, facing +x | ~3 s stationary before and after motion |

## Straight-line ground truth (tape measure, LiDAR centre, cm)
| Bag | Start (left, bottom) | End (left, bottom) | Forward | Lateral |
|---|---|---|---|---|
| straight_1 | (40, 219) not double-checked | (149, 215) | 109 | -4 (right) |
| straight_2 | (40, 219) | (144.5, 216) | 104.5 | -3 (right) |
| straight_3 | (40, 219) | (142, 222) | 102 | +3 (left) |

Commanded 1.0 m; robot consistently overshoots (~5% mean). Lateral error is random, +-3-4 cm.
Initial heading was set by eye (human error of a few degrees possible: 2 deg -> ~3.5 cm lateral over 1 m).
Hand measurements are approx. +-1 cm.

## Rotation tests (rotate_angle +-2*pi @ 0.5 rad/s, at start pose)
| Bag | Command | Front offset from tape after rotation |
|---|---|---|
| rotate_1 | +6.2832 (CCW) | 0 cm |
| rotate_2 | -6.2832 (CW) | 0 cm |
rotate_angle uses the robot's IMU-fused heading, so true rotation is accurate.
To do offline: compare encoder-only heading vs gyro heading in these bags (wheel scrubbing).

## Square tests (square.sh: 4 x [drive_distance 1.0 m, rotate_angle +90 deg], CCW, from start pose)
Path corners (LiDAR): (0.40,2.19) -> (1.40,2.19) -> (1.40,3.19) -> (0.40,3.19) -> back.
| Bag | Start (left, bottom) | End (left, bottom) | Position error |
|---|---|---|---|
| square_1lap | (40, 219) | (35.5, 226) | dx -4.5, dy +7 -> ~8.3 cm |
| square_3laps | (40, 219) | (35, 219) | dx -5, dy 0 -> ~5 cm |
Robot steers with its own internal dead reckoning (= uncorrected baseline for the live-demo comparison).
Errors partly cancel over laps, so end-point error alone is not a reliable drift metric: use full trajectory vs LiDAR.

## Free drive
| Bag | What | Start (left, bottom) | End (left, bottom) |
|---|---|---|---|
| free_drive | teleop_twist_keyboard (speed 0.15, turn 0.5), ~2 min, loops around both boxes, returned near start by hand | (40, 219) | (41, 216) |
Robot passed closer than 20 cm to walls/boxes in places (gaps between boxes and walls are narrow).
Collision: right bumper hit the wall while turning around a box (operator noticed it; confirmed by `/robot_9/hazard_detection` BUMP events at t = 35.0 s and 36.5 s after bag start). Expect wheel slip / pose jump around that moment.

## Findings from offline analysis (steps 21-23)
- Gyro is zeroed by the firmware while the robot is still (std ~1e-6 rad/s), so gyro noise is measured while moving: ~0.010 rad/s.
- Wheel distance over-counts by 1.6 % (3 straight runs) -> calibrated wheel radius 35.4 mm.
- The LiDAR start scan shows the arena is NOT the tape rectangle: the right wall is at x ~ 2.95-3.2 m, slanted, with a jog
  near y ~ 2.3; the top wall has a step near x ~ 0.75. Use the LiDAR reference scan / map as geometry, not the tape numbers.
- ICP scan matching against the start scan (step 23) reproduces the tape end points within 0.7-2.5 cm.
- Initial heading (robot placed by eye) differed per run by -2.6 to +1.0 deg relative to map_scan_start;
  over a run the gyro heading drifts only <= ~0.5 deg vs LiDAR. So the gyro mean of -0.0029 rad/s while 'driving straight'
  is a real slight curve of the robot, not a gyro bias.

## Findings from corner extraction (step 24)
- LiDAR timing: one sweep takes 0.123 s and the scan stamp is at the END of the sweep, with the beam at +180 deg
  measured first. While turning this biases corner bearings by about omega * 0.044-0.066 s (up to 2 deg at 0.5 rad/s);
  deskewing every beam with the gyro and wheel speed removes it (residual 0.004 s).
- 8 corners are found again and again: the 4 inner arena corners and 2 corners of each box (box 2: 37.8 cm apart,
  tape 36 cm). About 3.2 corners per scan; at least 2 in 88-100 % of the scans.
- Extending a box face until it meets a wall gives false corners (e.g. box 2 top face + right wall at (3.05, 1.96)).
  They are rejected by checking that the LiDAR beam to the middle of the gap ends there (a real, sparsely seen wall).
- Corner position error is about 1.7 cm in every direction (vs ICP reference poses), so the bearing error is
  sigma_c / r: R(r) = diag(sigma_c^2, (sigma_c / r)^2), 95.5 % of detections inside the 95 % chi-square gate.
  Box corners closer than 1 m are worse than this model (bearing sd ~3 deg).

## Findings from EKF-SLAM (step 25)
- Inputs v (wheels, calibrated radius) and omega (gyro), Q = V M V^T with the measured sigmas; corners as measurements
  with R(r) from step 24; P0 = 0 (the map frame is the tape start pose). Unknown map: landmarks are added by the filter.
- Data association: nearest neighbour with a Mahalanobis gate (9.21), same corner type, one detection per landmark per scan;
  new landmark only if d^2 > 13.82 for all and no landmark of that type within 25 cm; tentative landmarks that are not
  used 3 times within 24 scans are removed. Result: 4 (straight), 6 (square) and 8 (free_drive) landmarks, every one a real
  corner (error vs the step-24 reference corners 0.2-4 cm, one sparsely seen box corner 8 cm).
- Position RMSE vs ICP: EKF-SLAM 0.6-2.9 cm, dead reckoning 0.9-3.3 cm, /odom 1.5-14.8 cm. End point vs tape: EKF 0.6-3.2 cm.
  The arena is small and the runs are short, so dead reckoning with the gyro is already good; differences below ~1 cm are
  within the error of the ICP reference itself.
- NIS mean 0.91 (expected 2): R from step 24 is conservative, because sigma_c was measured against ICP poses and includes
  their error. sigma_c x 0.7 gives a consistent NIS (95.5 % inside 5.99) with the same accuracy.
- Run time per scan: corner extraction ~3.5 ms + EKF update ~0.7 ms (a scan arrives every 123 ms): fast enough to run live.

## Findings from the particle filter (step 26)
- Map registration (offline, once): the slam_toolbox map frame is rotated 170.15 deg relative to the arena frame
  (arena origin at (-2.794, 1.912) in the map frame); start scan on the map walls with 1.0 cm rms, 100 % inliers.
- MCL with a likelihood field (distance transform of the occupied cells), 500 particles, 90 of 720 beams,
  sigma_hit 10 cm, log-likelihood tempered by 10 (neighbouring beams are correlated), motion noise 10x the measured
  per-sample sigmas, systematic resampling at N_eff < N/2 with 1 cm / 0.5 deg roughening. 2.4 ms per scan.
- Tracking from the tape start: position RMSE vs ICP 0.8-1.5 cm (3 seeds, sd <= 0.07 cm), end point vs tape 0.5-3.3 cm.
  The PF localises in the map (absolute), so it also corrects the by-eye placement of the robot (straight_1: 0.8 cm
  vs 2.9 cm for EKF-SLAM).
- Global localisation (5000 particles uniform over the free space, unknown heading): converged within 1.0-3.5 s in all
  12 trials (3 recordings x 4 seeds), while the robot was still standing. Without tempering the weights collapsed on one
  particle after the first scan (3 of 8 trials never recovered, twice in the mirror-symmetric pose 2.2 m away);
  without roughening it took 15-30 s.
- Walls only (both boxes removed from the map): RMSE unchanged on straight/square runs, 1.9 cm (max 8.3 cm) on free_drive.

## Final comparison (step 27, src/step27_evaluation.py)
Pooled over the 6 recordings (4 204 ICP poses, 32.9 m driven), position error vs ICP:
| method | RMSE | 95 % | max | heading RMSE | end vs tape (mean) |
|---|---|---|---|---|---|
| DR wheels only | 16.7 cm | 42.8 cm | 82.9 cm | 7.7 deg | 11.9 cm |
| DR wheels + gyro heading KF | 1.9 cm | 3.7 cm | 5.2 cm | 0.26 deg | 2.4 cm |
| /odom (baseline) | 7.7 cm | 18.9 cm | 26.7 cm | 0.56 deg | 6.3 cm |
| EKF-SLAM | 1.3 cm | 2.2 cm | 4.4 cm | 0.25 deg | 2.4 cm |
| Particle filter | 1.1 cm | 1.9 cm | 3.9 cm | 0.33 deg | 1.7 cm |
Wheel-only heading fails in turns (wheel scrubbing): 83 cm after 12.7 m of free driving. The two filters keep the
median error at ~1-1.5 cm over the whole distance, while dead reckoning grows with it.

## Reference map for the Particle Filter (slam_toolbox)
Instructor approved slam_toolbox ONLY for building the PF reference map (EKF-SLAM is our own code).
- Files: `maps/arena_map.pgm` + `maps/arena_map.yaml` (160 x 214 px, 0.025 m/px, origin [-6.761, -2.779, 0])
- How: static TF `base_link -> laser` (x=-0.035) published to `/robot_9/tf_static`; `async_slam_toolbox_node`
  (mapping, resolution 0.025, tf remapped to `/robot_9/tf`), lifecycle configure + activate by hand;
  teleop ~2-3 min around both boxes, back to start; saved with `nav2_map_server map_saver_cli`.
- Map is clean: closed walls, both boxes visible. Its `map` frame = robot odom frame at SLAM start, so it is rotated
  (~165 deg) relative to our arena frame: transform to be fitted offline.
- Mapping run was not recorded as a bag.
