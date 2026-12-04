# DFA Project — 2D Robot SLAM and Localization

Data Fusion Architectures (Hanze, 2026–2027). iRobot Create 3 (`robot_9`) with an external 2D LiDAR.
Goal: EKF-SLAM (unknown map) and Particle Filter localization (known map), compared with dead reckoning and the built-in `/odom`.

## Layout
- `data_raw/` — ROS 2 Jazzy bags (mcap) recorded in the lab on 2026-12-04, plus the helper scripts used to record them (`rec.sh`, `square.sh`)
- `docs/lab_measurements.md` — arena/robot measurements, list of recorded bags, tape-measured ground truth
- `pics/` — arena photos and hand sketch
- `src/` — estimator code (in progress)

## Reading the bags without ROS
```
pip install rosbags
```
