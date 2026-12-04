#!/bin/bash
LAPS=${1:-1}
for lap in $(seq 1 $LAPS); do
  for side in 1 2 3 4; do
    echo "=== Lap $lap, side $side ==="
    ros2 action send_goal /robot_9/drive_distance irobot_create_msgs/action/DriveDistance "{distance: 1.0, max_translation_speed: 0.15}" > /dev/null
    sleep 1
    ros2 action send_goal /robot_9/rotate_angle irobot_create_msgs/action/RotateAngle "{angle: 1.5708, max_rotation_speed: 0.5}" > /dev/null
    sleep 1
  done
done
echo "=== DONE ==="
