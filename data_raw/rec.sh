#!/bin/bash
ros2 bag record -o "$1" /robot_9/imu /robot_9/wheel_ticks /robot_9/wheel_vels /robot_9/wheel_status /robot_9/mouse /robot_9/odom /robot_9/tf /robot_9/tf_static /robot_9/slip_status /robot_9/hazard_detection /robot_9/cmd_vel /scan
