#!/usr/bin/env python3
import os
from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():

    slam_params = {
        # Frame configuration
        "map_frame": "map",
        "odom_frame": "odom",
        "base_frame": "base_link",
        "scan_topic": "/scan",

        # Mapping mode
        "mode": "mapping",

        # Lidar configuration
        "resolution": 0.05,
        "min_laser_range": 0.1,
        "max_laser_range": 12.0,

        # Odometry source
        "odom_topic": "/ukf_odometry",
        "use_odom": True,
        "use_scan_matching": True,

        # Scan insertion logic
        "minimum_travel_distance": 0.01,
        "minimum_travel_heading": 0.01,

        # Map publishing
        "map_publish_period_sec": 1.0,
        "publish_tf": True,

        # Solver tuning
        "ceres_linear_solver_type": "SPARSE_NORMAL_CHOLESKY",
        "ceres_preconditioner_type": "SCHUR_JACOBI",
        "ceres_trust_strategy_type": "LEVENBERG_MARQUARDT",
        "ceres_max_num_iterations": 50,

        # Stability parameters
        "scan_queue_size": 10,
        "allow_initial_map_update": True,

        # Delay activation so TF + scans exist
        "tf_timeout": 2.0,
    }

    return LaunchDescription([

        # =========================================================
        # 1. SLAM Toolbox Node (Lifecycle)
        # =========================================================
        Node(
            package="slam_toolbox",
            executable="sync_slam_toolbox_node",
            name="slam_toolbox",
            output="screen",
            parameters=[slam_params],
        ),

        # =========================================================
        # 2. Lifecycle Manager for SLAM Toolbox
        # =========================================================
        Node(
            package="nav2_lifecycle_manager",
            executable="lifecycle_manager",
            name="lifecycle_manager_slam",
            output="screen",
            parameters=[{
                "use_sim_time": False,
                "autostart": True,
                "node_names": ["slam_toolbox"],
                "bond_timeout": 20.0,           # Required on Jazzy
                "bond_on_activate": True,
                "bond_on_deactivate": True,
            }],
        ),

        # =========================================================
        # 3. Map Saver Server (Save maps at any time)
        # =========================================================
        Node(
            package="nav2_map_server",
            executable="map_saver_server",
            name="map_saver",
            output="screen",
            parameters=[{
                "save_map_timeout": 5000,
                "free_thresh_default": 0.25,
                "occupied_thresh_default": 0.65
            }],
        ),

        # =========================================================
        # 4. Static TF: base_link → laser_link
        # =========================================================
        Node(
            package="tf2_ros",
            executable="static_transform_publisher",
            name="base_to_laser_tf",
            arguments=[
                "--x", "0.1810",
                "--y", "0.0",
                "--z", "0.2000",
                "--roll", "0.0",
                "--pitch", "0.0",
                "--yaw", "-1.5708",
                "--frame-id", "base_link",
                "--child-frame-id", "laser_link"
            ],
        ),

        # =========================================================
        # 5. Static TF: base_link → imu_link
        # =========================================================
        Node(
            package="tf2_ros",
            executable="static_transform_publisher",
            name="base_to_imu_tf",
            arguments=["0.0", "0.0", "0.1339",
                       "0.0", "0.0", "0.0",
                       "base_link", "imu_link"]
        ),
    ])
