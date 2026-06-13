#!/usr/bin/env python3
from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():

    saved_map_path = "/home/devin1126/maps/my_map"
    '''
    localization_params = {
        # Frames
        "map_frame": "map",
        "odom_frame": "odom",
        "base_frame": "base_link",
        "scan_topic": "/scan",

        # Localization-only
        "map_file_name": saved_map_path,

        # Odometry
        "odom_topic": "/odometry/filtered",
        "use_odom": True,
        "use_scan_matching": True,

        # Laser
        "resolution": 0.05,
        "min_laser_range": 0.1,
        "max_laser_range": 12.0,

        # Disable ALL mapping behavior
        "do_loop_closing": False,
        "mode": "localization",

        # Publishing
        "publish_tf": True,
        "map_publish_period_sec": 1.0,

        # TF
        "tf_timeout": 2.0,
    }
    '''
    localization_params = {
        # Frames
        "map_frame": "map",
        "odom_frame": "odom",
        "base_frame": "base_link",
        "scan_topic": "/scan",

        # Load map
        "map_file_name": saved_map_path,
        "mode": "localization",

        # HARD disable mapping
        "enable_mapping": False,
        "enable_scan_matching": False,
        "enable_interactive_mode": False,
        "do_loop_closing": False,

        # Odometry only
        "odom_topic": "/ukf_odometry",
        "use_odom": True,

        # Laser (still needed for localization likelihood)
        "resolution": 0.05,
        "min_laser_range": 0.1,
        "max_laser_range": 12.0,

        # Publishing
        "publish_tf": True,
        "map_publish_period_sec": 5.0,

        # TF
        "tf_timeout": 2.0,
    }


    return LaunchDescription([

        # 🔒 slam_toolbox — TRUE localization node
        Node(
            package="slam_toolbox",
            executable="localization_slam_toolbox_node",
            name="slam_toolbox",
            output="screen",
            parameters=[localization_params],
        ),

        # Lifecycle manager
        Node(
            package="nav2_lifecycle_manager",
            executable="lifecycle_manager",
            name="lifecycle_manager_slam",
            output="screen",
            parameters=[{
                "autostart": True,
                "node_names": ["slam_toolbox"],
                "bond_timeout": 20.0,
            }],
        ),

        # Static TF: base → laser
        Node(
            package="tf2_ros",
            executable="static_transform_publisher",
            arguments=[
                "--x", "0.1810",
                "--y", "0.0",
                "--z", "0.2000",
                "--roll", "0.0",
                "--pitch", "0.0",
                "--yaw", "-1.5708",
                "--frame-id", "base_link",
                "--child-frame-id", "laser_link",
            ],
        ),

        # Static TF: base → IMU
        Node(
            package="tf2_ros",
            executable="static_transform_publisher",
            arguments=[
                "--x", "0.0",
                "--y", "0.0",
                "--z", "0.1339",
                "--roll", "0.0",
                "--pitch", "0.0",
                "--yaw", "0.0",
                "--frame-id", "base_link",
                "--child-frame-id", "imu_link",
            ],
        ),
    ])
