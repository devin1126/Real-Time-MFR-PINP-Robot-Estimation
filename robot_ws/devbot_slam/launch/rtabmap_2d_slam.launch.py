#!/usr/bin/env python3
import launch
from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    return LaunchDescription([
        Node(
            package="rtabmap_slam",
            executable="rtabmap",
            name="rtabmap_slam",
            output="screen",
            parameters=[{
                #
                # --- Frame IDs ---
                #
                "frame_id": "base_link",          # Base link of the robot
                "odom_frame_id": "odom",         # Odometry frame (from your odometry source)
                "map_frame_id": "map",           # The map frame (RTAB-Map will publish this)

                #
                # --- Subscriptions ---
                #
                "subscribe_scan": True,          # Only subscribing to the LiDAR scan topic
                "subscribe_scan_cloud": False,   # Disable scan cloud subscription
                "subscribe_rgb": False,          # No RGB data from a camera
                "subscribe_depth": False,        # No depth data from a depth camera
                "subscribe_rgbd": False,         # No RGB-D data
                "subscribe_stereo": False,       # No stereo camera data
                "subscribe_user_data": False,    # Disable user data subscription

                #
                # --- ICP-only 2D SLAM ---
                #
                "Reg/Strategy": '1',               # Use ICP for registration (not visual)
                "Reg/Force3DoF": 'true',           # Force 2D motion estimation (3 Degrees of Freedom)
                "Optimizer/Slam2D": 'true',        # Enable 2D SLAM optimization
                "RGBD/Enabled": 'false',           # Disable RGB-D pipeline (not used)

                #
                # --- Occupancy Grid Mapping ---
                #
                "Rtabmap/CreateOccupancyGrid": True,   # Enable occupancy grid creation
                "Rtabmap/PublishOccupancyGrid": True,  # Publish the map to /map
                "Grid/Enabled": True,                  # Enable occupancy grid generation
                "Grid/FromDepth": False,               # Use LiDAR scans for the grid, not depth
                "Grid/Sensor": "laser",                # Specify sensor type as laser for LiDAR
                "Grid/3D": 'false',                      # 2D mapping (not 3D)
                "Grid/CellSize": '0.05',                 # Set the map resolution (in meters)
                "Grid/RangeMin": '0.1',                  # Minimum valid range for the LiDAR
                "Grid/RangeMax": '12.0',                 # Maximum valid range for the LiDAR
                "Grid/NormalsK": '15',                   # Number of neighbors for normal estimation

                #
                # --- Scan Insertion Thresholds ---
                #
                "LaserScanLinearUpdate": 0.01,    # Minimum translation to insert a new scan
                "LaserScanAngularUpdate": 0.01,   # Minimum rotation to insert a new scan
                "LaserScanMaxUpdateRate": 0.0,    # No throttling of scan updates

                #
                # --- ICP Configuration ---
                #
                "Icp/PointToPlane": 'true',          # Use point-to-plane ICP for better alignment
                "Icp/VoxelSize": '0.03',             # Set voxel size for downsampling
                "Icp/MaxCorrespondenceDistance": '0.5',  # Max allowed distance between ICP points
                "Icp/MaxTranslation": '1.0',         # Max translation allowed before updating
                "Icp/MaxRotation": '0.5',            # Max rotation allowed before updating

                #
                # --- Loop Closure & Performance ---
                #
                "Rtabmap/DetectionRate": '2.0',      # Loop closure checks per second
                "Mem/IncrementalMemory": 'true',     # Incremental memory for SLAM
                "Mem/STMSize": '30',                 # Size of the Short-Term Memory for better relocalization
                "Vis/CorType": '0',                  # Disable visual feature matching (since we're using LiDAR only)

                #
                # --- Sync & QoS ---
                #
                "approx_sync": True,
                "topic_queue_size": 100,
                "sync_queue_size": 100,
                "qos_scan": 1,
                "qos_odom": 1,

                #
                # --- Database Behavior ---
                #
                "delete_db_on_start": True,
                "database_path": "~/.ros/rtabmap.db",
            }],
            remappings=[
                ("scan", "/scan"),               # LiDAR scan topic
                ("odom", "/odometry/filtered")   # Odometry topic (filtered)
            ]
        )
    ])
