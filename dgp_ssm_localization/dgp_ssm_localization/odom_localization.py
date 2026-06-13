#!/usr/bin/env python3
import rclpy
import torch
import math
import numpy as np
from rclpy.node import Node
from nav_msgs.msg import Odometry
from geometry_msgs.msg import TwistWithCovarianceStamped, PoseWithCovarianceStamped
from sensor_msgs.msg import Imu
from devbot_interfaces.msg import WheelVels
from collections import deque
import matplotlib.pyplot as plt

# Import user-provided utilities
from dgp_ssm_localization.model_utils import (
    runge_kutta_4,
    load_samples_from_csvs,
    train_step
)
from dgp_ssm_localization.model_structure import DKLGPTransitionModel

# ============================================================
#  DGP-SSM LOCALIZATION NODE
# ============================================================

class DGPSSMOdometryEstimation(Node):
    def __init__(self):
        super().__init__('dkl_gp_odometry_estimation_node')

        # Internal buffers
        self.internal_counter = 0
        self.training_steps = 0
        self.extra_counter = 0
        self.rmse_array = []
        self.nll_array = []

        self.twist_msg = None
        self.left_wheel_velocity = None
        self.right_wheel_velocity = None
        self.imu_msg = None
        self.ground_truth_msg = None

        self.prev_odom_low = {}
        self.prev_odom_high = {}

        # Parameters
        self.declare_parameter('learning_rate', 1e-3)
        self.declare_parameter('weight_decay', 5e-7)
        self.declare_parameter('dkl_gp_odom_rate', 50)
        self.declare_parameter('load_samples_from_csvs', True)
        self.declare_parameter('data_dir', '/home/devin1126/dev_ws/src/dynamic_data_collector/combined_data')
        self.declare_parameter('batch_size', 5000)
        self.declare_parameter('iters_before_optimize', 5)
        self.declare_parameter('max_buffer_size', int(5e5))
        self.declare_parameter('model_path', '/home/devin1126/dev_ws/src/dgp_ssm_localization/dgp_ssm_localization/dkl_gp_transition_model.pth')

        learning_rate = self.get_parameter('learning_rate').value
        self.time_step = 1.0 / self.get_parameter('dkl_gp_odom_rate').value
        weight_decay = self.get_parameter('weight_decay').value
        data_dir = self.get_parameter('data_dir').value
        model_path = self.get_parameter('model_path').value

        self.batch_size = self.get_parameter('batch_size').value
        self.iters_before_optimize = self.get_parameter('iters_before_optimize').value
        self.max_buffer_size = self.get_parameter('max_buffer_size').value

        # Subscribers
        self.twist_sub = self.create_subscription(
            TwistWithCovarianceStamped, 'wheel_twist', self.twist_listener_callback, 10)
        self.wheel_sub = self.create_subscription(
            WheelVels, 'wheel_vels', self.wheel_listener_callback, 10)
        self.imu_sub = self.create_subscription(
            Imu, 'imu_data', self.imu_listener_callback, 10)
        self.ukf_odom_sub = self.create_subscription(
            Odometry, 'odometry/filtered', self.ukf_listener_callback, 10)
        self.initialpose_sub = self.create_subscription(
            PoseWithCovarianceStamped, 'initialpose', self.initialpose_callback, 10)

        # Publisher
        self.odom_pub = self.create_publisher(Odometry, 'dkl_gp_odometry', 20)

        # Timer
        self.create_timer(self.time_step, self.odometry_publisher_callback)

        # Initialize DKL-based GP Transition Model
        self.model = DKLGPTransitionModel(
            input_dim=8,
            output_dim=5,
            feature_dim=32,
            hidden_dim=64,
            dropout=0.1
        )

        if len(model_path) > 0:
            self.train_mode = False  # Set to True to enable training
            loaded_dict = torch.load(model_path)
            self.model.load_state_dict(loaded_dict['model_state_dict'])
            print(f'Loaded DKL GP model weights from {model_path}')
        else:
            self.train_mode = True  # Set to True to enable training
            print('No pretrained model path provided, initializing DKL GP model with random weights.')

        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
            amsgrad=True
        )

        # Replay buffer
        self.replay_buffer = deque(maxlen=self.max_buffer_size)
        self.purge_threshold = 100000

        # Load offline samples if enabled
        if self.get_parameter('load_samples_from_csvs').value and self.train_mode:
            low, high = load_samples_from_csvs(
                data_dir=data_dir,
                time_step=self.time_step
            )
            for i in range(low.shape[0]):
                self.replay_buffer.append((low[i].unsqueeze(0), high[i].unsqueeze(0)))

            self.get_logger().info(f"Loaded offline samples: {low.shape}")

        # Pose initialization
        self.curr_pose = None
        self.pose_update_freq = 100

        self.get_logger().info("DKL GP-SSM odometry node initialized with Residual FeatureNet.")


    # ============================================================
    # Sensor Callbacks
    # ============================================================

    def twist_listener_callback(self, msg):
        if self.twist_msg is None:
            self.prev_odom_low['twist_x'] = [msg.twist.twist.linear.x]
            self.prev_odom_low['twist_y'] = [msg.twist.twist.linear.y]
        self.twist_msg = msg

    def wheel_listener_callback(self, msg):
        if self.left_wheel_velocity is None:
            self.prev_odom_low['left_wheel_velocity'] = [msg.wheel_velocities[0]]
            self.prev_odom_low['right_wheel_velocity'] = [msg.wheel_velocities[1]]

        self.left_wheel_velocity = msg.wheel_velocities[0]
        self.right_wheel_velocity = msg.wheel_velocities[1]

    def imu_listener_callback(self, msg):
        if math.isnan(msg.orientation.z) or math.isnan(msg.orientation.w):
            return
        if self.imu_msg is None:
            self.prev_odom_low['orientation'] = [msg.orientation.z, msg.orientation.w]
            self.prev_odom_low['thetadot'] = [msg.angular_velocity.z]
        self.imu_msg = msg

    def ukf_listener_callback(self, msg):
        if self.ground_truth_msg is None:
            self.prev_odom_high['twist_x'] = [msg.twist.twist.linear.x]
            self.prev_odom_high['twist_y'] = [msg.twist.twist.linear.y]
            self.prev_odom_high['orientation'] = [
                msg.pose.pose.orientation.z,
                msg.pose.pose.orientation.w
            ]
            self.prev_odom_high['thetadot'] = [msg.twist.twist.angular.z]
        self.ground_truth_msg = msg

    def initialpose_callback(self, msg: PoseWithCovarianceStamped):
        """
        Handles RViz '2D Pose Estimate' updates.
        Resets internal pose state of the NP odometry.
        """
        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y

        q = msg.pose.pose.orientation
        quat = torch.tensor([q.x, q.y, q.z, q.w], dtype=torch.float32)

        # Reset internal pose
        self.curr_pose = torch.tensor([x, y], dtype=torch.float32)

        # Reset orientation history
        self.prev_odom_low['orientation'] = [quat[2].item(), quat[3].item()]
        self.prev_odom_high['orientation'] = [quat[2].item(), quat[3].item()]

        self.internal_counter = 0

        self.get_logger().info(
            f"[INITIALPOSE] Pose reset to x={x:.3f}, y={y:.3f}, yaw_quat=({quat[2]:.3f}, {quat[3]:.3f})"
        )



    # ============================================================
    # MAIN ODOMETRY LOOP (UNCHANGED)
    # ============================================================

    def odometry_publisher_callback(self):
        # Check that we have required data
        if self.twist_msg is None or self.imu_msg is None or self.ground_truth_msg is None:
            self.get_logger().info('Waiting for all odometry data to be available...')
            return

        # Update pose periodically
        if self.internal_counter % self.pose_update_freq == 0 or self.curr_pose is None:
            self.curr_pose = torch.tensor([
                self.ground_truth_msg.pose.pose.position.x,
                self.ground_truth_msg.pose.pose.position.y
            ], dtype=torch.float32)


        # Build low- and high-fidelity "current" odometry dicts
        odom_low = {
            'twist_x': [self.twist_msg.twist.twist.linear.x],
            'twist_y': [self.twist_msg.twist.twist.linear.y],
            'orientation': [self.imu_msg.orientation.z, self.imu_msg.orientation.w],
            'thetadot': [self.imu_msg.angular_velocity.z],
            'left_wheel_velocity': [self.left_wheel_velocity],
            'right_wheel_velocity': [self.right_wheel_velocity]
        }
        odom_high = {
            'twist_x': [self.ground_truth_msg.twist.twist.linear.x],
            'twist_y': [self.ground_truth_msg.twist.twist.linear.y],
            'orientation': [
                self.ground_truth_msg.pose.pose.orientation.z,
                self.ground_truth_msg.pose.pose.orientation.w
            ],
            'thetadot': [self.ground_truth_msg.twist.twist.angular.z],
        }

        # Previous LF/HF state vectors
        prev_state_vec_low = torch.tensor(
            self.prev_odom_low['twist_x'] +
            self.prev_odom_low['twist_y'] +
            self.prev_odom_low['orientation'] +
            self.prev_odom_low['thetadot'],
            dtype=torch.float32
        )

        next_state_vec_low = torch.tensor(
            odom_low['twist_x'] +
            odom_low['twist_y'] +
            odom_low['orientation'] +
            odom_low['thetadot'],
            dtype=torch.float32
        )

        prev_state_vec_high = torch.tensor(
            self.prev_odom_high['twist_x'] +
            self.prev_odom_high['twist_y'] +
            self.prev_odom_high['orientation'] +
            self.prev_odom_high['thetadot'],
            dtype=torch.float32
        )

        next_state_vec_high = torch.tensor(
            odom_high['twist_x'] +
            odom_high['twist_y'] +
            odom_high['orientation'] +
            odom_high['thetadot'],
            dtype=torch.float32
        )

        additional_control = torch.tensor(
            [self.time_step] +
            self.prev_odom_low['left_wheel_velocity'] +
            self.prev_odom_low['right_wheel_velocity'],
            dtype=torch.float32
        )

        # Pack samples into replay buffer (for training)
        sample_low = torch.cat(
            (prev_state_vec_low, additional_control, next_state_vec_low),
            dim=0
        ).unsqueeze(0)  # (1, 13)

        sample_high = torch.cat(
            (prev_state_vec_high, additional_control, next_state_vec_high),
            dim=0
        ).unsqueeze(0)  # (1, 13)

        self.replay_buffer.append((sample_low, sample_high))

        # Purge if buffer full
        if len(self.replay_buffer) == self.max_buffer_size:
            self.get_logger().info(
                f"Purging {self.purge_threshold} oldest tensors from replay buffer..."
            )
            for _ in range(self.purge_threshold):
                self.replay_buffer.popleft()

        # ================
        # Inference: DKL GP
        # ================

        # Build next predicted input to model
        input_vec = torch.cat([prev_state_vec_low, additional_control], dim=0).unsqueeze(0)

        # Inference
        self.model.eval()
        with torch.no_grad():
            mu_pred, sigma_pred = self.model(input_vec)

        z_pred = mu_pred

        # Update pose using RK4 integration
        pred_velocity = torch.tensor([z_pred[0, 0].item(), z_pred[0, 1].item()])
        pred_quat = torch.tensor([0.0, 0.0, z_pred[0, 2].item(), z_pred[0, 3].item()])
        pred_quat = pred_quat / torch.norm(pred_quat + 1e-9)

        self.curr_pose = runge_kutta_4(self.curr_pose, pred_velocity, pred_quat, self.time_step)

        # ====================================================
        # TRAINING
        # ====================================================
        if self.internal_counter % self.iters_before_optimize == 0 and self.internal_counter > 0 and self.train_mode:

            RMSE, RMSE_std, reported_NLL, nll_loss = train_step(self.model, self.optimizer, self.replay_buffer, self.batch_size)

            if RMSE is not None:
                self.get_logger().info(
                    f"Step {self.extra_counter}: "
                    f"RMSE={RMSE:.6f}, "
                    f"RMSE_std={RMSE_std:.6f}, "
                    f"Reported NLL={reported_NLL:.6f}, "
                    f"Train NLL={nll_loss:.6f}\n"
                )

                self.rmse_array.append(RMSE.item())
                self.nll_array.append(reported_NLL.item())

            self.extra_counter += 1

        # Publish odometry message
        pred_msg = Odometry()
        pred_msg.header.stamp = self.get_clock().now().to_msg()
        pred_msg.header.frame_id = 'odom'
        pred_msg.child_frame_id = 'base_link'
        pred_msg.pose.pose.position.x = self.curr_pose[0].item()
        pred_msg.pose.pose.position.y = self.curr_pose[1].item()
        pred_msg.pose.pose.position.z = 0.0
        pred_msg.pose.pose.orientation.z = z_pred[0, 2].item()
        pred_msg.pose.pose.orientation.w = z_pred[0, 3].item()
        pred_msg.twist.twist.linear.x = z_pred[0, 0].item()
        pred_msg.twist.twist.linear.y = 0.0 #z_pred[0, 1].item()
        pred_msg.twist.twist.angular.z = z_pred[0, 4].item()
        self.odom_pub.publish(pred_msg)

        self.internal_counter += 1


# ============================================================
# MAIN
# ============================================================

def main(args=None):
    try:
        rclpy.init(args=args)
        node = DGPSSMOdometryEstimation()
        rclpy.spin(node)
        rclpy.shutdown()

    except KeyboardInterrupt:
        if node.train_mode:
            print("Keyboard interrupt received. Saving results...")

            plt.figure(figsize=(12, 5))
            plt.subplot(1, 2, 1)
            plt.plot(node.rmse_array, '-ro')
            plt.title('RMSE Convergence Dynamics (DKL GP-SSM)')
            np.save('/home/devin1126/dev_ws/src/dgp_ssm_localization/dgp_ssm_localization/dkl_gp_rmse_array.npy',
                    np.array(node.rmse_array))

            plt.subplot(1, 2, 2)
            plt.plot(node.nll_array, '-bo')
            plt.title('Reported NLL Convergence Dynamics (DKL GP-SSM)')
            np.save('/home/devin1126/dev_ws/src/dgp_ssm_localization/dgp_ssm_localization/dkl_gp_nll_array.npy',
                    np.array(node.nll_array))
            plt.tight_layout()

            plt.savefig('/home/devin1126/dev_ws/src/dgp_ssm_localization/dgp_ssm_localization/dkl_gp_rmse_nll_plot.png')
            print("Plot saved.")

            torch.save(
                node.model.state_dict(),
                '/home/devin1126/dev_ws/src/dgp_ssm_localization/dgp_ssm_localization/dkl_gp_transition_model.pth'
            )
            print("Model saved.")
        else:
            print("Keyboard interrupt received. Shutting down node.")


if __name__ == '__main__':
    main()
