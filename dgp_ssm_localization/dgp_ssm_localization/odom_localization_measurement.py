#!/usr/bin/env python3
"""
DGP-SSM Odometry Estimation Node (Transition frozen + Measurement model trained)

What this node does:
  - Uses a pretrained transition model f(x_t,u_t) -> (mu_x, sigma_x) in R^5
      x = [vx, vy, qz, qw, wz]
  - Uses a learned measurement model h(mu_x, sigma_x) -> (mu_y, sigma_y) in R^4
      y = [vx, qz, qw, wz]  (vy dropped due to nonholonomic constraint)
  - Optionally applies a simple diagonal Kalman-style fusion to correct the latent/state
  - Trains ONLY the measurement model online/offline via replay buffer

Assumptions:
  - replay_buffer stores (sample_low, sample_high), each (1,13) with:
      [prev_state(5), control(3), next_state(5)]
  - prev_state and next_state are ordered:
      [twist_x, twist_y, orientation.z, orientation.w, thetadot]
  - control is:
      [dt, left_wheel_vel, right_wheel_vel]
"""

import rclpy
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np
import random
from rclpy.node import Node
from nav_msgs.msg import Odometry
from geometry_msgs.msg import TwistWithCovarianceStamped, PoseWithCovarianceStamped
from sensor_msgs.msg import Imu
from devbot_interfaces.msg import WheelVels
from collections import deque
import matplotlib.pyplot as plt

from dgp_ssm_localization.model_utils import (
    runge_kutta_4,
    load_samples_from_csvs,
)

from dgp_ssm_localization.model_structure import (
    DKLGPTransitionModel,
    DKLGPMeasurementModel,
)

# ============================================================
# Helpers: quaternion + metrics + loss
# ============================================================

def normalize_planar_quat(qz_qw: torch.Tensor, eps: float = 1e-9) -> torch.Tensor:
    return qz_qw / (qz_qw.norm(dim=-1, keepdim=True) + eps)

def canonicalize_planar_quat(qz_qw: torch.Tensor) -> torch.Tensor:
    # enforce qw >= 0 to remove sign ambiguity (q and -q represent same rot)
    qz, qw = qz_qw[..., 0], qz_qw[..., 1]
    sign = torch.where(qw < 0.0, -1.0, 1.0)
    return torch.stack([qz * sign, qw * sign], dim=-1)

def gaussian_nll(batch_targets: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    dist = torch.distributions.Independent(
        torch.distributions.Normal(mu, sigma),
        1
    )
    return -dist.log_prob(batch_targets).mean()

def compute_RMSE(y_true: torch.Tensor, y_pred: torch.Tensor):
    # RMSE over batch and dims
    err = y_true - y_pred
    rmse = torch.sqrt(torch.mean(err**2))
    # Std of per-sample RMSEs
    per_sample = torch.sqrt(torch.mean(err**2, dim=-1))
    rmse_std = torch.std(per_sample)
    return rmse, rmse_std

def compute_avg_nll(y_true: torch.Tensor, mu: torch.Tensor, Pz: torch.Tensor, eps: float = 1e-9):
    """
    Approx "reported NLL" from diagonal covariance Pz.
    Pz: [B, D, D]
    """
    B, D = y_true.shape
    diff = (y_true - mu).unsqueeze(-1)              # [B,D,1]
    # For diagonal Pz, inverse is easy, but we keep generic matrix ops:
    Pz_reg = Pz + eps * torch.eye(D, device=y_true.device).unsqueeze(0)
    inv = torch.linalg.inv(Pz_reg)                  # [B,D,D]
    quad = torch.matmul(diff.transpose(1, 2), torch.matmul(inv, diff)).squeeze(-1).squeeze(-1)  # [B]
    logdet = torch.logdet(Pz_reg)                   # [B]
    return 0.5 * (quad + logdet + D * math.log(2 * math.pi)).mean()

def measurement_update_kalman(mu_x, sigma_x, mu_y, sigma_y, y_meas):
    """
    Simple per-component Kalman-style fusion for components that are directly observed.

    Latent: x = [vx, vy, qz, qw, wz]     shape [B,5]
    Meas:   y = [vx, qz, qw, wz]         shape [B,4]
    """
    # Map meas dims to latent dims
    # y[0]=vx -> x[0]
    # y[1]=qz -> x[2]
    # y[2]=qw -> x[3]
    # y[3]=wz -> x[4]
    idx_x = torch.tensor([0, 2, 3, 4], device=mu_x.device)
    idx_y = torch.tensor([0, 1, 2, 3], device=mu_x.device)

    P = sigma_x**2
    R = sigma_y**2

    Px = P[:, idx_x]  # [B,4]
    Ry = R[:, idx_y]  # [B,4]

    K = Px / (Px + Ry + 1e-9)  # [B,4] elementwise gains

    mu_corr = mu_x.clone()
    mu_corr[:, idx_x] = mu_x[:, idx_x] + K * (y_meas - mu_y)

    # enforce nonholonomic vy=0
    mu_corr[:, 1] = 0.0

    # renormalize quaternion in corrected state
    q = mu_corr[:, 2:4]
    q = normalize_planar_quat(q)
    q = canonicalize_planar_quat(q)
    mu_corr[:, 2:4] = q

    return mu_corr



def measurement_update_static_alpha(mu_x, sigma_x, y_meas, alpha=0.99):
    """
    Static-alpha fusion (complementary-filter style).

    Latent: x = [vx, vy, qz, qw, wz]     shape [B,5]
    Meas:   y = [vx, qz, qw, wz]         shape [B,4]

    alpha in [0,1]:
      alpha -> 1.0  : trust prediction more
      alpha -> 0.0  : trust measurement more

    Returns:
      mu_corr:    [B,5]
      sigma_corr: [B,5]
    """

    # indices in latent corresponding to measurement components
    idx_x = torch.tensor([0, 2, 3, 4], device=mu_x.device)

    # --- Mean fusion ---
    mu_corr = mu_x.clone()
    mu_corr[:, idx_x] = alpha * mu_x[:, idx_x] + (1.0 - alpha) * y_meas

    # enforce nonholonomic vy = 0
    mu_corr[:, 1] = 0.0

    # renormalize quaternion in corrected state
    q = mu_corr[:, 2:4]
    q = normalize_planar_quat(q)
    q = canonicalize_planar_quat(q)
    mu_corr[:, 2:4] = q

    # --- Std fusion ---
    # You need an uncertainty for the measurement. With static-alpha fusion,
    # a simple consistent choice is to treat the measurement noise as fixed.
    #
    # If you don't have sigma_meas, a practical default is:
    #   sigma_meas = sigma_x[:, idx_x]  (same scale)  OR
    #   sigma_meas = constant per channel
    #
    # Here we use a constant measurement sigma (tunable).
    sigma_meas = torch.tensor([0.03, 0.013, 0.013, 0.0035], device=mu_x.device).unsqueeze(0)  # [1,4]
    sigma_meas = sigma_meas.expand(mu_x.shape[0], -1)  # [B,4]

    sigma_corr = sigma_x.clone()

    # Combine variances under convex mixture assumption:
    # Var(alpha*A + (1-alpha)*B) = alpha^2 Var(A) + (1-alpha)^2 Var(B)
    sigma_corr[:, idx_x] = torch.sqrt(
        (alpha ** 2) * (sigma_x[:, idx_x] ** 2) +
        ((1.0 - alpha) ** 2) * (sigma_meas ** 2) +
        1e-9
    )

    # keep vy uncertainty small (optional)
    sigma_corr[:, 1] = 1e-3

    # quat uncertainty clamp (optional, keeps it sane)
    sigma_corr[:, 2:4] = torch.clamp(sigma_corr[:, 2:4], 1e-3, 0.5)

    return mu_corr, sigma_corr



# ============================================================
# Sampling + training step for measurement model
# ============================================================

def sample_batch_measurement(replay_buffer, batch_size):
    if len(replay_buffer) < batch_size:
        return None, None

    batch = random.sample(replay_buffer, batch_size)
    sample_low = torch.cat([b[0] for b in batch], dim=0)  # [B,13]

    # Transition input is prev_low(5) + ctrl(3) => [B,8]
    prev_low = sample_low[:, 0:5]
    ctrl = sample_low[:, 5:8]
    batch_inputs = torch.cat([prev_low, ctrl], dim=-1)    # [B,8]

    # Measurement target is next_low subset: [vx, qz, qw, wz]
    next_low = sample_low[:, 8:13]                        # [B,5] = [vx, vy, qz, qw, wz]
    vx = next_low[:, 0:1]
    qzqw = next_low[:, 2:4]
    wz = next_low[:, 4:5]

    qzqw = normalize_planar_quat(qzqw)
    qzqw = canonicalize_planar_quat(qzqw)

    batch_targets = torch.cat([vx, qzqw, wz], dim=-1)      # [B,4]
    return batch_inputs, batch_targets

def train_step_measurement(transition_model, measurement_model, meas_optimizer, replay_buffer, batch_size):
    """
    Mirrors your train_step() structure but trains measurement_model instead.

    - transition_model is not updated (pretrained); it provides mu_x, sigma_x
    - measurement_model predicts mu_y, sigma_y for y=[vx, qz, qw, wz]
    """
    measurement_model.train()

    batch_inputs, batch_targets = sample_batch_measurement(replay_buffer, batch_size)
    if batch_inputs is None:
        return None, None, None, None

    # Predict latent next-state from transition (frozen)
    transition_model.eval()
    with torch.no_grad():
        mu_x, sigma_x = transition_model(batch_inputs)  # [B,5], [B,5]

    # Predict measurement from latent
    # measurement_model expected signature: (mu_x, sigma_x) -> (mu_y, sigma_y)
    mu_y, sigma_y = measurement_model(mu_x.detach(), sigma_x.detach())  # [B,4], [B,4]

    # ========================================================
    # Training loss: NLL from independent Normal
    # ========================================================
    nll_loss = gaussian_nll(batch_targets, mu_y, sigma_y)

    # Backprop (ONLY measurement)
    meas_optimizer.zero_grad()
    nll_loss.backward()
    torch.nn.utils.clip_grad_norm_(measurement_model.parameters(), 5.0)
    meas_optimizer.step()

    # ========================================================
    # Reporting metrics (not used for training)
    # ========================================================
    Pz = torch.diag_embed(sigma_y ** 2)
    RMSE, RMSE_std = compute_RMSE(batch_targets, mu_y)
    reported_NLL = compute_avg_nll(batch_targets, mu_y, Pz)

    return RMSE.detach(), RMSE_std.detach(), reported_NLL.detach(), nll_loss.detach()

# ============================================================
#  ROS2 NODE
# ============================================================

class DGPSSMOdometryEstimation(Node):
    def __init__(self):
        super().__init__('dkl_gp_odometry_estimation_node')

        # Internal buffers
        self.internal_counter = 0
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
        self.declare_parameter('transition_model_path', '/home/devin1126/dev_ws/src/dgp_ssm_localization/dgp_ssm_localization/dkl_gp_transition_model.pth')
        self.declare_parameter('measurement_model_path', '')
        self.declare_parameter('use_measurement_update', True)

        learning_rate = float(self.get_parameter('learning_rate').value)
        self.time_step = 1.0 / float(self.get_parameter('dkl_gp_odom_rate').value)
        weight_decay = float(self.get_parameter('weight_decay').value)
        data_dir = self.get_parameter('data_dir').value
        transition_model_path = self.get_parameter('transition_model_path').value
        measurement_model_path = self.get_parameter('measurement_model_path').value
        self.use_measurement_update = bool(self.get_parameter('use_measurement_update').value)

        self.batch_size = int(self.get_parameter('batch_size').value)
        self.iters_before_optimize = int(self.get_parameter('iters_before_optimize').value)
        self.max_buffer_size = int(self.get_parameter('max_buffer_size').value)

        # Subscribers
        self.twist_sub = self.create_subscription(
            TwistWithCovarianceStamped, 'wheel_twist', self.twist_listener_callback, 10)
        self.wheel_sub = self.create_subscription(
            WheelVels, 'wheel_vels', self.wheel_listener_callback, 10)
        self.imu_sub = self.create_subscription(
            Imu, 'imu_data', self.imu_listener_callback, 10)
        self.ukf_odom_sub = self.create_subscription(
            Odometry, 'ukf_odometry', self.ukf_listener_callback, 10)
        self.initialpose_sub = self.create_subscription(
            PoseWithCovarianceStamped, 'initialpose', self.initialpose_callback, 10)

        # Publisher
        self.odom_pub = self.create_publisher(Odometry, 'dkl_gp_odometry', 20)

        # Timer
        self.create_timer(self.time_step, self.odometry_publisher_callback)

        # =====================================================
        # Models
        # =====================================================

        # Transition model (pretrained, frozen)
        self.transition = DKLGPTransitionModel(
            input_dim=8,
            output_dim=5,
            feature_dim=32,
            hidden_dim=64,
            dropout=0.1
        )

        if len(transition_model_path) == 0:
            raise RuntimeError("transition_model_path must be provided (pretrained transition required).")

        loaded = torch.load(transition_model_path, map_location='cpu')
        if isinstance(loaded, dict) and 'model_state_dict' in loaded:
            self.transition.load_state_dict(loaded['model_state_dict'])
        else:
            # in case you saved raw state_dict
            self.transition.load_state_dict(loaded)
        self.get_logger().info(f"Loaded TRANSITION weights from {transition_model_path}")

        # Freeze transition params
        for p in self.transition.parameters():
            p.requires_grad_(False)

        # Measurement model (trainable)
        # Expected to output y=[vx, qz, qw, wz] => meas_dim=4
        self.measurement = DKLGPMeasurementModel(
            latent_dim=5,
            meas_dim=4,
            feature_dim=32,
            hidden_dim=64,
            dropout=0.05,
            use_latent_sigma=True
        )

        if len(measurement_model_path) > 0:
            self.train_mode = False
            meas_loaded = torch.load(measurement_model_path, map_location='cpu')
            if isinstance(meas_loaded, dict) and 'measurement_state_dict' in meas_loaded:
                self.measurement.load_state_dict(meas_loaded['measurement_state_dict'])
            else:
                self.measurement.load_state_dict(meas_loaded)
            self.get_logger().info(f"Loaded MEASUREMENT weights from {measurement_model_path}")
        else:
            self.train_mode = True
            self.get_logger().info("No measurement model path provided; training measurement from scratch.")

        self.meas_optimizer = torch.optim.AdamW(
            self.measurement.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
            amsgrad=True
        )

        # Replay buffer
        self.replay_buffer = deque(maxlen=self.max_buffer_size)
        self.purge_threshold = 100000

        # Load offline samples if enabled (recommended for faster convergence)
        if bool(self.get_parameter('load_samples_from_csvs').value):
            low, high = load_samples_from_csvs(data_dir=data_dir, time_step=self.time_step)
            for i in range(low.shape[0]):
                self.replay_buffer.append((low[i].unsqueeze(0), high[i].unsqueeze(0)))
            self.get_logger().info(f"Loaded offline samples into replay buffer: {low.shape}")

        # Pose initialization
        self.curr_pose = None
        self.pose_update_freq = 100

        self.get_logger().info("DGP-SSM odometry node initialized (Transition frozen + Measurement trained).")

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
        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y

        q = msg.pose.pose.orientation
        quat = torch.tensor([q.x, q.y, q.z, q.w], dtype=torch.float32)

        self.curr_pose = torch.tensor([x, y], dtype=torch.float32)
        self.prev_odom_low['orientation'] = [quat[2].item(), quat[3].item()]
        self.prev_odom_high['orientation'] = [quat[2].item(), quat[3].item()]
        self.internal_counter = 0

        self.get_logger().info(
            f"[INITIALPOSE] Pose reset to x={x:.3f}, y={y:.3f}, yaw_quat=({quat[2]:.3f}, {quat[3]:.3f})"
        )

    # ============================================================
    # MAIN ODOMETRY LOOP
    # ============================================================

    def odometry_publisher_callback(self):
        # Check that we have required data
        if self.twist_msg is None or self.imu_msg is None or self.ground_truth_msg is None:
            self.get_logger().info('Waiting for all odometry data to be available...')
            return

        # Update pose periodically using UKF pose (bootstrapping)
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

        # Previous LF/HF state vectors (5)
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

        # Control (3)
        additional_control = torch.tensor(
            [self.time_step] +
            self.prev_odom_low['left_wheel_velocity'] +
            self.prev_odom_low['right_wheel_velocity'],
            dtype=torch.float32
        )

        # Pack samples into replay buffer
        sample_low = torch.cat((prev_state_vec_low, additional_control, next_state_vec_low), dim=0).unsqueeze(0)   # [1,13]
        sample_high = torch.cat((prev_state_vec_high, additional_control, next_state_vec_high), dim=0).unsqueeze(0) # [1,13]
        self.replay_buffer.append((sample_low, sample_high))

        # Purge if buffer full
        if len(self.replay_buffer) == self.max_buffer_size:
            self.get_logger().info(f"Purging {self.purge_threshold} oldest tensors from replay buffer...")
            for _ in range(self.purge_threshold):
                self.replay_buffer.popleft()

        # =====================================================
        # Inference: Transition -> Measurement -> (Optional) Update
        # =====================================================

        input_vec = torch.cat([prev_state_vec_low, additional_control], dim=0).unsqueeze(0)  # [1,8]
        self.transition.eval()
        self.measurement.eval()

        with torch.no_grad():
            mu_x, sigma_x = self.transition(input_vec)              # [1,5]
            mu_y, sigma_y = self.measurement(mu_x, sigma_x)         # [1,4] = [vx,qz,qw,wz]

            # Build actual measurement from sensors at this step (y = [vx,qz,qw,wz])
            y_meas = torch.tensor(
                [[
                    self.twist_msg.twist.twist.linear.x,
                    self.imu_msg.orientation.z,
                    self.imu_msg.orientation.w,
                    self.imu_msg.angular_velocity.z
                ]],
                dtype=torch.float32
            )

            # normalize/canonicalize measured planar quaternion
            y_q = y_meas[:, 1:3]
            y_q = normalize_planar_quat(y_q)
            y_q = canonicalize_planar_quat(y_q)
            y_meas[:, 1:3] = y_q

            # Optionally correct latent prediction using innovation
            if self.use_measurement_update:
                mu_x_corr, sigma_corr = measurement_update_static_alpha(mu_x, sigma_x, y_meas, alpha=0.8)
            else:
                mu_x_corr = mu_x

        # Use corrected state for integration + publishing
        vx_hat = mu_x_corr[0, 0].item()
        vy_hat = 0.0  # nonholonomic constraint
        qz_hat = mu_x_corr[0, 2].item()
        qw_hat = mu_x_corr[0, 3].item()
        wz_hat = mu_x_corr[0, 4].item()

        pred_velocity = torch.tensor([vx_hat, vy_hat], dtype=torch.float32)
        pred_quat = torch.tensor([0.0, 0.0, qz_hat, qw_hat], dtype=torch.float32)
        pred_quat = pred_quat / (torch.norm(pred_quat) + 1e-9)

        self.curr_pose = runge_kutta_4(self.curr_pose, pred_velocity, pred_quat, self.time_step)

        # =====================================================
        # TRAINING: Measurement model optimization ONLY
        # =====================================================
        if self.internal_counter % self.iters_before_optimize == 0 and self.internal_counter > 0:
            RMSE, RMSE_std, reported_NLL, nll_loss = train_step_measurement(
                self.transition,
                self.measurement,
                self.meas_optimizer,
                self.replay_buffer,
                self.batch_size
            )

            if RMSE is not None:
                self.get_logger().info(
                    f"[MEAS TRAIN] Step {self.extra_counter}: "
                    f"RMSE={RMSE:.6f}, "
                    f"RMSE_std={RMSE_std:.6f}, "
                    f"Reported NLL={reported_NLL:.6f}, "
                    f"Train NLL={nll_loss:.6f}"
                )
                self.rmse_array.append(RMSE.item())
                self.nll_array.append(reported_NLL.item())
                self.extra_counter += 1

        # =====================================================
        # Publish odometry
        # =====================================================
        pred_msg = Odometry()
        pred_msg.header.stamp = self.get_clock().now().to_msg()
        pred_msg.header.frame_id = 'odom'
        pred_msg.child_frame_id = 'base_link'

        pred_msg.pose.pose.position.x = float(self.curr_pose[0].item())
        pred_msg.pose.pose.position.y = float(self.curr_pose[1].item())
        pred_msg.pose.pose.position.z = 0.0

        pred_msg.pose.pose.orientation.z = qz_hat
        pred_msg.pose.pose.orientation.w = qw_hat

        pred_msg.twist.twist.linear.x = vx_hat
        pred_msg.twist.twist.linear.y = 0.0
        pred_msg.twist.twist.angular.z = wz_hat

        self.odom_pub.publish(pred_msg)

        # Update "previous" for next cycle
        self.prev_odom_low['twist_x'] = [odom_low['twist_x'][0]]
        self.prev_odom_low['twist_y'] = [odom_low['twist_y'][0]]
        self.prev_odom_low['orientation'] = [odom_low['orientation'][0], odom_low['orientation'][1]]
        self.prev_odom_low['thetadot'] = [odom_low['thetadot'][0]]
        self.prev_odom_low['left_wheel_velocity'] = [odom_low['left_wheel_velocity'][0]]
        self.prev_odom_low['right_wheel_velocity'] = [odom_low['right_wheel_velocity'][0]]

        self.prev_odom_high['twist_x'] = [odom_high['twist_x'][0]]
        self.prev_odom_high['twist_y'] = [odom_high['twist_y'][0]]
        self.prev_odom_high['orientation'] = [odom_high['orientation'][0], odom_high['orientation'][1]]
        self.prev_odom_high['thetadot'] = [odom_high['thetadot'][0]]

        self.internal_counter += 1


# ============================================================
# MAIN
# ============================================================

def main(args=None):
    node = None
    try:
        rclpy.init(args=args)
        node = DGPSSMOdometryEstimation()
        rclpy.spin(node)
        rclpy.shutdown()

    except KeyboardInterrupt:
        if node is None:
            return

        print("Keyboard interrupt received. Saving results...")

        if node.train_mode:
            plt.figure(figsize=(12, 5))
            plt.subplot(1, 2, 1)
            plt.plot(node.rmse_array, '-ro')
            plt.title('RMSE Convergence Dynamics (Measurement Model)')
            np.save(
                '/home/devin1126/dev_ws/src/dgp_ssm_localization/dgp_ssm_localization/meas_rmse_array.npy',
                np.array(node.rmse_array)
            )

            plt.subplot(1, 2, 2)
            plt.plot(node.nll_array, '-bo')
            plt.title('Reported NLL Convergence Dynamics (Measurement Model)')
            np.save(
                '/home/devin1126/dev_ws/src/dgp_ssm_localization/dgp_ssm_localization/meas_nll_array.npy',
                np.array(node.nll_array)
            )
            plt.tight_layout()
            plt.savefig(
                '/home/devin1126/dev_ws/src/dgp_ssm_localization/dgp_ssm_localization/meas_rmse_nll_plot.png'
            )
            print("Plot saved.")

            # Save measurement model (and transition pointer info)
            save_path = '/home/devin1126/dev_ws/src/dgp_ssm_localization/dgp_ssm_localization/dkl_gp_measurement_model.pth'
            torch.save({
                "measurement_state_dict": node.measurement.state_dict(),
            }, save_path)
            print(f"Measurement model saved: {save_path}")
        else:
            print("Node was not in training mode; no results to save.")


if __name__ == '__main__':
    main()
