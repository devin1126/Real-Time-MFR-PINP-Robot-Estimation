import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os
import glob
import csv
import math

###   Function to load samples from CSV files   ###
def load_samples_from_csvs(data_dir: str, time_step: float, max_files: int | None = None):
    """
    Read CSV files in data_dir and build paired samples using a 2-row sliding window.
    Returns two tensors: samples_low, samples_high with shapes (N, 2, 8) where the
    8-dim row format is:
      [sampling_rate, left_wheel, right_wheel, twist_x, twist_y, ori_z, ori_w, thetadot]
    For the first row of each pair sampling_rate is 0.0, for the second row it is `time_step`.

    Behavior:
    - Files processed in sorted filename order (oldest first).
    - Each adjacent row pair (row[i], row[i+1]) yields one sample pair.
    - Missing/invalid numeric cells are skipped or filled from last valid value.
    - Non-finite samples are discarded.
    - Returns (samples_low, samples_high) as torch.float32 tensors.
    """

    def _safe_float(val, fallback):
        try:
            v = float(val)
            return v if math.isfinite(v) else fallback
        except Exception:
            return fallback

    data_dir = os.path.expanduser(data_dir)
    pattern = os.path.join(data_dir, '*.csv')
    files = sorted(glob.glob(pattern))
    if max_files is not None:
        files = files[:max_files]

    samples_low = []
    samples_high = []

    # last seen fallbacks across files/rows
    last_left = None
    last_right = None
    last_low_twist_x = 0.0
    last_low_twist_y = 0.0
    last_low_ori_z = 0.0
    last_low_ori_w = 1.0
    last_low_tdot = 0.0
    last_high_twist_x = 0.0
    last_high_twist_y = 0.0
    last_high_ori_z = 0.0
    last_high_ori_w = 1.0
    last_high_tdot = 0.0

    for fname in files:
        try:
            with open(fname, 'r', newline='') as fh:
                reader = list(csv.DictReader(fh))
        except Exception:
            continue

        if len(reader) < 2:
            continue

        for i in range(len(reader) - 1):
            prev = reader[i]
            curr = reader[i + 1]

            # wheels (prefer explicit, fallback to last seen, then 0.0)
            fallback_left = last_left if last_left is not None else 0.0
            fallback_right = last_right if last_right is not None else 0.0
            prev_left = _safe_float(prev.get('wheel_left', prev.get('wheel_left', fallback_left)), fallback_left)
            prev_right = _safe_float(prev.get('wheel_right', prev.get('wheel_right', fallback_right)), fallback_right)
            curr_left = _safe_float(curr.get('wheel_left', prev_left), prev_left)
            curr_right = _safe_float(curr.get('wheel_right', prev_right), prev_right)

            # low-fidelity sources (imu_gz, imu_qz, imu_qw, twist_vx, twist_vy)
            prev_low_twist_x = _safe_float(prev.get('twist_vx', prev.get('twist_vx', last_low_twist_x)), last_low_twist_x)
            prev_low_twist_y = _safe_float(prev.get('twist_vy', prev.get('twist_vy', last_low_twist_y)), last_low_twist_y)
            curr_low_twist_x = _safe_float(curr.get('twist_vx', prev_low_twist_x), prev_low_twist_x)
            curr_low_twist_y = _safe_float(curr.get('twist_vy', prev_low_twist_y), prev_low_twist_y)

            prev_low_ori_z = _safe_float(prev.get('imu_qz', prev.get('im_qz', last_low_ori_z)), last_low_ori_z)
            prev_low_ori_w = _safe_float(prev.get('imu_qw', prev.get('im_qw', last_low_ori_w)), last_low_ori_w)
            curr_low_ori_z = _safe_float(curr.get('imu_qz', curr.get('im_qz', prev_low_ori_z)), prev_low_ori_z)
            curr_low_ori_w = _safe_float(curr.get('imu_qw', curr.get('im_qw', prev_low_ori_w)), prev_low_ori_w)

            prev_low_tdot = _safe_float(prev.get('imu_gz', prev.get('twist_wz', last_low_tdot)), last_low_tdot)
            curr_low_tdot = _safe_float(curr.get('imu_gz', curr.get('twist_wz', prev_low_tdot)), prev_low_tdot)

            # high-fidelity sources (odom_vx, odom_vy, odom_orien_z, odom_orien_w, odom_thetadot)
            prev_high_twist_x = _safe_float(prev.get('odom_vx', prev.get('odom_vx', last_high_twist_x)), last_high_twist_x)
            prev_high_twist_y = _safe_float(prev.get('odom_vy', prev.get('odom_vy', last_high_twist_y)), last_high_twist_y)
            curr_high_twist_x = _safe_float(curr.get('odom_vx', prev_high_twist_x), prev_high_twist_x)
            curr_high_twist_y = _safe_float(curr.get('odom_vy', prev_high_twist_y), prev_high_twist_y)

            prev_high_ori_z = _safe_float(prev.get('odom_orien_z', prev.get('odom_qz', last_high_ori_z)), last_high_ori_z)
            prev_high_ori_w = _safe_float(prev.get('odom_orien_w', prev.get('odom_qw', last_high_ori_w)), last_high_ori_w)
            curr_high_ori_z = _safe_float(curr.get('odom_orien_z', curr.get('odom_qz', prev_high_ori_z)), prev_high_ori_z)
            curr_high_ori_w = _safe_float(curr.get('odom_orien_w', curr.get('odom_qw', prev_high_ori_w)), prev_high_ori_w)

            prev_high_tdot = _safe_float(prev.get('odom_thetadot', prev.get('twist_wz', last_high_tdot)), last_high_tdot)
            curr_high_tdot = _safe_float(curr.get('odom_thetadot', curr.get('twist_wz', prev_high_tdot)), prev_high_tdot)

            # Build numeric rows in required order
            row_prev_low = [
                0.0,                  # sampling rate placeholder for prev row
                prev_left,
                prev_right,
                prev_low_twist_x,
                prev_low_twist_y,
                prev_low_ori_z,
                prev_low_ori_w,
                prev_low_tdot
            ]
            row_curr_low = [
                float(time_step),
                0.0, 0.0,
                curr_low_twist_x,
                curr_low_twist_y,
                curr_low_ori_z,
                curr_low_ori_w,
                curr_low_tdot
            ]

            row_prev_high = [
                0.0,
                prev_left,
                prev_right,
                prev_high_twist_x,
                prev_high_twist_y,
                prev_high_ori_z,
                prev_high_ori_w,
                prev_high_tdot
            ]
            row_curr_high = [
                float(time_step),
                0.0, 0.0,
                curr_high_twist_x,
                curr_high_twist_y,
                curr_high_ori_z,
                curr_high_ori_w,
                curr_high_tdot
            ]

            # Convert to torch and ensure finite
            t1 = torch.tensor(row_prev_low, dtype=torch.float32)
            t2 = torch.tensor(row_curr_low, dtype=torch.float32)
            h1 = torch.tensor(row_prev_high, dtype=torch.float32)
            h2 = torch.tensor(row_curr_high, dtype=torch.float32)

            if not torch.isfinite(t1).all() or not torch.isfinite(t2).all() or not torch.isfinite(h1).all() or not torch.isfinite(h2).all():
                # skip any window with invalid numbers
                continue

            samples_low.append(torch.stack([t1, t2], dim=0))
            samples_high.append(torch.stack([h1, h2], dim=0))

            # update last-seen values
            last_left = curr_left
            last_right = curr_right
            last_low_twist_x = curr_low_twist_x
            last_low_twist_y = curr_low_twist_y
            last_low_ori_z = curr_low_ori_z
            last_low_ori_w = curr_low_ori_w
            last_low_tdot = curr_low_tdot
            last_high_twist_x = curr_high_twist_x
            last_high_twist_y = curr_high_twist_y
            last_high_ori_z = curr_high_ori_z
            last_high_ori_w = curr_high_ori_w
            last_high_tdot = curr_high_tdot

    if len(samples_low) == 0:
        return torch.empty((0, 2, 8), dtype=torch.float32), torch.empty((0, 2, 8), dtype=torch.float32)

    samples_low_t = torch.stack(samples_low, dim=0)   # (N,2,8)
    samples_high_t = torch.stack(samples_high, dim=0) # (N,2,8)

    # Converting tensors to be compatible with DKF model input (N, 13)
    prev_states_low = samples_low_t[:,0,3:]
    curr_states_low = samples_low_t[:,1,3:]
    prev_states_high = samples_high_t[:,0,3:]
    curr_states_high = samples_high_t[:,1,3:]
    sampling_rates = samples_low_t[:,1,0:1]  # (N,1)
    additional_inputs = samples_low_t[:,0,1:3]  # (N,2) left and right wheel velocities

    samples_low_t = torch.cat([prev_states_low, sampling_rates, additional_inputs, curr_states_low], dim=1)     # (N,13)
    samples_high_t = torch.cat([prev_states_high, sampling_rates, additional_inputs, curr_states_high], dim=1)  # (N,13)

    return samples_low_t, samples_high_t


###   Runge-Kutta 4th order integration function   ###
def runge_kutta_4(pose, velocity, quat, dt):
    """
    Perform 4th-order Runge-Kutta integration to update the pose.
    :param pose: Current position as a tensor [x, y].
    :param velocity: Linear velocity as a tensor [vx, vy].
    :param angular_velocity: Angular velocity as a scalar tensor.
    :param dt: Time step for integration.
    :return: Updated pose as a tensor [x, y].
    """
    def dynamics(V, theta):
        return torch.tensor([V*torch.cos(theta), V*torch.sin(theta)])

    V = torch.norm(velocity)
    theta = torch.atan2(quat[0], quat[1])
    k1 = dynamics(V,theta)
    k2 = dynamics(V,theta)
    k3 = dynamics(V,theta)
    k4 = dynamics(V,theta)
    
   # print(f"pose: {pose}, velocity: {velocity}, quat: {quat}, dt: {dt}")
   # print(f"k1: {k1}, k2: {k2}, k3: {k3}, k4: {k4}")
    return pose + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


###  Function that computes the Root Mean Squared Error (RMSE) between target and predicted odometry states  ###
def compute_RMSE(true_state_vecs, pred_state_vecs):
    """
    Compute the batch-averaged sum of RMSEs for each state at the final time step.
    
    Args:
        true_state_vecs (torch.Tensor): Shape (batch_size, state_dim)
        pred_state_vecs (torch.Tensor): Shape (batch_size, state_dim)
    
    Returns:
        float: Scalar RMSE value averaged over the batch.
    """
    # Compute squared error at the final time step
    state_diff_squared = (true_state_vecs - pred_state_vecs) ** 2  # Shape: (batch_size, state_dim)
    
    # RMSE for each state in each sample
    rmse_per_state = torch.sqrt(state_diff_squared)  # Shape: (batch_size, state_dim)

    # Sum RMSE across states for each sample
    summed_rmse_per_sample = torch.sum(rmse_per_state, axis=1)  # Shape: (batch_size,)

    # Compute average and standard deviation of RMSE across the batch
    batch_rmse = torch.mean(summed_rmse_per_sample)
    batch_rmse_std = torch.std(summed_rmse_per_sample)

    return batch_rmse, batch_rmse_std

###  Function that computes the Average Negative Log-Likelihood (NLL) between target and predicted odometry states  ###
def compute_avg_nll(target_y, pred_y, Pz):
    """
    Compute the Average Negative Log-Likelihood (NLL) for a batch of data.

    Args:
    - target_y (torch.Tensor): Ground truth states of shape [batch_size, num_states].
    - pred_y (torch.Tensor): Predicted means of shape [batch_size, num_states].
    - Pz (torch.Tensor): Predicted covariance matrices of shape [batch_size, num_states, num_states].

    Returns:
    - avg_nll (torch.Tensor): Average Negative Log-Likelihood value.
    """

    # Extract variances from the diagonal of the covariance matrices
    var = torch.diagonal(Pz, offset=0, dim1=1, dim2=2)

    # Ensure that variances are positive (avoid numerical issues with zero/negative variances)
    epsilon = 1e-8  # Small value to prevent division by zero
    var = torch.maximum(var, torch.tensor(epsilon, device=var.device))  # Make sure variance is positive

    # Calculate the NLL for each state in the batch
    nll_per_state = 0.5 * torch.log(2 * torch.pi * var) + 0.5 * ((target_y - pred_y) ** 2) / var

    # Compute the average NLL over all samples and states
    avg_nll = torch.mean(nll_per_state)

    return avg_nll


# ============================================================
# TRAINING STEP (UPDATED)
# ============================================================

def sample_batch(replay_buffer, batch_size):

    buffer_size = len(replay_buffer)
    if buffer_size == 0:
        return None, None

    batch_size = min(batch_size, buffer_size)
    idxs = np.random.choice(buffer_size, batch_size, replace=False)

    inputs = []
    targets = []

    for idx in idxs:
        low, high = replay_buffer[idx]
        low = low.squeeze(0)
        high = high.squeeze(0)

        prev_low = low[:5]
        controls = low[5:8]
        next_high = high[8:]

        x = torch.cat([prev_low, controls], dim=0)
        y = next_high

        inputs.append(x.unsqueeze(0))
        targets.append(y.unsqueeze(0))

    return torch.cat(inputs, 0), torch.cat(targets, 0)

def train_step(model, optimizer, replay_buffer, batch_size):

    model.train()
    batch_inputs, batch_targets = sample_batch(replay_buffer, batch_size)
    if batch_inputs is None:
        return None, None, None

    mu, sigma = model(batch_inputs)

    # ========================================================
    # Training loss (unchanged): NLL from independent Normal
    # ========================================================
    dist = torch.distributions.Independent(
        torch.distributions.Normal(mu, sigma),
        1
    )
    nll_loss = -dist.log_prob(batch_targets).mean()

    # Backprop
    optimizer.zero_grad()
    nll_loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
    optimizer.step()

    # ========================================================
    # NEW REPORTING METRICS (not used for training)
    # ========================================================

    # Build diagonal covariance matrix for compute_avg_nll()
    Pz = torch.diag_embed(sigma ** 2)

    # RMSE
    RMSE, RMSE_std = compute_RMSE(batch_targets, mu)

    # Reported NLL (different from training NLL)
    reported_NLL = compute_avg_nll(batch_targets, mu, Pz)

    return RMSE.detach(), RMSE_std.detach(), reported_NLL.detach(), nll_loss.detach()
