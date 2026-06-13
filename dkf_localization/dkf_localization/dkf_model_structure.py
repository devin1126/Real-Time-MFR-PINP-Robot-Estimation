import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import MultivariateNormal
from math import sqrt


# =======================
# Combine latent predictions (unchanged)
# =======================
def combine_latent_predictions(mu_predicted, cov_predicted, mu_q_phi, cov_q_phi):
    # Gaussian fusion of two latent distributions
    z_mean = (
        (cov_predicted @ torch.linalg.inv(cov_predicted + cov_q_phi))
        @ mu_q_phi.unsqueeze(-1)
        + (cov_q_phi @ torch.linalg.inv(cov_predicted + cov_q_phi))
        @ mu_predicted.unsqueeze(-1)
    ).squeeze(-1)

    P_z = cov_predicted @ torch.linalg.inv(cov_predicted + cov_q_phi)

    # PSD + symmetry fix
    scale_term = 1.1 * torch.ones([P_z.shape[0], 6], device=P_z.device)
    P_z = 0.5 * (P_z + P_z.transpose(-2, -1))
    min_eigen = torch.min(torch.linalg.eigvals(P_z).to(torch.float32))
    if min_eigen < 0:
        P_z -= min_eigen * torch.diag_embed(scale_term)

    return MultivariateNormal(loc=z_mean, covariance_matrix=P_z)


# =======================
# Covariance Conversion (safety projection)
# =======================
def convert2cov(mat, state_dim=5, scale_val=2.0):
    scale_term = scale_val * torch.ones([mat.shape[0], state_dim], device=mat.device)
    mat = 0.5 * (mat + mat.transpose(-2, -1))
    min_eigen = torch.min(torch.linalg.eigvals(mat).real)
    if min_eigen < 0:
        mat -= min_eigen * torch.diag_embed(scale_term)
    return mat


# =======================
# Gated Residual Encoder (replaces self-attention encoder)
# =======================
class GatedResidualEncoder(nn.Module):
    """
    Simpler, more stable encoder:
    - Input: [B, input_dim]
    - Output: [B, hidden_dim]
    Uses gated residual MLP blocks to improve generalization.
    """

    def __init__(self, input_dim, hidden_dim=128, num_layers=3, dropout=0.1):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, hidden_dim)

        self.layers = nn.ModuleList()
        self.gates = nn.ModuleList()
        self.norms = nn.ModuleList()

        for _ in range(num_layers):
            self.layers.append(
                nn.Sequential(
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.SiLU(),          # smoother than ReLU
                    nn.Dropout(dropout),
                )
            )
            self.gates.append(nn.Linear(hidden_dim, hidden_dim))
            self.norms.append(nn.LayerNorm(hidden_dim))

    def forward(self, x):
        # x: [B, input_dim]
        h = self.input_proj(x)  # [B, hidden_dim]

        for layer, gate, norm in zip(self.layers, self.gates, self.norms):
            transformed = layer(h)                # [B, hidden_dim]
            gate_val = torch.sigmoid(gate(h))     # [B, hidden_dim]
            h = norm(h + gate_val * transformed)  # gated residual

        return h  # [B, hidden_dim]


# =======================
# DKF Component Modules (Q, R, transition, measurement)
# =======================
class ProcessNoiseNet(nn.Module):
    """
    Predicts process noise covariance Q_k using low-rank approximation:
      Q_k = diag(sigma_diag) + U U^T
    """
    def __init__(self, latent_size, hidden_size, control_size,
                 feature_dim=64, num_layers=2, num_heads=4, dropout=0.1,
                 rank=1):
        super().__init__()
        input_dim = latent_size + control_size + 1
        # feature_dim & num_heads kept only for signature compatibility
        self.encoder = GatedResidualEncoder(
            input_dim=input_dim,
            hidden_dim=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
        )
        self.latent_size = latent_size
        self.rank = rank
        self.fc_out = nn.Linear(hidden_size, latent_size + latent_size * rank)

    def forward(self, z_prev, u, dt):
        x = torch.cat((z_prev, u, dt), dim=1)  # [B, latent+control+1]
        h = self.encoder(x)
        out = self.fc_out(h)                  # [B, d + d*r]

        B = out.size(0)
        d = self.latent_size

        diag_raw = out[:, :d]
        low_rank_raw = out[:, d:]            # [B, d*r]

        sigma_diag = F.softplus(diag_raw) + 1e-4  # [B, d]
        U = low_rank_raw.view(B, d, self.rank)    # [B, d, r]

        Q_k = torch.diag_embed(sigma_diag) + torch.matmul(U, U.transpose(-1, -2))
        return Q_k                             # [B, d, d]


class MeasurementNoiseNet(nn.Module):
    """
    Predicts measurement noise covariance R_k using low-rank approximation:
      R_k = diag(sigma_diag) + U U^T
    """
    def __init__(self, latent_size, hidden_size, observed_size,
                 feature_dim=64, num_layers=2, num_heads=4, dropout=0.1,
                 rank=1):
        super().__init__()
        input_dim = latent_size
        self.encoder = GatedResidualEncoder(
            input_dim=input_dim,
            hidden_dim=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
        )
        self.observed_size = observed_size
        self.rank = rank
        self.fc_out = nn.Linear(hidden_size, observed_size + observed_size * rank)

    def forward(self, z_next):
        h = self.encoder(z_next)
        out = self.fc_out(h)                 # [B, m + m*r]

        B = out.size(0)
        d = self.observed_size

        diag_raw = out[:, :d]
        low_rank_raw = out[:, d:]           # [B, d*r]

        sigma_diag = F.softplus(diag_raw) + 1e-4
        U = low_rank_raw.view(B, d, self.rank)

        R_k = torch.diag_embed(sigma_diag) + torch.matmul(U, U.transpose(-1, -2))
        return R_k                           # [B, m, m]


class DirectTransitionNet(nn.Module):
    """
    Transition model:
      p(z_{k+1} | z_k, u_k, dt) = N(z_pred, P_pred)
    Uses Q_k as base process covariance plus learned diagonal inflation.
    """
    def __init__(self, latent_size, control_size, hidden_size,
                 feature_dim=64, num_layers=2, num_heads=4, dropout=0.1):
        super().__init__()
        input_dim = latent_size + control_size + 1
        self.encoder = GatedResidualEncoder(
            input_dim=input_dim,
            hidden_dim=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
        )
        self.fc_out = nn.Linear(hidden_size, 2 * latent_size)
        self.latent_size = latent_size

    def forward(self, prev_z, u, dt, Q_k):
        x = torch.cat((prev_z, u, dt), dim=1)   # [B, d+control+1]
        h = self.encoder(x)
        out = self.fc_out(h)

        z_pred = out[:, :self.latent_size]      # mean
        log_sigma = out[:, self.latent_size:]   # extra diag noise

        diag_extra = torch.diag_embed(F.softplus(log_sigma) + 1e-4)
        P_pred = Q_k + diag_extra               # base Q + extra diag

        return MultivariateNormal(loc=z_pred, covariance_matrix=P_pred)


class DirectMeasurementNet(nn.Module):
    """
    Measurement model:
      p(x_k | z_k) = N(x_pred, R_pred)
    Uses R_k as base measurement covariance plus learned diagonal inflation.
    """
    def __init__(self, latent_size, hidden_size, observed_size,
                 feature_dim=64, num_layers=2, num_heads=4, dropout=0.1):
        super().__init__()
        input_dim = latent_size
        self.encoder = GatedResidualEncoder(
            input_dim=input_dim,
            hidden_dim=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
        )
        self.fc_out = nn.Linear(hidden_size, 2 * observed_size)
        self.observed_size = observed_size

    def forward(self, z_k, R_k):
        h = self.encoder(z_k)
        out = self.fc_out(h)

        x_pred = out[:, :self.observed_size]    # mean
        log_sigma = out[:, self.observed_size:]

        diag_extra = torch.diag_embed(F.softplus(log_sigma) + 1e-4)
        R_pred = R_k + diag_extra               # base R + extra diag

        return MultivariateNormal(loc=x_pred, covariance_matrix=R_pred)


# =======================
# Deep Kalman Filter (with more standard EKF update)
# =======================
class DeepKalmanFilter(nn.Module):
    def __init__(
        self,
        hidden_size=128,
        observed_size=5,
        latent_size=5,
        control_size=2,
        batch_size=1000,
        feature_dim=64,
        num_layers=2,
        num_heads=4,
        dropout=0.1,
        rank_Q=1,
        rank_R=1,
    ):
        super().__init__()
        self.latent_size = latent_size
        self.observed_size = observed_size
        self.batch_size = batch_size

        self.transition_net = DirectTransitionNet(
            latent_size, control_size, hidden_size,
            feature_dim=feature_dim, num_layers=num_layers,
            num_heads=num_heads, dropout=dropout,
        )
        self.measurement_net = DirectMeasurementNet(
            latent_size, hidden_size, observed_size,
            feature_dim=feature_dim, num_layers=num_layers,
            num_heads=num_heads, dropout=dropout,
        )
        self.compute_Q_k = ProcessNoiseNet(
            latent_size, hidden_size, control_size,
            feature_dim=feature_dim, num_layers=num_layers,
            num_heads=num_heads, dropout=dropout,
            rank=rank_Q,
        )
        self.compute_R_k = MeasurementNoiseNet(
            latent_size, hidden_size, observed_size,
            feature_dim=feature_dim, num_layers=num_layers,
            num_heads=num_heads, dropout=dropout,
            rank=rank_R,
        )

        print("DeepKalmanFilter with gated residual encoders + low-rank Q/R initialized")

    def _finite_difference_jacobian(self, z, R_k, eps=1e-4):
        """
        Numerically compute Jacobian C_k = ∂h/∂z using finite differences.
        Works with no_grad=True and no gradient tracking.
        """
        B, latent = z.shape
        _, obs = R_k.shape[:2]

        C = torch.zeros(B, obs, latent, device=z.device, dtype=z.dtype)

        # Base prediction
        dist_x = self.measurement_net(z, R_k)
        x_base = dist_x.loc  # [B, obs]

        for j in range(latent):
            z_pert = z.clone()
            z_pert[:, j] += eps

            x_pert = self.measurement_net(z_pert, R_k).loc  # [B, obs]

            # finite difference column j
            C[:, :, j] = (x_pert - x_base) / eps

        return C, x_base, dist_x.covariance_matrix


    # -------- Proper Jacobian: C_k of shape [B, obs_size, latent_size] --------
    def jacobian_observation_model(self, z, R_k, no_grad=False):
        """
        Computes Jacobian ∂h/∂z for measurement model h(z).
        Uses autograd during training and finite-difference during testing.
        """

        if no_grad:
            # Safe numerical Jacobian for inference (z may not require gradients)
            return self._finite_difference_jacobian(z, R_k)

        # -------- Autograd Jacobian (training only) --------
        dist_x_next = self.measurement_net(z, R_k)
        x_pred = dist_x_next.loc
        B, obs_size = x_pred.shape
        latent_size = z.shape[1]

        C = torch.zeros(B, obs_size, latent_size, device=z.device)

        # Ensure gradients enabled
        if not z.requires_grad:
            z = z.clone().detach().requires_grad_(True)

        for i in range(obs_size):
            grad_outputs = torch.zeros_like(x_pred)
            grad_outputs[:, i] = 1.0

            grads = torch.autograd.grad(
                outputs=x_pred,
                inputs=z,
                grad_outputs=grad_outputs,
                retain_graph=True,
                allow_unused=False,
            )[0]

            C[:, i, :] = grads

        return C, x_pred, dist_x_next.covariance_matrix


    def forward(self, latent_transitions, observed_transitions, is_testing=False):
        """
        latent_transitions: [B, >=8]
        observed_transitions: [B, >=13], x_next is taken from [:, 8:].
        """
        # State slices
        z_prev = latent_transitions[:, :self.latent_size]      # [B, 5]
        uu = latent_transitions[:, 6:8]                        # [B, 2]
        dt = latent_transitions[:, 5:6]                        # [B, 1]
        x_next = observed_transitions[:, 8:]                   # [B, 5]

        # -------- Prediction step --------
        Q_k = self.compute_Q_k(z_prev, uu, dt)                 # [B, 5,5]
        dist_z_prior = self.transition_net(z_prev, uu, dt, Q_k)
        z_prior = dist_z_prior.loc                             # [B,5]
        P_z = dist_z_prior.covariance_matrix                   # [B,5,5]

        # Measurement noise based on z_prior
        R_k = self.compute_R_k(z_prior)                        # [B,5,5]

        # -------- Measurement prediction + Jacobian --------
        if is_testing:
            # no_grad=True -> we won't backprop through Jacobian
            with torch.no_grad():
                C_k, x_pred, R_x = self.jacobian_observation_model(z_prior, R_k, no_grad=True)
        else:
            C_k, x_pred, R_x = self.jacobian_observation_model(z_prior, R_k, no_grad=False)

        # C_k: [B, obs, latent]
        # x_pred: [B, obs]
        # R_x: covariance from measurement_net (we keep it for logging; not used in KF equations)

        # -------- EKF-style Kalman update --------
        innovation = x_next - x_pred                           # [B, obs]

        # S = C P C^T + R_k
        # C_k: [B, obs, latent], P_z: [B, latent, latent]
        CP = torch.matmul(C_k, P_z)                            # [B, obs, latent]
        CPCt = torch.matmul(CP, C_k.transpose(-1, -2))         # [B, obs, obs]
        S = CPCt + R_k                                         # [B, obs, obs]

        S_inv = torch.inverse(S)                               # [B, obs, obs]

        # K = P_z C^T S^{-1}
        Ct = C_k.transpose(-1, -2)                             # [B, latent, obs]
        PCt = torch.matmul(P_z, Ct)                            # [B, latent, obs]
        K = torch.matmul(PCt, S_inv)                           # [B, latent, obs]

        # State update
        z_correct = torch.matmul(K, innovation.unsqueeze(-1)).squeeze(-1)  # [B, latent]
        z_post = z_prior + z_correct                           # [B, latent]

        # Covariance update: P = (I - K C) P
        I = torch.eye(self.latent_size, device=P_z.device).unsqueeze(0)    # [1,d,d]
        IKC = I - torch.matmul(K, C_k)                         # [B, d,d]
        P_post = torch.matmul(IKC, P_z)                        # [B, d,d]

        if not is_testing:
            dists = {
                'dist_z_prior': dist_z_prior,
                # we reuse measurement_net output inside jacobian; just store for potential losses
                'dist_x_pred': MultivariateNormal(loc=x_pred, covariance_matrix=R_x),
            }
            return z_post, P_post, x_pred, R_x, dists

        return z_post, P_post, x_pred, R_x
