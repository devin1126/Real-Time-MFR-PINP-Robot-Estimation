import torch
import torch.nn as nn
import torch.nn.functional as F


class GatedResidualFeatureNet(nn.Module):
    """
    Gated Residual Feature Extractor

    - LayerNorm on intermediate states
    - Learnable sigmoid gates modulate residual strength
    - Designed to be stable and fairly lightweight
    """

    def __init__(self, input_dim, feature_dim=64, num_layers=3, dropout=0.05):
        super().__init__()

        self.input_proj = nn.Linear(input_dim, feature_dim)

        self.layers = nn.ModuleList()
        self.gates = nn.ModuleList()
        self.norms = nn.ModuleList()

        for _ in range(num_layers):
            self.layers.append(
                nn.Sequential(
                    nn.Linear(feature_dim, feature_dim),
                    nn.SiLU(),          # smoother than ReLU, often better for regression
                    nn.Dropout(dropout)
                )
            )
            # Gate controlling residual contribution
            self.gates.append(nn.Linear(feature_dim, feature_dim))
            self.norms.append(nn.LayerNorm(feature_dim))

    def forward(self, x):
        # x: [B, input_dim]
        h = self.input_proj(x)  # [B, feature_dim]

        for layer, gate, norm in zip(self.layers, self.gates, self.norms):
            transformed = layer(h)          # [B, feature_dim]
            gate_val = torch.sigmoid(gate(h))
            h = norm(h + gate_val * transformed)

        return h  # [B, feature_dim]


class DKLGPTransitionModel(nn.Module):
    """
    Deep Kernel GP-style transition model with:
      - Input LayerNorm (stabilizes feature scale)
      - Gated Residual feature extractor
      - Separate mean/logvar heads
      - Linear skip from input -> mean (residual dynamics prior)

    Input:  x in R^{B, input_dim}
    Output: mu, sigma in R^{B, output_dim}
    """

    def __init__(self,
                 input_dim=8,
                 output_dim=5,
                 feature_dim=64,
                 hidden_dim=128,
                 dropout=0.05):
        super().__init__()
        self.output_dim = output_dim
        self.input_dim = input_dim

        # Normalization of raw inputs (helps across varying operating regimes)
        self.input_norm = nn.LayerNorm(input_dim)

        # Deep kernel feature extractor
        self.feature_net = GatedResidualFeatureNet(
            input_dim=input_dim,
            feature_dim=feature_dim,
            num_layers=3,
            dropout=dropout
        )

        # Mean head (residual over linear prior)
        self.mean_head = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim)
        )

        # Log-variance head (separate path to avoid over-coupling with mean)
        self.logvar_head = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim)
        )

        # Linear skip: simple linear dynamics prior that the network can refine
        self.linear_mean_skip = nn.Linear(input_dim, output_dim)

    def forward(self, x):
        """
        x: [B, input_dim]
        returns:
            mu:    [B, output_dim]
            sigma: [B, output_dim]  (standard deviations, positive)
        """
        # Normalize input first
        x_norm = self.input_norm(x)          # [B, input_dim]

        # Feature extraction
        features = self.feature_net(x_norm)  # [B, feature_dim]

        # Residual mean prediction
        mean_resid = self.mean_head(features)               # [B, output_dim]
        mean_linear = self.linear_mean_skip(x_norm)         # [B, output_dim]
        mu = mean_linear + mean_resid                       # residual over linear prior

        # Heteroscedastic uncertainty
        log_var = self.logvar_head(features)                # [B, output_dim]
        var = F.softplus(log_var) + 1e-4                    # slightly larger floor than 1e-6
        sigma = torch.sqrt(var)

        return mu, sigma


def _normalize_planar_quat(qz_qw: torch.Tensor, eps: float = 1e-9) -> torch.Tensor:
    return qz_qw / (qz_qw.norm(dim=-1, keepdim=True) + eps)

def _canonicalize_planar_quat(qz_qw: torch.Tensor) -> torch.Tensor:
    # enforce qw >= 0 to remove q <-> -q ambiguity
    qz, qw = qz_qw[..., 0], qz_qw[..., 1]
    sign = torch.where(qw < 0, -1.0, 1.0)
    return torch.stack([qz * sign, qw * sign], dim=-1)

class DKLGPMeasurementModel(nn.Module):
    """
    Learned measurement model:
        input: predicted latent z_hat (mu_x) (optionally concat sigma_x)
        output: mu_y, sigma_y for y = [vx, qz, qw, wz]
    """

    def __init__(self,
                 latent_dim: int = 5,
                 meas_dim: int = 4,
                 feature_dim: int = 32,
                 hidden_dim: int = 64,
                 dropout: float = 0.05,
                 use_latent_sigma: bool = True):
        super().__init__()
        self.use_latent_sigma = use_latent_sigma
        in_dim = latent_dim * 2 if use_latent_sigma else latent_dim
        self.meas_dim = meas_dim

        self.input_norm = nn.LayerNorm(in_dim)

        self.feature = nn.Sequential(
            nn.Linear(in_dim, feature_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(feature_dim, feature_dim),
            nn.SiLU()
        )

        self.linear_skip = nn.Linear(in_dim, meas_dim)
        self.mean_head = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, meas_dim),
        )
        self.logvar_head = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, meas_dim),
        )

        self.bias = nn.Parameter(torch.zeros(meas_dim))

    def forward(self, mu_x: torch.Tensor, sigma_x: torch.Tensor | None = None):
        if self.use_latent_sigma:
            assert sigma_x is not None
            inp = torch.cat([mu_x, sigma_x], dim=-1)
        else:
            inp = mu_x

        inp = self.input_norm(inp)
        feat = self.feature(inp)

        mu = self.linear_skip(inp) + self.mean_head(feat) + self.bias

        # enforce planar quaternion constraints on (qz, qw) which we assume are indices 1,2 in y = [vx,qz,qw,wz]
        q = mu[..., 1:3]
        q = _normalize_planar_quat(q)
        q = _canonicalize_planar_quat(q)
        mu = torch.cat([mu[..., 0:1], q, mu[..., 3:4]], dim=-1)

        log_var = torch.clamp(self.logvar_head(feat), -10.0, 6.0)
        var = F.softplus(log_var) + 1e-4
        sigma = torch.sqrt(var)

        return mu, sigma

