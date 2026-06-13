import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal, Independent, kl_divergence, MultivariateNormal


# =====================================================================
# Utility: Build Low-Rank Covariance
# Sigma = diag(sigma_diag) + U U^T
# =====================================================================
def build_lowrank_cov(sigma_diag, U):
    """
    sigma_diag: [B, T, D]
    U:          [B, T, D, r]
    returns:
        Sigma: [B, T, D, D]
    """
    B, T, D = sigma_diag.shape
    r = U.shape[-1]

    diag = torch.diag_embed(sigma_diag)                     # [B,T,D,D]
    rank_term = U @ U.transpose(-1, -2)                    # [B,T,D,D]
    Sigma = diag + rank_term

    # Ensure PSD
    eps = 1e-4
    Sigma = Sigma + eps * torch.eye(D, device=Sigma.device).unsqueeze(0).unsqueeze(0)
    return Sigma


# =====================================================================
# Generic MLP
# =====================================================================
class MLP(nn.Module):
    def __init__(
        self,
        input_size,
        output_size,
        hidden_size=128,
        n_hidden_layers=1,
        activation=nn.ReLU(),
        is_bias=True,
        dropout=0,
        aggregate_step=False,
        num_latents=0,
        device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ):
        super().__init__()

        self.device = device
        self.aggregate_step = aggregate_step
        self.activation = activation

        self.to_hidden = nn.Linear(input_size, hidden_size, bias=is_bias).to(device)

        self.linears = nn.ModuleList(
            [
                nn.Linear(hidden_size, hidden_size, bias=is_bias).to(device)
                for _ in range(n_hidden_layers - 1)
            ]
        )

        self.out = nn.Linear(hidden_size, output_size, bias=is_bias).to(device)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        # Latent encoder
        if aggregate_step:
            self.latent_hidden = (hidden_size + num_latents) // 2
            self.pen_layer = nn.Linear(output_size, self.latent_hidden).to(device)
            self.mu_layer = nn.Linear(self.latent_hidden, num_latents).to(device)
            self.log_sigma_layer = nn.Linear(self.latent_hidden, num_latents).to(device)

    def forward(self, x):
        x = x.to(self.device)

        h = self.to_hidden(x)
        h = self.activation(h)
        h = self.dropout(h)

        for ln in self.linears:
            h = self.activation(ln(h))
            h = self.dropout(h)

        out = self.out(h)

        if self.aggregate_step:
            out = out.mean(dim=1)
            h2 = self.pen_layer(out)
            mu = self.mu_layer(h2)
            log_sigma = self.log_sigma_layer(h2)
            return mu, log_sigma

        return out


# =====================================================================
# Self-Attention module
# =====================================================================
class FeatureSelfAttention(nn.Module):
    def __init__(self, embed_dim, num_heads=4):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.ln = nn.LayerNorm(embed_dim)

    def forward(self, x):
        out, _ = self.attn(x, x, x)
        return self.ln(x + out)


# =====================================================================
# LOW-FIDELITY NP (now outputs Multivariate Gaussian)
# =====================================================================
class LowFidelityNP(nn.Module):

    def __init__(self, state_dim, control_dim, R_dim=128,
                 num_heads=4, rank=1, device='cpu'):
        super().__init__()

        self.state_dim = state_dim
        self.control_dim = control_dim
        self.R_dim = R_dim
        self.rank = rank
        self.device = device

        in_dim = state_dim + control_dim + 1

        self.combined_encoder = MLP(in_dim, R_dim, device=device)
        self.self_attn = FeatureSelfAttention(R_dim, num_heads)
        self.query_proj = nn.Linear(control_dim + 1, R_dim)

        # Decoder now outputs:
        #   mu:         state_dim
        #   diag:       state_dim
        #   lowrank U:  state_dim * rank
        self.decoder = MLP(
            2 * R_dim + control_dim + state_dim + 1,
            state_dim + state_dim + state_dim * rank,
            device=device
        )

        # Latent encoding
        self.latent_encoder = MLP(in_dim, R_dim,
                                  aggregate_step=True, num_latents=R_dim,
                                  device=device)

    # ---------------------------
    def latent_path(self, context_x, context_y):
        combined = torch.cat([context_y, context_x], dim=-1)
        mu, log_sigma = self.latent_encoder(combined)
        sigma = 0.9 * torch.sigmoid(log_sigma) + 0.1
        return Normal(mu, sigma)

    # ---------------------------
    def forward(self, query, pred_states, is_testing=False):

        (context_x, context_y), target_x = query
        B, T, _ = target_x.shape

        prior = self.latent_path(context_x, context_y)

        if is_testing:
            z_low = prior.rsample()                            # [B,R]
        else:
            posterior = self.latent_path(target_x, pred_states)
            z_low = posterior.rsample()

        z_low_rep = z_low.unsqueeze(1).repeat(1, T, 1)

        # deterministic representation
        rep = self.combined_encoder(torch.cat([context_y, context_x], dim=-1))
        rep = self.self_attn(rep)

        attn_queries = self.query_proj(target_x)
        A = F.softmax((attn_queries @ rep.transpose(-2, -1)) / (self.R_dim ** 0.5), dim=-1)
        det_rep = A @ rep

        combined = torch.cat([det_rep, z_low_rep, target_x, pred_states], dim=-1)

        out = self.decoder(combined)

        # Extract parameters
        D = self.state_dim
        mu = out[:, :, :D]
        diag = 0.9 * F.softplus(out[:, :, D:2 * D]) + 0.1
        U_raw = out[:, :, 2 * D:]
        U = U_raw.view(B, T, D, self.rank)

        Sigma = build_lowrank_cov(diag, U)

        dist = MultivariateNormal(mu, Sigma)

        if not is_testing:
            kl = kl_divergence(posterior, prior).sum(-1, keepdim=True).repeat(1, T)
            log_prob = dist.log_prob(pred_states)
            return mu, Sigma, log_prob, kl, z_low_rep

        return mu, Sigma, z_low_rep


# =====================================================================
# HIGH-FIDELITY RESIDUAL NP (now Multivariate Gaussian)
# =====================================================================
class ResidualHighFidelityNP(nn.Module):

    def __init__(self, state_dim, control_dim, R_dim=128,
                 rank=1, device='cpu'):
        super().__init__()

        self.state_dim = state_dim
        self.control_dim = control_dim
        self.R_dim = R_dim
        self.rank = rank
        self.device = device

        in_dim = state_dim + control_dim + 1 + R_dim

        self.latent_encoder = MLP(
            in_dim,
            R_dim,
            aggregate_step=True,
            num_latents=R_dim,
            device=device
        )

        # decoder output format:
        # mu (D), diag (D), U_lowrank (D*rank)
        self.decoder = MLP(
            2 * R_dim + control_dim + 1 + state_dim * 2,
            state_dim + state_dim + state_dim * rank,
            device=device
        )


    # ---------------------------
    def latent_path(self, x, y, z_low):
        
        # concat along feature dim; ensure z_low has same sequence length as context_x/context_y
        if z_low.ndim == 2:
            # If z_low is [B, R_dim], broadcast to [B, context_len, R_dim]
            z_low_seq = z_low.unsqueeze(1).repeat(1, x.shape[1], 1)
        else:
            # if z_low [B, T, R], ensure T matches context length; otherwise try to trim/expand as needed
            if z_low.shape[1] != x.shape[1]:
                # If z_low is per-target but we're computing context prior (context_x has smaller T),
                # take the first timestep of z_low per-sample
                z_low_seq = z_low[:, :x.shape[1], :].contiguous()
            else:
                z_low_seq = z_low

        combined = torch.cat([y, x, z_low_seq], dim=-1)
        mu, log_sigma = self.latent_encoder(combined)
        sigma = 0.9 * torch.sigmoid(log_sigma) + 0.1
        return Normal(mu, sigma)

    # ---------------------------
    def forward(self, query, z_low, residual_y, is_testing=False):

        (context_x, context_y), target_x = query
        B, T, _ = target_x.shape

        prior = self.latent_path(context_x, context_y[:, :context_x.shape[1], :], z_low)

        if is_testing:
            z_high = prior.rsample()
        else:
            posterior = self.latent_path(target_x, residual_y, z_low)
            z_high = posterior.rsample()

        z_high_rep = z_high.unsqueeze(1).repeat(1, T, 1)
        z_low_rep = z_low if z_low.ndim == 3 else z_low.unsqueeze(1).repeat(1, T, 1)

        # Decoder
        dec_in = torch.cat([z_high_rep, z_low_rep, target_x, context_y, residual_y], dim=-1)
        out = self.decoder(dec_in)

        D = self.state_dim
        mu = torch.tanh(out[:, :, :D])
        diag = 0.9 * F.softplus(out[:, :, D:2 * D]) + 0.1
        U_raw = out[:, :, 2 * D:]
        U = U_raw.view(B, T, D, self.rank)

        Sigma = build_lowrank_cov(diag, U)
        dist = MultivariateNormal(mu, Sigma)

        if not is_testing:
            kl = kl_divergence(posterior, prior).sum(-1, keepdim=True).repeat(1, T)
            log_prob = dist.log_prob(residual_y)
            return mu, Sigma, log_prob, kl

        return mu, Sigma
