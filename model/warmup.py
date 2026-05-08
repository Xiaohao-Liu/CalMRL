import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torchvision.transforms as transforms
import torchvision.models as models
import math

Z = torch.load('pretrain_promrl_train_feature_inference_feature.pt').cuda() # load the stored features for efficiency

def update_posterior(Z_obs, W_dict, mu_dict, sigma_dict, modality_keys, d_beta):
    """
    Compute posterior q(beta) = N(m, V) given observed modalities.
    Z_obs: dict of observed [N, d]
    Returns: m [N, d_beta], V [d_beta, d_beta] (same for all samples if isotropic prior)
    """
    N = next(iter(Z_obs.values())).size(0)
    device = next(iter(Z_obs.values())).device

    # V = (I + sum_m (1/sigma_m^2) W_m^T W_m)^(-1)
    V_inv = torch.eye(d_beta, device=device)
    for m in modality_keys:
        if Z_obs[m] is not None:
            W = W_dict[m]  # [d, d_beta]
            sigma2 = sigma_dict[m] ** 2
            V_inv += (1.0 / sigma2) * (W.T @ W)
    V = torch.inverse(V_inv)  # [d_beta, d_beta]
    # m_n = V * sum_m (1/sigma_m^2) W_m^T (z_n^m - mu_m)
    m = torch.zeros(N, d_beta, device=device)
    for m_key in modality_keys:
        if Z_obs[m_key] is not None:
            z = Z_obs[m_key]  # [N, d]
            W = W_dict[m_key]  # [d, d_beta]
            mu = mu_dict[m_key]  # [d]
            sigma2 = sigma_dict[m_key] ** 2
            residual = z - mu.unsqueeze(0)  # [N, d]
            m += (1.0 / sigma2) * (residual @ W)  # [N, d_beta]
    m = m @ V.T  # [N, d_beta]

    return m, V


def update_generative_params(Z_obs, m, V, W_dict, mu_dict, sigma_dict, modality_keys, d):
    """
    Update W^m, mu^m, sigma^m for each modality (only using observed data).
    """
    N = m.size(0)
    device = m.device
    W_dict_new = {}
    mu_dict_new = {}
    sigma_dict_new = {}

    E_beta_betaT = (m.T @ m) / N + V  # [d_beta, d_beta], approx average

    for m_key in modality_keys:
        if Z_obs[m_key] is not None:
            z = Z_obs[m_key]  # [N, d]
            # mu^m = mean(z - W m)
            mu = z.mean(dim=0) # - (W_dict[m_key] @ m.T).mean(dim=1)  # rough init; better to iterate
            # But for closed-form update:
            # We'll compute W^m = (sum (z - mu) m^T) (sum E[beta beta^T])^{-1}
            z_centered = z - mu.unsqueeze(0)  # [N, d]
            numerator = z_centered.T @ m  # [d, d_beta]
            W = numerator @ torch.inverse(E_beta_betaT)  # [d, d_beta]

            # sigma^2
            recon_error = z_centered - m @ W.T  # [N, d]
            recon_sq = (recon_error ** 2).sum()
            trace_term = torch.trace(W.T @ W @ V) * N
            sigma2 = (recon_sq + trace_term) / (N * d)
            sigma = torch.sqrt(torch.clamp(sigma2, min=1e-6))

            W_dict_new[m_key] = W.detach()
            mu_dict_new[m_key] = mu.detach()
            sigma_dict_new[m_key] = sigma.detach()
        else:
            # Keep old or init (not updated)
            W_dict_new[m_key] = W_dict[m_key]
            mu_dict_new[m_key] = mu_dict[m_key]
            sigma_dict_new[m_key] = sigma_dict[m_key]

    return W_dict_new, mu_dict_new, sigma_dict_new


import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
import random
import math

# Assume Z is already defined with shape [N, 4, contra_dim]
contra_dim = Z.shape[-1]
modalities = ['v', 'a', 't', 's']
d_beta = contra_dim // 2

# ========== 1. Trainable generative parameters (requires_grad=True) ==========
W = nn.ParameterDict({
    'v': nn.Parameter(torch.randn(contra_dim, d_beta) * 0.01),
    'a': nn.Parameter(torch.randn(contra_dim, d_beta) * 0.01),
    't': nn.Parameter(torch.randn(contra_dim, d_beta) * 0.01),
    's': nn.Parameter(torch.randn(contra_dim, d_beta) * 0.01)
}).cuda()

mu = nn.ParameterDict({
    'v': nn.Parameter(torch.zeros(contra_dim)),
    'a': nn.Parameter(torch.zeros(contra_dim)),
    't': nn.Parameter(torch.zeros(contra_dim)),
    's': nn.Parameter(torch.zeros(contra_dim))
}).cuda()

# Use log_sigma for sigma to avoid negative values
log_sigma = nn.ParameterDict({
    'v': nn.Parameter(torch.zeros(1)),  # init sigma=1
    'a': nn.Parameter(torch.zeros(1)),
    't': nn.Parameter(torch.zeros(1)),
    's': nn.Parameter(torch.zeros(1))
}).cuda()

# ========== 2. E-step: posterior inference (unchanged) ==========
def update_posterior(Z_obs, W_dict, mu_dict, log_sigma_dict, modality_keys, d_beta):
    N = next(iter(Z_obs.values())).size(0)
    device = next(iter(Z_obs.values())).device

    V_inv = torch.eye(d_beta, device=device)
    for m in modality_keys:
        if Z_obs[m] is not None:
            W = W_dict[m]
            sigma2 = torch.exp(2 * log_sigma_dict[m])  # sigma = exp(log_sigma)
            V_inv += (1.0 / sigma2) * (W.T @ W)
    V = torch.inverse(V_inv + 1e-6 * torch.eye(d_beta, device=device))

    m = torch.zeros(N, d_beta, device=device)
    for m_key in modality_keys:
        if Z_obs[m_key] is not None:
            z = Z_obs[m_key]
            W = W_dict[m_key]
            mu_val = mu_dict[m_key]
            sigma2 = torch.exp(2 * log_sigma_dict[m_key])
            residual = z - mu_val.unsqueeze(0)
            m += (1.0 / sigma2) * (residual @ W)
    m = m @ V.T
    return m, V

# ========== 3. Loss function: negative log-likelihood (NLL) ==========
def compute_nll_loss(Z_obs, m, W_dict, mu_dict, log_sigma_dict, modality_keys):
    total_loss = 0.0
    loss_dict = {}
    for k in modality_keys:
        if Z_obs[k] is not None:
            z = Z_obs[k]  # [N, d]
            recon_mean = m @ W_dict[k].T + mu_dict[k].unsqueeze(0)  # [N, d]
            sigma = torch.exp(log_sigma_dict[k])  # scalar
            # NLL for Gaussian: (z - recon)^2 / (2 sigma^2) + 0.5 * log(2 pi sigma^2)
            recon_error = (z - recon_mean) ** 2
            nll = recon_error / (2 * sigma**2) + 0.5 * torch.log(2 * math.pi * sigma**2)
            loss = nll.mean()  # scalar
            loss_dict[k] = loss.item()
            total_loss += loss
    return total_loss, loss_dict

# ========== 4. Data preparation ==========
X = Z  # [N, 4, contra_dim]
dataset = TensorDataset(X)
dataloader = DataLoader(dataset, batch_size=256, shuffle=True)

# ========== 5. Optimizer ==========
params = list(W.values()) + list(mu.values()) + list(log_sigma.values())
optimizer = torch.optim.Adam(params, lr=1e-3)

# ========== 6. Training loop ==========
losses_store = {k: [] for k in modalities}
for epoch in range(3):
    p_bar = tqdm(dataloader)
    for batch in p_bar:
        X_batch = batch[0]  # [B, 4, d]

        # Observed features
        # Set sampling weights for each option
        sampling_weights = [0.1, 0.8, 0.1]  # Adjust these as needed
        # Normalize weights so they sum to 1, and ensure the length matches the sampled modalities
        normalized_weights = [w / sum(sampling_weights) for w in sampling_weights]
        missing_modalities = random.choices(['v', 'a', 's'], weights=normalized_weights, k=2)
        
        full_feats = {
            "v": X_batch[:, 0],
            "a": X_batch[:, 1],
            "t": X_batch[:, 2],
            "s": X_batch[:, 3]
        }
        obs_feats = {k: v for k, v in full_feats.items() if k not in missing_modalities}
        obs_modalities = [k for k in modalities if k not in missing_modalities]
        # E-step: compute posterior q(beta) = N(m, V)
        with torch.no_grad():
            m, V = update_posterior(obs_feats, W, mu, log_sigma, obs_modalities, d_beta)

        # M-step: optimize generative params via Adam
        optimizer.zero_grad()
        total_loss, loss_dict = compute_nll_loss(full_feats, m.detach(), W, mu, log_sigma, modalities)
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)  # prevent explosion
        optimizer.step()

        status = "Epoch: "+str(epoch)+"nll_loss: " + " ".join([f"{k}: {loss_dict[k]:.4f}" for k in modalities])
        p_bar.set_description(status)
        

import os
os.makedirs("../feature_inference", exist_ok=True)
torch.save({"W": W, "mu": mu, "log_sigma": log_sigma}, "../feature_inference/model.pt")
