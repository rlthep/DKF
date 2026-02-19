"""
dkf_train.py  —  Deep Kalman Filter for HEP Track Reconstruction
=================================================================
Option 2：物理生成模型固定（解析螺旋线），只训练识别网络 q_φ。

架构：
  识别网络 q_φ：BiGRU (hidden=64, layers=2) + per-layer MLP 头
  输入：hits_norm (B,10,2) + x_pos_norm (B,10,1) → (B,10,3)
  输出：μ_t (B,10,5) + L_t lower-triangular (B,10,5,5)
        Σ_t = L_t·L_tᵀ （全协方差，Cholesky 参数化）

生成模型（固定，无参数）：
  转移：p(z_t|z_{t-1}) = N(helix(z_{t-1}; Δx), ε·I)
  发射：p(x_t|z_t) = N(H·z_t, R)  H=[I₂|0₃], R=σ²·I₂
  先验：p(z_1) = N(0, I)

训练目标：
  L = ELBO + λ·L_sup
  ELBO = Σ_t E_q[log p(x_t|z_t)] - β·KL(q||p)
  L_sup = Σ_t ||μ_t - truth_t||² （归一化空间）
  β: 线性 KL 退火 0→1，前 warmup_epochs 个 epoch

使用：
  python dkf_train.py --data_dir ./data --epochs 100
  python dkf_train.py --data_dir ./data --epochs 100 --batch 4096   # 进一步提高 GPU 利用率
  python dkf_train.py --data_dir ./data --eval_only --ckpt best_model.pt

GPU 优化（约 20GB 显存）：
  - CUDA 下默认 batch=2048，提高显存利用率（避免仅用 ~1GB）
  - 默认 AMP (FP16)，可进一步增大 batch
  - 若仍利用率低：--batch 4096 或 8192
  - pin_memory + non_blocking + persistent_workers 减少 CPU-GPU 等待
  - 关闭 AMP：--no_amp；显存不足时：--batch 512

依赖：torch>=2.0, numpy
"""

import os
import sys
import argparse
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# 混合精度（可选，CUDA 下默认开启以省显存、提速）
try:
    from torch.amp import autocast, GradScaler
    _AMP_AVAILABLE = True
except ImportError:
    _AMP_AVAILABLE = False

# ─────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────
B_FIELD   = 1.0      # Tesla, along Z
CHARGE    = 1.0
SIGMA_MEAS = 0.001   # cm
D_STATE    = 5       # latent dimension = physical state dim
D_HIT      = 2       # (y, z) measurement
N_LAYERS   = 10
CHOL_DIM   = D_STATE * (D_STATE + 1) // 2   # 15  (lower-triangular elements)

# Measurement matrix H: selects [y, z] = first 2 dims of state
# H shape: (2, 5)
def make_H(device):
    H = torch.zeros(D_HIT, D_STATE, device=device)
    H[0, 0] = 1.0
    H[1, 1] = 1.0
    return H


# ─────────────────────────────────────────────────────────────────
# Normalization helpers
# ─────────────────────────────────────────────────────────────────

NORM_CENTER_NP = np.array([0.0, 0.0, 0.0, 0.0, 0.998], dtype=np.float32)
NORM_SCALE_NP  = np.array([50.0, 50.0, 0.09, 0.09, 0.004], dtype=np.float32)

def make_norm_tensors(device):
    center = torch.tensor(NORM_CENTER_NP, device=device)
    scale  = torch.tensor(NORM_SCALE_NP,  device=device)
    return center, scale

def denorm_state(z_norm, center, scale):
    """(B,10,5) or (B,5) normalized → physical units"""
    return z_norm * scale + center


# ─────────────────────────────────────────────────────────────────
# Batched helix propagation in PyTorch (NO gradient through physics)
# ─────────────────────────────────────────────────────────────────

@torch.no_grad()
def helix_propagate_batch(states_phys, x_from: float, x_to: float,
                          charge: float = 1.0, Bz: float = 1.0):
    """
    Batched helix propagation.
    states_phys : (B, 5)  in physical units  [y, z, ty, tz, qop]
    x_from, x_to : scalars (Python float)
    Returns : (B, 5) propagated states, invalid entries set to input state.

    Called with torch.no_grad() — physics model is fixed.
    """
    dev = states_phys.device
    y0, z0, ty0, tz0, qop = (states_phys[:, i] for i in range(5))

    p    = 1.0 / (qop.abs() + 1e-12)
    norm = torch.sqrt(1.0 + ty0**2 + tz0**2)
    p_x  = p / norm
    p_y  = p * ty0 / norm
    p_z  = p * tz0 / norm
    p_T  = torch.sqrt(p_x**2 + p_y**2).clamp(min=1e-9)

    R    = 100.0 * p_T / (0.3 * Bz)
    cx   = x_from - R * p_y / p_T
    cy   = y0 + R * p_x / p_T
    a0   = torch.atan2(p_x, p_y)

    delta = ((x_to - cx) / R).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    ac    = torch.acos(delta)

    s1 = R / charge * (a0 - ac)
    s2 = R / charge * (a0 + ac)

    # Pick smallest non-negative arc-length (forward)
    s1_ok = s1 >= -1e-6
    s2_ok = s2 >= -1e-6
    # both ok → min; only s1 → s1; only s2 → s2; neither → s1 (fallback)
    s = torch.where(s1_ok & s2_ok, torch.minimum(s1, s2),
        torch.where(s1_ok, s1,
        torch.where(s2_ok, s2, s1)))

    alpha  = a0 - charge * s / R
    sin_a  = torch.sin(alpha)
    cos_a  = torch.cos(alpha)

    y1  = cy - R * sin_a
    z1  = z0 + s * (p_z / p)

    px_f = charge * sin_a
    py_f = charge * cos_a
    # Guard against near-zero px
    valid_px = px_f.abs() > 1e-9

    denom_px = torch.where(valid_px, px_f, torch.ones_like(px_f))
    ty1 = py_f / denom_px
    # tz1: conserve dz/ds = pz/p, dx/ds = px/p
    # pzop = pz/p = tz0 / sqrt(1 + ty0² + tz0²)   ← 修复：分母加 tz0²
    pzop = tz0 / torch.sqrt(1.0 + ty0**2 + tz0**2)
    tz1 = pzop / denom_px

    out = torch.stack([y1, z1, ty1, tz1, qop], dim=1)
    # Invalid propagation: revert to input state
    out = torch.where(valid_px.unsqueeze(1).expand_as(out), out, states_phys)
    return out


# ─────────────────────────────────────────────────────────────────
# Cholesky utilities
# ─────────────────────────────────────────────────────────────────

def chol_vec_to_matrix(chol_vec, d=D_STATE):
    """
    chol_vec : (B, T, 15) raw network output
    Returns L : (B, T, 5, 5) lower-triangular with positive diagonal.
    """
    B, T, _ = chol_vec.shape
    L = torch.zeros(B, T, d, d, device=chol_vec.device)

    idx = 0
    for i in range(d):
        for j in range(i + 1):
            val = chol_vec[..., idx]
            if i == j:
                # Diagonal: enforce positive via softplus
                L[..., i, j] = F.softplus(val) + 1e-5
            else:
                L[..., i, j] = val
            idx += 1
    return L   # (B, T, 5, 5)


def chol_log_det(L):
    """log|Σ| = 2 * Σ_i log(L_ii).  L: (B,T,5,5). Returns (B,T)."""
    diag = torch.diagonal(L, dim1=-2, dim2=-1)   # (B,T,5)
    return 2.0 * diag.log().sum(dim=-1)           # (B,T)


def chol_trace_over_eps(L, eps):
    """Tr(Σ)/ε = ||L||²_F / ε.  Returns (B,T)."""
    return (L ** 2).sum(dim=(-2, -1)) / eps       # (B,T)


# ─────────────────────────────────────────────────────────────────
# Recognition Network q_φ  (BiGRU + Cholesky MLP head)
# ─────────────────────────────────────────────────────────────────

class RecognitionNet(nn.Module):
    """
    q_φ(z_{1:T} | x_{1:T})
    Input  : (B, T, 3)   hits_norm (y,z) + x_pos_norm
    Output : μ (B,T,5),  chol_vec (B,T,15)
    """
    def __init__(self, hidden=64, gru_layers=2, mlp_hidden=128, dropout=0.1):
        super().__init__()
        self.hidden = hidden

        # Bidirectional GRU
        self.gru = nn.GRU(
            input_size  = D_HIT + 1,        # hits (2) + x_pos (1)
            hidden_size = hidden,
            num_layers  = gru_layers,
            batch_first = True,
            bidirectional = True,
            dropout = dropout if gru_layers > 1 else 0.0,
        )

        gru_out = hidden * 2   # bidirectional → 2H

        # Per-layer MLP head (shared weights across T)
        self.head = nn.Sequential(
            nn.Linear(gru_out, mlp_hidden),
            nn.LayerNorm(mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, mlp_hidden // 2),
            nn.GELU(),
            nn.Linear(mlp_hidden // 2, D_STATE + CHOL_DIM),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        """
        x : (B, T, 3)
        Returns μ (B,T,5), L (B,T,5,5) cholesky, chol_vec (B,T,15)
        """
        h, _ = self.gru(x)            # (B, T, 2H)
        out   = self.head(h)          # (B, T, 5+15)

        mu_norm  = out[..., :D_STATE]            # (B, T, 5)
        chol_vec = out[..., D_STATE:]            # (B, T, 15)
        L        = chol_vec_to_matrix(chol_vec)  # (B, T, 5, 5)

        return mu_norm, L, chol_vec


# ─────────────────────────────────────────────────────────────────
# ELBO + Supervised Loss
# ─────────────────────────────────────────────────────────────────

def compute_loss(mu_norm, L, hits_norm, truth_layers_norm, hit_mask,
                 x_pos, norm_center, norm_scale,
                 beta=1.0, lam=1.0, eps_proc=1e-6):
    """
    Compute training loss = -ELBO + λ·L_sup.

    Args:
        mu_norm          : (B, T, 5)    posterior mean, normalized
        L                : (B, T, 5, 5) Cholesky of posterior cov
        hits_norm        : (B, T, 2)    normalized hits
        truth_layers_norm: (B, T, 5)    normalized truth per layer
        hit_mask         : (B, T)       bool, True = valid hit
        x_pos            : (T,)         layer x positions [cm]
        norm_center, norm_scale: (5,)
        beta             : KL annealing weight
        lam              : supervised loss weight
        eps_proc         : process noise variance ε

    Returns:
        loss (scalar), dict of components
    """
    B, T, _ = mu_norm.shape
    dev = mu_norm.device

    # ── Denormalize mean for physics ────────────────────────────
    mu_phys = denorm_state(mu_norm, norm_center, norm_scale)  # (B,T,5)

    # ── Reconstruction: MSE in normalized space ──────────────────
    # 原始公式含 R_inv_norm = (50/0.001)^2 = 2.5e9，
    # 导致 recon~1e6 >> sup~1e4，量级失衡，梯度被 KL 主导。
    # 修复：直接用归一化空间 MSE，量级 O(1)，与 sup/kl 可比。
    pred_norm  = mu_norm[..., :2]           # (B, T, 2)  predicted y,z
    innov      = hits_norm - pred_norm      # (B, T, 2)  residual
    recon_sq   = (innov ** 2).sum(dim=-1)   # (B, T)

    # Trace 项：E_q[(H·z - H·μ)²] 来自协方差的贡献
    L_sub     = L[..., :2, :]                                          # (B,T,2,5)
    Sigma_sub = L_sub @ L_sub.transpose(-2, -1)                        # (B,T,2,2)
    trace_term = torch.diagonal(Sigma_sub, dim1=-2, dim2=-1).sum(-1)   # (B,T)

    recon_per  = recon_sq + trace_term      # (B,T)  O(1)

    mask_f  = hit_mask.float()
    n_hits  = mask_f.sum(dim=1).clamp(min=1)
    recon   = (recon_per * mask_f).sum(dim=1) / n_hits   # (B,)
    recon_loss = recon.mean()               # 最小化（无负号）

    # ── KL divergence ────────────────────────────────────────────
    # Layer 0: p(z_0) = N(0, I)  (in normalized space)
    # Layer t≥1: p(z_t|z_{t-1}) = N(helix(z_{t-1}), ε·I)
    #            approximation: use μ_{t-1} as z_{t-1}
    kl_list = []

    # ── t=0: KL(N(μ_0,Σ_0) || N(0,I)) in normalized space ──────
    mu0    = mu_norm[:, 0, :]      # (B,5)
    L0     = L[:, 0, :, :]        # (B,5,5)
    log_det_q0 = chol_log_det(L[:, 0:1, :, :]).squeeze(1)  # (B,)
    trace_q0   = (L0 ** 2).sum(dim=(-2,-1))                # (B,) = Tr(Σ₀)
    mu_sq_0    = (mu0 ** 2).sum(dim=-1)                     # (B,)
    kl_0 = 0.5 * (-log_det_q0 - D_STATE + trace_q0 + mu_sq_0)  # (B,)
    kl_list.append(kl_0)

    # ── t=1..T-1: KL(N(μ_t,Σ_t) || N(μ_p_t, ε·I)) ─────────────
    for t in range(1, T):
        # Prior mean: helix propagate μ_{t-1} (physical) to layer t
        mu_prev_phys = mu_phys[:, t-1, :]          # (B,5)
        x_from = float(x_pos[t-1].item() if hasattr(x_pos, 'item') else x_pos[t-1])
        x_to   = float(x_pos[t].item()   if hasattr(x_pos, 'item') else x_pos[t])
        mu_p_phys = helix_propagate_batch(
            mu_prev_phys.detach(), x_from, x_to)    # (B,5)

        # Normalize prior mean
        mu_p_norm = (mu_p_phys - norm_center) / norm_scale  # (B,5)

        mu_t   = mu_norm[:, t, :]   # (B,5)
        L_t    = L[:, t, :, :]      # (B,5,5)

        log_det_q = chol_log_det(L[:, t:t+1, :, :]).squeeze(1)   # (B,)
        frob_sq   = (L_t ** 2).sum(dim=(-2,-1))                    # Tr(Σ_t)
        diff      = mu_t - mu_p_norm                               # (B,5)
        diff_sq   = (diff ** 2).sum(dim=-1)                        # (B,)

        # KL(N(μ_q,Σ_q)||N(μ_p,ε·I))
        # = ½[d·log(ε) - log|Σ_q| - d + Tr(Σ_q)/ε + ||μ_q-μ_p||²/ε]
        # 修复：eps_norm 取 1.0（归一化空间单位方差），Tr(Σ)/ε = Tr(Σ) ~O(1)
        # 再除以 D_STATE 归一化为 per-dimension，与 sup/recon 量级对齐
        eps_norm = eps_proc
        kl_t = 0.5 * (D_STATE * np.log(eps_norm)
                       - log_det_q
                       - D_STATE
                       + frob_sq / eps_norm
                       + diff_sq / eps_norm) / D_STATE   # ← 除以 D_STATE 归一化
        kl_list.append(kl_t)

    kl_all = torch.stack(kl_list, dim=1)    # (B, T)
    kl     = (kl_all * mask_f).sum(dim=1) / n_hits   # (B,)
    kl_loss = kl.mean()

    # ── Supervised loss ─────────────────────────────────────────
    diff_sup = mu_norm - truth_layers_norm          # (B, T, 5)
    sup_per  = (diff_sup ** 2).sum(dim=-1)          # (B, T)
    sup      = (sup_per * mask_f).sum(dim=1) / n_hits   # (B,)
    sup_loss = sup.mean()

    # ── Total loss ───────────────────────────────────────────────
    # 目标量级（修复后）：
    #   recon ≈ O(1e-3)  归一化 MSE（hit 残差）
    #   kl    ≈ O(1)     归一化 KL（per-dim per-step）
    #   sup   ≈ O(1e-3)  归一化 MSE（真值残差）
    # lam=10 使 sup 权重 ~10×，保证均值收敛比协方差快
    elbo_loss = recon_loss + beta * kl_loss
    total     = elbo_loss + lam * sup_loss

    return total, {
        'total':    total.item(),
        'recon':    recon_loss.item(),
        'kl':       kl_loss.item(),
        'sup':      sup_loss.item(),
        'beta':     beta,
    }


# ─────────────────────────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────────────────────────

class TrackDataset(Dataset):
    """Loads pre-generated .npz file."""
    def __init__(self, npz_path):
        d = np.load(npz_path)
        self.hits_norm         = torch.tensor(d['hits_norm'],          dtype=torch.float32)
        self.truth_layers_norm = torch.tensor(d['truth_layers_norm'],  dtype=torch.float32)
        self.truth_x0_norm     = torch.tensor(d['truth_x0_norm'],      dtype=torch.float32)
        self.truth_layers      = torch.tensor(d['truth_layers'],       dtype=torch.float32)
        self.truth_x0          = torch.tensor(d['truth_x0'],           dtype=torch.float32)
        self.hit_mask          = torch.tensor(d['hit_mask'],           dtype=torch.bool)
        self.params            = torch.tensor(d['params'],             dtype=torch.float32)

    def __len__(self):
        return len(self.hits_norm)

    def __getitem__(self, idx):
        return {
            'hits_norm':          self.hits_norm[idx],
            'truth_layers_norm':  self.truth_layers_norm[idx],
            'truth_x0_norm':      self.truth_x0_norm[idx],
            'truth_layers':       self.truth_layers[idx],
            'truth_x0':           self.truth_x0[idx],
            'hit_mask':           self.hit_mask[idx],
            'params':             self.params[idx],
        }


# ─────────────────────────────────────────────────────────────────
# Training & Evaluation utilities
# ─────────────────────────────────────────────────────────────────

def make_input(batch, x_pos_tensor, device, non_blocking=False):
    """
    Construct model input: (B, T, 3) = hits_norm + x_pos_norm
    x_pos_norm = x_pos / 80.0  (detector spans 10~80 cm)
    """
    hits = batch['hits_norm'].to(device, non_blocking=non_blocking)  # (B, T, 2)
    B, T  = hits.shape[:2]
    x_norm = (x_pos_tensor / 80.0).view(1, T, 1).expand(B, T, 1)  # (B,T,1)
    return torch.cat([hits, x_norm], dim=-1)      # (B, T, 3)


def train_epoch(model, loader, optimizer, x_pos, norm_center, norm_scale,
                beta, lam, eps_proc, device, use_amp=False, scaler=None):
    model.train()
    total_loss = 0.0
    comps = {'recon': 0., 'kl': 0., 'sup': 0.}
    x_pos_t = torch.tensor(x_pos, dtype=torch.float32, device=device)
    non_blocking = device.type == 'cuda'

    for batch in loader:
        optimizer.zero_grad(set_to_none=True)   # 略省显存
        x_in = make_input(batch, x_pos_t, device, non_blocking=non_blocking)

        h_norm = batch['hits_norm'].to(device, non_blocking=non_blocking)
        t_norm = batch['truth_layers_norm'].to(device, non_blocking=non_blocking)
        mask   = batch['hit_mask'].to(device, non_blocking=non_blocking)

        if use_amp and scaler is not None:
            with autocast(device_type='cuda', dtype=torch.float16):
                mu_norm, L, _ = model(x_in)
                loss, info = compute_loss(
                    mu_norm, L, h_norm, t_norm, mask,
                    x_pos_t, norm_center, norm_scale,
                    beta=beta, lam=lam, eps_proc=eps_proc)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            mu_norm, L, _ = model(x_in)
            loss, info = compute_loss(
                mu_norm, L, h_norm, t_norm, mask,
                x_pos_t, norm_center, norm_scale,
                beta=beta, lam=lam, eps_proc=eps_proc)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

        total_loss += info['total']
        for k in comps:
            comps[k] += info[k]

    n = len(loader)
    return total_loss / n, {k: v / n for k, v in comps.items()}


@torch.no_grad()
def eval_epoch(model, loader, x_pos, norm_center, norm_scale,
               beta, lam, eps_proc, device, use_amp=False):
    model.eval()
    total_loss = 0.0
    comps = {'recon': 0., 'kl': 0., 'sup': 0.}
    x_pos_t = torch.tensor(x_pos, dtype=torch.float32, device=device)
    non_blocking = device.type == 'cuda'

    for batch in loader:
        x_in = make_input(batch, x_pos_t, device, non_blocking=non_blocking)
        h_norm = batch['hits_norm'].to(device, non_blocking=non_blocking)
        t_norm = batch['truth_layers_norm'].to(device, non_blocking=non_blocking)
        mask   = batch['hit_mask'].to(device, non_blocking=non_blocking)

        if use_amp and device.type == 'cuda':
            with autocast(device_type='cuda', dtype=torch.float16):
                mu_norm, L, _ = model(x_in)
                loss, info = compute_loss(
                    mu_norm, L, h_norm, t_norm, mask,
                    x_pos_t, norm_center, norm_scale,
                    beta=beta, lam=lam, eps_proc=eps_proc)
        else:
            mu_norm, L, _ = model(x_in)
            loss, info = compute_loss(
                mu_norm, L, h_norm, t_norm, mask,
                x_pos_t, norm_center, norm_scale,
                beta=beta, lam=lam, eps_proc=eps_proc)
        total_loss += info['total']
        for k in comps:
            comps[k] += info[k]

    n = len(loader)
    return total_loss / n, {k: v / n for k, v in comps.items()}


@torch.no_grad()
def evaluate_residuals(model, loader, x_pos, norm_center, norm_scale, device):
    """
    Compute residuals and pulls at x=0 and at every detector layer.

    Per-layer sigma (physical units):
        Σ_norm = L · Lᵀ  →  diag(Σ_norm)_p = Σ_k L[p,k]²
        σ_phys_p = sqrt(Σ_norm_pp) × scale_p

    x=0 sigma:
        Numerical Jacobian  F = d(state_x0)/d(state_layer0)
        Σ_x0 = F · Σ₀_phys · Fᵀ
        σ_x0_p = sqrt(Σ_x0_pp)

    Returns
    -------
    dict with keys:
        resid_x0     : list[D_STATE] of 1-D arrays
        pull_x0      : list[D_STATE] of 1-D arrays
        resid_layer  : list[N_LAYERS] of list[D_STATE] of 1-D arrays
        pull_layer   : list[N_LAYERS] of list[D_STATE] of 1-D arrays
        x_pos        : list of x-coordinate strings for plot titles
    """
    model.eval()
    x_pos_t = torch.tensor(x_pos, dtype=torch.float32, device=device)
    N_LAYERS = len(x_pos)
    s_np     = NORM_SCALE_NP                     # (5,)  physical scale

    resid_x0    = [[] for _ in range(D_STATE)]
    pull_x0     = [[] for _ in range(D_STATE)]
    resid_layer = [[[] for _ in range(D_STATE)] for _ in range(N_LAYERS)]
    pull_layer  = [[[] for _ in range(D_STATE)] for _ in range(N_LAYERS)]

    non_blocking = device.type == 'cuda'

    for batch in loader:
        x_in    = make_input(batch, x_pos_t, device, non_blocking=non_blocking)
        mu_norm, L, _ = model(x_in)              # (B,T,5), (B,T,5,5)
        mu_phys = denorm_state(mu_norm, norm_center, norm_scale)  # (B,T,5)

        truth_l = batch['truth_layers'].cpu().numpy()   # (B,T,5)
        mu_l    = mu_phys.cpu().numpy()                 # (B,T,5)
        mask    = batch['hit_mask'].cpu().numpy()        # (B,T)

        # ── Per-layer σ_pred: sqrt(diag(LLᵀ)) × scale ───────────
        # L shape (B,T,5,5); diag(Σ_norm)[p] = sum_k L[p,k]²
        sigma_norm = (L ** 2).sum(dim=-1).sqrt()        # (B,T,5)  norm-space σ
        sigma_phys = sigma_norm.cpu().numpy() * s_np    # (B,T,5)  physical σ

        # ── Per-layer residuals + pulls ───────────────────────────
        for b in range(mu_l.shape[0]):
            for t in range(N_LAYERS):
                if not mask[b, t]:
                    continue
                res = mu_l[b, t] - truth_l[b, t]        # (5,)
                sg  = sigma_phys[b, t]                   # (5,)
                for p in range(D_STATE):
                    resid_layer[t][p].append(res[p])
                    if sg[p] > 1e-10:
                        pull_layer[t][p].append(res[p] / sg[p])

        # ── x=0 residuals ────────────────────────────────────────
        mu_layer0  = mu_phys[:, 0, :]
        x0_val     = float(x_pos[0])
        mu_x0_phys = helix_propagate_batch(
            mu_layer0, x0_val, 0.0).cpu().numpy()

        # ── x=0 σ_pred via numerical Jacobian ────────────────────
        L0          = L[:, 0, :, :]
        Sigma0_phys = ((L0 @ L0.transpose(-2, -1)).cpu().numpy()
                       * s_np[None, :, None] * s_np[None, None, :])
        eps_jac     = 1e-4
        mu_l0_np    = mu_layer0.cpu().numpy()
        B_b         = mu_l0_np.shape[0]
        sigma_x0    = np.zeros((B_b, D_STATE))

        for b in range(B_b):
            sb = torch.tensor(mu_l0_np[b:b+1], dtype=torch.float32, device=device)
            F  = np.zeros((D_STATE, D_STATE))
            for k in range(D_STATE):
                sp = sb.clone(); sp[0, k] += eps_jac
                sm = sb.clone(); sm[0, k] -= eps_jac
                fp = helix_propagate_batch(sp, x0_val, 0.0).cpu().numpy()[0]
                fm = helix_propagate_batch(sm, x0_val, 0.0).cpu().numpy()[0]
                F[:, k] = (fp - fm) / (2.0 * eps_jac)
            Sx0 = F @ Sigma0_phys[b] @ F.T
            sigma_x0[b] = np.sqrt(np.maximum(np.diag(Sx0), 1e-20))

        truth_x0 = batch['truth_x0'].cpu().numpy()

        for b in range(B_b):
            res = mu_x0_phys[b] - truth_x0[b]
            sg  = sigma_x0[b]
            for p in range(D_STATE):
                resid_x0[p].append(res[p])
                if sg[p] > 1e-10:
                    pull_x0[p].append(res[p] / sg[p])

    return {
        'resid_x0':    [np.array(r) for r in resid_x0],
        'pull_x0':     [np.array(r) for r in pull_x0],
        'resid_layer': [[np.array(r) for r in layer] for layer in resid_layer],
        'pull_layer':  [[np.array(r) for r in layer] for layer in pull_layer],
        'x_pos':       [f'{float(v):.1f}' for v in x_pos],
    }


# ─────────────────────────────────────────────────────────────────
# Plotting helpers
# ─────────────────────────────────────────────────────────────────

_PARAM_LABELS = [r'$y$ [cm]', r'$z$ [cm]', r'$t_y$', r'$t_z$', r'$q/p$ [GeV$^{-1}$]']
_PARAM_NAMES  = ['y', 'z', 'ty', 'tz', 'qop']
_GAUSS_X = np.linspace(-5, 5, 300)
_GAUSS_Y = np.exp(-_GAUSS_X**2 / 2) / np.sqrt(2 * np.pi)


def _residual_panel(ax, data, bins=60, color='#4477AA'):
    """Residual histogram + Gaussian fit overlay. Returns (μ, σ)."""
    if len(data) == 0:
        ax.text(0.5, 0.5, 'no data', transform=ax.transAxes, ha='center')
        return np.nan, np.nan
    mu, sg = np.mean(data), np.std(data)
    lo, hi = mu - 5 * sg, mu + 5 * sg
    ax.hist(data, bins=bins, range=(lo, hi),
            color=color, alpha=0.72, density=True, linewidth=0)
    # Gaussian fit
    if sg > 0:
        xx = np.linspace(lo, hi, 300)
        ax.plot(xx, np.exp(-(xx - mu)**2 / (2 * sg**2)) / (sg * np.sqrt(2 * np.pi)),
                color='#CC3333', lw=1.4)
    ax.axvline(0,  color='black', lw=0.7, ls='-')
    ax.axvline(mu, color='#CC3333', lw=1.0, ls='--')
    ax.text(0.97, 0.96,
            f'μ = {mu:+.3g}\nσ = {sg:.3g}',
            transform=ax.transAxes, ha='right', va='top',
            fontsize=7, family='monospace',
            bbox=dict(fc='white', ec='none', alpha=0.7, pad=1.5))
    ax.grid(True, alpha=0.22, lw=0.5)
    ax.tick_params(labelsize=6.5)
    return mu, sg


def _pull_panel(ax, data, bins=60, color='#EE8833'):
    """Pull histogram + N(0,1) reference. Returns (μ, σ)."""
    if len(data) == 0:
        ax.text(0.5, 0.5, 'no data', transform=ax.transAxes, ha='center')
        return np.nan, np.nan
    mu, sg = np.mean(data), np.std(data)
    ax.hist(data, bins=bins, range=(-5, 5),
            color=color, alpha=0.72, density=True, linewidth=0)
    ax.plot(_GAUSS_X, _GAUSS_Y, 'k--', lw=1.2, label='N(0,1)')
    ax.axvline(0,  color='black', lw=0.7)
    ax.axvline(mu, color='#CC3333', lw=1.0, ls='--')
    ax.text(0.97, 0.96,
            f'μ = {mu:+.2f}\nσ = {sg:.2f}',
            transform=ax.transAxes, ha='right', va='top',
            fontsize=7, family='monospace',
            bbox=dict(fc='white', ec='none', alpha=0.7, pad=1.5))
    ax.set_xlim(-5, 5)
    ax.grid(True, alpha=0.22, lw=0.5)
    ax.tick_params(labelsize=6.5)
    return mu, sg


# ─────────────────────────────────────────────────────────────────
# Individual plot functions
# ─────────────────────────────────────────────────────────────────

def plot_training_curves(history, out_dir):
    import matplotlib.pyplot as plt
    keys   = ['loss', 'recon', 'kl', 'sup']
    labels = ['Total Loss', 'Recon / NLL', 'KL Loss', 'Sup / Hit MSE']
    fig, axes = plt.subplots(1, 4, figsize=(20, 4))
    for ax, key, label in zip(axes, keys, labels):
        if f'train_{key}' in history and history[f'train_{key}']:
            ep = range(1, len(history[f'train_{key}']) + 1)
            ax.plot(ep, history[f'train_{key}'], label='Train', color='steelblue')
            ax.plot(ep, history[f'val_{key}'],   label='Val',   color='darkorange')
        ax.set_xlabel('Epoch'); ax.set_title(label)
        ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    path = os.path.join(out_dir, 'training_curves.png')
    plt.savefig(path, dpi=150, bbox_inches='tight'); plt.close()
    print(f'  -> {path}')


def plot_x0_residuals(results, out_dir, tag='test'):
    """1 row × 5 cols: residual distributions at x=0."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 5, figsize=(22, 4))
    for p in range(D_STATE):
        _residual_panel(axes[p], results['resid_x0'][p])
        axes[p].set_title(f'x = 0  ·  {_PARAM_LABELS[p]}', fontsize=9)
        axes[p].set_xlabel('pred − truth', fontsize=8)
    fig.suptitle(f'Residuals at x = 0   [{tag}]', fontsize=12)
    plt.tight_layout()
    path = os.path.join(out_dir, f'dkf_x0_residuals_{tag}.png')
    plt.savefig(path, dpi=150, bbox_inches='tight'); plt.close()
    print(f'  -> {path}')


def plot_x0_pulls(results, out_dir, tag='test'):
    """1 row × 5 cols: pull distributions at x=0."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 5, figsize=(22, 4))
    for p in range(D_STATE):
        _pull_panel(axes[p], results['pull_x0'][p])
        axes[p].set_title(f'Pull  ·  {_PARAM_LABELS[p]}', fontsize=9)
        axes[p].set_xlabel('residual / σ_pred', fontsize=8)
        axes[p].legend(fontsize=7)
    fig.suptitle(f'Pull Distributions at x = 0   [{tag}]', fontsize=12)
    plt.tight_layout()
    path = os.path.join(out_dir, f'dkf_x0_pull_{tag}.png')
    plt.savefig(path, dpi=150, bbox_inches='tight'); plt.close()
    print(f'  -> {path}')


def plot_sigma_vs_layer(results, out_dir, tag='test'):
    """Summary: residual σ/μ and pull σ vs layer for each parameter."""
    import matplotlib.pyplot as plt
    N_LAYERS = len(results['resid_layer'])
    layers   = np.arange(N_LAYERS)

    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    axes = axes.flatten()
    for p in range(D_STATE):
        ax = axes[p]
        sig      = [np.std(results['resid_layer'][l][p])
                    if len(results['resid_layer'][l][p]) > 0 else np.nan
                    for l in range(N_LAYERS)]
        mu_r     = [np.mean(results['resid_layer'][l][p])
                    if len(results['resid_layer'][l][p]) > 0 else np.nan
                    for l in range(N_LAYERS)]
        pull_sig = [np.std(results['pull_layer'][l][p])
                    if len(results['pull_layer'][l][p]) > 0 else np.nan
                    for l in range(N_LAYERS)]

        ax.plot(layers, sig,  's-',  color='#4477AA', lw=2,   label='resid σ')
        ax.plot(layers, mu_r, 'd--', color='#114488', lw=1.2, label='resid μ', alpha=0.7)
        ax2 = ax.twinx()
        ax2.plot(layers, pull_sig, '^:', color='#CC4422', lw=1.5, label='pull σ')
        ax2.axhline(1.0, color='#CC4422', lw=0.7, ls='--', alpha=0.45)
        ax2.set_ylabel('Pull σ  (target = 1)', color='#CC4422', fontsize=7.5)
        ax2.tick_params(axis='y', labelcolor='#CC4422', labelsize=7)
        ax.axhline(0, color='gray', lw=0.5)
        ax.set_title(_PARAM_LABELS[p], fontsize=10)
        ax.set_xlabel('Layer'); ax.set_xticks(layers)
        ax.grid(True, alpha=0.25)
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, fontsize=7, loc='upper left')
    axes[5].set_visible(False)
    fig.suptitle(f'Residual σ/μ  &  Pull σ  vs Layer   [{tag}]', fontsize=12)
    plt.tight_layout()
    path = os.path.join(out_dir, f'dkf_sigma_vs_layer_{tag}.png')
    plt.savefig(path, dpi=150, bbox_inches='tight'); plt.close()
    print(f'  -> {path}')


def plot_all_layers_residuals(results, out_dir, tag='test'):
    """
    Grid figure: N_LAYERS rows × 5 cols.
    Each cell = residual histogram for one (layer, parameter) pair.
    Output: dkf_all_layers_residuals_{tag}.png
    """
    import matplotlib.pyplot as plt
    N_LAYERS  = len(results['resid_layer'])
    x_labels  = results.get('x_pos', [str(t) for t in range(N_LAYERS)])
    ROW_H     = 2.6
    fig, axes = plt.subplots(N_LAYERS, 5,
                              figsize=(22, ROW_H * N_LAYERS),
                              squeeze=False)
    for t in range(N_LAYERS):
        for p in range(D_STATE):
            ax = axes[t][p]
            _residual_panel(ax, results['resid_layer'][t][p])
            # Column header (top row only)
            if t == 0:
                ax.set_title(_PARAM_LABELS[p], fontsize=9, pad=4)
            # Row label (leftmost column only)
            if p == 0:
                ax.set_ylabel(f'Layer {t}\n(x={x_labels[t]} cm)',
                              fontsize=7.5, labelpad=3)
            ax.set_xlabel('')
    fig.suptitle(f'Per-Layer Residual Distributions   [{tag}]',
                 fontsize=13, y=1.001)
    plt.tight_layout(rect=[0, 0, 1, 1])
    path = os.path.join(out_dir, f'dkf_all_layers_residuals_{tag}.png')
    plt.savefig(path, dpi=130, bbox_inches='tight'); plt.close()
    print(f'  -> {path}')


def plot_all_layers_pulls(results, out_dir, tag='test'):
    """
    Grid figure: N_LAYERS rows × 5 cols.
    Each cell = pull histogram for one (layer, parameter) pair.
    Output: dkf_all_layers_pull_{tag}.png
    """
    import matplotlib.pyplot as plt
    N_LAYERS  = len(results['pull_layer'])
    x_labels  = results.get('x_pos', [str(t) for t in range(N_LAYERS)])
    ROW_H     = 2.6
    fig, axes = plt.subplots(N_LAYERS, 5,
                              figsize=(22, ROW_H * N_LAYERS),
                              squeeze=False)
    for t in range(N_LAYERS):
        for p in range(D_STATE):
            ax = axes[t][p]
            _pull_panel(ax, results['pull_layer'][t][p])
            if t == 0:
                ax.set_title(_PARAM_LABELS[p], fontsize=9, pad=4)
            if p == 0:
                ax.set_ylabel(f'Layer {t}\n(x={x_labels[t]} cm)',
                              fontsize=7.5, labelpad=3)
            # N(0,1) legend only on rightmost column
            if p == 4:
                ax.legend(fontsize=6.5, loc='upper left')
            ax.set_xlabel('')
    fig.suptitle(f'Per-Layer Pull Distributions   [{tag}]',
                 fontsize=13, y=1.001)
    plt.tight_layout(rect=[0, 0, 1, 1])
    path = os.path.join(out_dir, f'dkf_all_layers_pull_{tag}.png')
    plt.savefig(path, dpi=130, bbox_inches='tight'); plt.close()
    print(f'  -> {path}')


def plot_residuals(results, out_dir, tag='test'):
    """Master entry point — calls all plot functions."""
    plot_x0_residuals(results, out_dir, tag)
    plot_x0_pulls(results, out_dir, tag)
    plot_sigma_vs_layer(results, out_dir, tag)
    plot_all_layers_residuals(results, out_dir, tag)
    plot_all_layers_pulls(results, out_dir, tag)


# ─────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='DKF Track Reconstruction')
    parser.add_argument('--data_dir',    type=str, default='./data')
    parser.add_argument('--out_dir',     type=str, default='./dkf_output')
    parser.add_argument('--epochs',      type=int, default=100)
    parser.add_argument('--batch',       type=int, default=None,
                        help='Batch size (default: 2048 on CUDA / 256 on CPU，提高 GPU 利用率)')
    parser.add_argument('--lr',          type=float, default=1e-3)
    parser.add_argument('--hidden',      type=int, default=64)
    parser.add_argument('--gru_layers',  type=int, default=2)
    parser.add_argument('--lam',         type=float, default=10.0,
                        help='Supervised loss weight (default=10, 保证均值先收敛)')
    parser.add_argument('--warmup',      type=int, default=30,
                        help='KL annealing warmup epochs (default=30)')
    parser.add_argument('--eps_proc',    type=float, default=1.0,
                        help='Process noise variance ε in normalized space (default=1.0)')
    parser.add_argument('--dropout',     type=float, default=0.1)
    parser.add_argument('--amp',         action='store_true', default=None,
                        help='Use mixed precision (FP16). Default: True on CUDA.')
    parser.add_argument('--no_amp',      action='store_true',
                        help='Disable mixed precision')
    parser.add_argument('--eval_only',   action='store_true')
    parser.add_argument('--ckpt',        type=str, default=None,
                        help='Checkpoint path for eval_only mode')
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if args.batch is None:
        args.batch = 2048 if device.type == 'cuda' else 256
    use_amp = (args.amp if args.amp is not None else (device.type == 'cuda'))
    if args.no_amp:
        use_amp = False
    use_amp = use_amp and device.type == 'cuda' and _AMP_AVAILABLE
    print(f'Device: {device}  |  AMP (FP16): {use_amp}  |  Batch size: {args.batch}')
    if device.type == 'cuda':
        total_mem = torch.cuda.get_device_properties(0).total_memory
        print(f'  GPU 显存: {total_mem / 1024**3:.1f} GB  — 若利用率低可增大 --batch（如 4096、8192）')

    # Load normalization constants
    norm = np.load(os.path.join(args.data_dir, 'normalization.npz'))
    x_pos      = norm['x_pos']    # (10,)
    norm_center = torch.tensor(norm['norm_center'], dtype=torch.float32, device=device)
    norm_scale  = torch.tensor(norm['norm_scale'],  dtype=torch.float32, device=device)

    # Datasets & loaders（GPU：多 worker + pin_memory + persistent_workers 减少 CPU-GPU 等待）
    train_ds = TrackDataset(os.path.join(args.data_dir, 'train.npz'))
    val_ds   = TrackDataset(os.path.join(args.data_dir, 'val.npz'))
    test_ds  = TrackDataset(os.path.join(args.data_dir, 'test.npz'))

    nw = 4 if device.type == 'cuda' else 2
    loader_kw = dict(
        batch_size=args.batch,
        pin_memory=(device.type == 'cuda'),
        num_workers=nw,
        persistent_workers=(nw > 0),
    )
    train_loader = DataLoader(train_ds, shuffle=True,  **loader_kw)
    val_loader   = DataLoader(val_ds,   shuffle=False, **loader_kw)
    test_loader  = DataLoader(test_ds,  shuffle=False, **loader_kw)

    # Model
    model = RecognitionNet(
        hidden=args.hidden,
        gru_layers=args.gru_layers,
        dropout=args.dropout,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Model parameters: {n_params:,}')

    if args.eval_only:
        assert args.ckpt is not None, '--ckpt required for --eval_only'
        model.load_state_dict(torch.load(args.ckpt, map_location=device))
        print(f'Loaded checkpoint: {args.ckpt}')
    else:
        # Training
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, patience=10, factor=0.5, min_lr=1e-5)
        scaler = GradScaler('cuda') if (use_amp and device.type == 'cuda') else None

        history = {k: [] for k in
                   ['train_loss', 'val_loss',
                    'train_recon', 'val_recon',
                    'train_kl',    'val_kl',
                    'train_sup',   'val_sup']}
        best_val = float('inf')
        best_ckpt = os.path.join(args.out_dir, 'best_model.pt')

        print('\n' + '='*60)
        print('Training')
        print('='*60)

        for epoch in range(1, args.epochs + 1):
            # KL annealing: linear 0→1 over warmup epochs
            beta = min(1.0, epoch / max(args.warmup, 1))

            tr_loss, tr_comps = train_epoch(
                model, train_loader, optimizer, x_pos,
                norm_center, norm_scale,
                beta=beta, lam=args.lam, eps_proc=args.eps_proc,
                device=device, use_amp=use_amp, scaler=scaler)

            va_loss, va_comps = eval_epoch(
                model, val_loader, x_pos,
                norm_center, norm_scale,
                beta=beta, lam=args.lam, eps_proc=args.eps_proc,
                device=device, use_amp=use_amp)

            scheduler.step(va_loss)

            history['train_loss'].append(tr_loss)
            history['val_loss'].append(va_loss)
            history['train_recon'].append(tr_comps['recon'])
            history['val_recon'].append(va_comps['recon'])
            history['train_kl'].append(tr_comps['kl'])
            history['val_kl'].append(va_comps['kl'])
            history['train_sup'].append(tr_comps['sup'])
            history['val_sup'].append(va_comps['sup'])

            if va_loss < best_val:
                best_val = va_loss
                torch.save(model.state_dict(), best_ckpt)

            if epoch % 10 == 0 or epoch == 1:
                lr_now = optimizer.param_groups[0]['lr']
                print(f'Epoch {epoch:4d}/{args.epochs}  '
                      f'β={beta:.2f}  '
                      f'Train: {tr_loss:.4f} '
                      f'(recon={tr_comps["recon"]:.3f} '
                      f'kl={tr_comps["kl"]:.3f} '
                      f'sup={tr_comps["sup"]:.4f})  '
                      f'Val: {va_loss:.4f}  '
                      f'lr={lr_now:.2e}')

        print(f'\nBest val loss: {best_val:.4f}  →  {best_ckpt}')
        plot_training_curves(history, args.out_dir)

        # Load best for evaluation
        model.load_state_dict(torch.load(best_ckpt, map_location=device))

    # ── Evaluation on test set ─────────────────────────────────
    print('\n' + '='*60)
    print('Evaluation on test set')
    print('='*60)

    results = evaluate_residuals(
        model, test_loader, x_pos, norm_center, norm_scale, device)
    results['x_pos'] = [f'{float(v):.1f}' for v in x_pos]

    PARAM_NAMES = ['y', 'z', 'ty', 'tz', 'qop']
    N_LAYERS    = len(results['resid_layer'])

    # ── x=0 summary table ─────────────────────────────────────────
    print(f"\n{'Param':6s}  {'resid μ':>10s}  {'resid σ':>10s}  {'pull μ':>8s}  {'pull σ':>8s}")
    print('─' * 54)
    for p, name in enumerate(PARAM_NAMES):
        res  = results['resid_x0'][p]
        pull = results['pull_x0'][p]
        if len(res) == 0:
            continue
        pm = np.mean(pull) if len(pull) > 0 else float('nan')
        ps = np.std(pull)  if len(pull) > 0 else float('nan')
        print(f"{name:6s}  {np.mean(res):+10.5f}  {np.std(res):10.5f}  "
              f"{pm:+8.3f}  {ps:8.3f}")

    # ── per-layer pull σ table ─────────────────────────────────────
    print(f"\nPer-layer Pull σ  (target = 1.00)")
    print(f"{'Layer':>6s}  {'x[cm]':>7s}  " +
          '  '.join(f'{n:>8s}' for n in PARAM_NAMES))
    print('─' * (18 + 10 * D_STATE))
    for t in range(N_LAYERS):
        vals = []
        for p in range(D_STATE):
            pl = results['pull_layer'][t][p]
            vals.append(f'{np.std(pl):8.3f}' if len(pl) > 1 else '     nan')
        print(f"  {t:4d}   {float(x_pos[t]):7.1f}  " + '  '.join(vals))

    print('\nGenerating plots...')
    plot_residuals(results, args.out_dir, tag='test')

    # ── save all arrays ────────────────────────────────────────────
    save_dict = {}
    for i, n in enumerate(PARAM_NAMES):
        save_dict[f'resid_x0_{n}'] = results['resid_x0'][i]
        save_dict[f'pull_x0_{n}']  = results['pull_x0'][i]
        for t in range(N_LAYERS):
            save_dict[f'resid_L{t:02d}_{n}'] = results['resid_layer'][t][i]
            save_dict[f'pull_L{t:02d}_{n}']  = results['pull_layer'][t][i]
    np.savez(os.path.join(args.out_dir, 'test_results.npz'), **save_dict)
    print('\n✓ 完成')


if __name__ == '__main__':
    main()
