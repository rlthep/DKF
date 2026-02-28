"""
iter_transformer_tracker.py — 迭代精化 Transformer Track Fitter
================================================================
架构：两阶段迭代精化，纯神经网络，无解析步骤。

Stage 1 — InitNet（单次）：
  hits → Transformer → θ₀    （粗估计，与原 Transformer 相同）

Stage 2 — RefineNet（共享权重，循环 K 次）：
  输入 token_t = [y_meas_t, z_meas_t, r_y_t, r_z_t, x_t, θ_k...]
               = hits + 当前残差 + 当前参数状态
  → Transformer → Δθ_k
  θ_{k+1} = θ_k + Δθ_k

理论依据：
  每步 RefineNet 从残差中读取修正量
  等价于 K 步隐式梯度下降（Akyürek et al. 2022）
  K→∞ 时收敛到 WLS 解

损失：
  L = Σₖ wₖ · L_hit(θₖ)    wₖ 随 k 指数增大（最后一步权重最大）
  辅助损失加速早期收敛，最终精度由最后一步决定

使用：
  python iter_transformer_tracker.py --data_dir ./data --K 4
  python iter_transformer_tracker.py --data_dir ./data --eval_only --ckpt ./output/best.pt
"""

import os
import math
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

try:
    from torch.amp import autocast, GradScaler
    _AMP = True
except ImportError:
    _AMP = False

# ─────────────────────────────────────────────────────────────────
# 物理常数
# ─────────────────────────────────────────────────────────────────
B_FIELD    = 1.0
CHARGE     = 1.0
SIGMA_HIT  = 0.001
D_STATE    = 5
D_HIT      = 2
N_LAYERS   = 10
_HIT_SCALE = 50.0

PARAM_NAMES = ['y', 'z', 'ty', 'tz', 'qop']

# ─────────────────────────────────────────────────────────────────
# Helix 传播（可微分）
# ─────────────────────────────────────────────────────────────────

def helix(state, x_from: float, x_to: float):
    y0, z0, ty0, tz0, qop = (state[:, i] for i in range(5))
    p   = 1.0 / (qop.abs() + 1e-12)
    nrm = torch.sqrt(1.0 + ty0**2 + tz0**2)
    px  = p / nrm
    py  = p * ty0 / nrm
    pz  = p * tz0 / nrm
    pT  = torch.sqrt(px**2 + py**2).clamp(min=1e-9)
    R   = 100.0 * pT / (0.3 * B_FIELD)
    cx  = x_from - R * py / pT
    cy  = y0     + R * px / pT
    a0  = torch.atan2(px, py)
    delta = ((x_to - cx) / R).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    ac    = torch.acos(delta)
    s1    = R / CHARGE * (a0 - ac)
    s2    = R / CHARGE * (a0 + ac)
    ok1   = s1 >= -1e-6
    ok2   = s2 >= -1e-6
    s     = torch.where(ok1 & ok2, torch.minimum(s1, s2),
            torch.where(ok1, s1,
            torch.where(ok2, s2, s1)))
    alpha = a0 - CHARGE * s / R
    sin_a = torch.sin(alpha)
    cos_a = torch.cos(alpha)
    y1    = cy - R * sin_a
    z1    = z0 + s * (pz / p)
    px_f  = CHARGE * sin_a
    py_f  = CHARGE * cos_a
    valid = px_f.abs() > 1e-9
    denom = torch.where(valid, px_f, torch.ones_like(px_f))
    ty1   = py_f / denom
    tz1   = (tz0 / nrm) / denom
    out   = torch.stack([y1, z1, ty1, tz1, qop], dim=1)
    return torch.where(valid.unsqueeze(1).expand_as(out), out, state)


def pred_hits(theta_x0, x_pos_list):
    return torch.stack(
        [helix(theta_x0, 0.0, xt)[:, :2] for xt in x_pos_list],
        dim=1
    )

# ─────────────────────────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────────────────────────

class TrackDataset(Dataset):
    def __init__(self, path):
        d = np.load(path)
        hits_phys      = (d['hits_norm'] * _HIT_SCALE).astype(np.float32)
        self.hits      = torch.tensor(hits_phys)
        self.truth_x0  = torch.tensor(d['truth_x0'],    dtype=torch.float32)
        self.truth_lay = torch.tensor(d['truth_layers'], dtype=torch.float32)
        self.mask      = torch.tensor(d['hit_mask'],     dtype=torch.bool)

    def __len__(self): return len(self.hits)

    def __getitem__(self, i):
        return self.hits[i], self.truth_x0[i], self.truth_lay[i], self.mask[i]

# ─────────────────────────────────────────────────────────────────
# 工具：构造 Transformer Encoder
# ─────────────────────────────────────────────────────────────────

def make_encoder(d_in, d_model, n_heads, n_layers, d_ffn, dropout):
    """
    返回 (embed, encoder, cls_token)
    embed   : Linear(d_in → d_model)
    encoder : TransformerEncoder
    cls_token: Parameter (1,1,d_model)
    """
    embed = nn.Linear(d_in, d_model)
    layer = nn.TransformerEncoderLayer(
        d_model         = d_model,
        nhead           = n_heads,
        dim_feedforward = d_ffn,
        dropout         = dropout,
        activation      = 'gelu',
        batch_first     = True,
        norm_first      = True,
    )
    encoder   = nn.TransformerEncoder(layer, num_layers=n_layers)
    cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
    nn.init.normal_(cls_token, std=0.02)
    return embed, encoder, cls_token

# ─────────────────────────────────────────────────────────────────
# Stage 1：InitNet
# ─────────────────────────────────────────────────────────────────

class InitNet(nn.Module):
    """
    与原 TransformerTracker 完全相同。
    输入 token : (y_t, z_t, x_t)  → d_model
    输出       : θ₀ (B, 5)
    """
    def __init__(self, d_model=64, n_heads=4, n_layers=2, d_ffn=128, dropout=0.0):
        super().__init__()
        self.embed, self.encoder, self.cls_token = \
            make_encoder(D_HIT + 1, d_model, n_heads, n_layers, d_ffn, dropout)
        self.head = nn.Linear(d_model, D_STATE)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        # log_qop bias=0 → exp(0)=1.0 GeV⁻¹

    def forward(self, hits, x_pos_t):
        B, T, _ = hits.shape
        xp  = x_pos_t.view(1, T, 1).expand(B, T, 1)
        inp = torch.cat([hits, xp], dim=-1)              # (B, T, 3)
        tok = self.embed(inp)
        cls = self.cls_token.expand(B, 1, -1)
        tok = torch.cat([cls, tok], dim=1)
        enc = self.encoder(tok)
        out = self.head(enc[:, 0, :])                    # (B, 5)
        # qop = exp(log_qop)：严格正，无下界截断
        qop = torch.exp(out[:, 4])
        return torch.cat([out[:, :4], qop.unsqueeze(1)], dim=1)

# ─────────────────────────────────────────────────────────────────
# Stage 2：RefineNet（共享权重）
# ─────────────────────────────────────────────────────────────────

class RefineNet(nn.Module):
    """
    每步精化网络，共享权重。

    输入 token_t（每层一个 token）：
      [y_meas_t, z_meas_t,   ← 原始测量
       r_y_t,    r_z_t,      ← 当前残差  pred_t - meas_t
       x_t,                  ← 层位置
       θ_k...]               ← 当前参数（广播到每个 token）
    = D_HIT + D_HIT + 1 + D_STATE = 12 维

    输出：Δθ (B, 5)

    θ_{k+1} = apply_delta(θ_k, Δθ_k)
      - y₀, z₀, ty, tz: 加法更新
      - qop: exp(log(qop_k) + Δqop)  在 log 空间更新，严格正，无截断

    初始化：head 权重零初始化，使 Δθ₀ ≈ 0
    """
    D_TOKEN = D_HIT + D_HIT + 1 + D_STATE    # 12

    def __init__(self, d_model=64, n_heads=4, n_layers=2, d_ffn=128, dropout=0.0):
        super().__init__()
        self.embed, self.encoder, self.cls_token = \
            make_encoder(self.D_TOKEN, d_model, n_heads, n_layers, d_ffn, dropout)
        self.head = nn.Linear(d_model, D_STATE)
        # 零初始化：初始修正量为零，保证第一步不破坏初始估计
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, hits, x_pos_t, theta_k, x_pos_list):
        """
        hits      : (B, T, 2)
        x_pos_t   : (T,)
        theta_k   : (B, 5)  当前参数估计
        x_pos_list: list[float]
        返回      : theta_{k+1} (B, 5)
        """
        B, T, _ = hits.shape

        # 计算当前残差
        with torch.no_grad():
            ph = pred_hits(theta_k.detach(), x_pos_list)  # (B,T,2)
        residuals = ph - hits                              # (B, T, 2)
        # 注：残差不 detach，梯度需要流回 theta_k

        # 重新计算（允许梯度）
        ph_grad   = pred_hits(theta_k, x_pos_list)        # (B,T,2)  带梯度
        residuals = ph_grad - hits                         # (B, T, 2)

        # 构造 token：[meas, resid, x_t, theta_k_broadcast]
        xp    = x_pos_t.view(1, T, 1).expand(B, T, 1)    # (B,T,1)
        theta_b = theta_k.unsqueeze(1).expand(B, T, D_STATE)  # (B,T,5)
        tok   = torch.cat([hits, residuals, xp, theta_b], dim=-1)  # (B,T,12)

        # Transformer
        tok_emb = self.embed(tok)
        cls     = self.cls_token.expand(B, 1, -1)
        tok_emb = torch.cat([cls, tok_emb], dim=1)
        enc     = self.encoder(tok_emb)
        delta   = self.head(enc[:, 0, :])                 # (B, 5)

        # 应用修正
        # y₀, z₀, ty, tz: 直接加
        new_lin = theta_k[:, :4] + delta[:, :4]           # (B, 4)

        # qop: 在 log 空间加，严格正
        # p ∈ [0.1, 2] GeV → qop ∈ [0.5, 10] GeV⁻¹ → log(qop) ∈ [-0.69, 2.30]
        # clamp(-1.0, 2.5)：加少量余量，物理范围外的修正被截断
        log_qop = torch.log(theta_k[:, 4].clamp(min=1e-9))
        new_qop = torch.exp((log_qop + delta[:, 4]).clamp(-1.0, 2.5))  # (B,)

        return torch.cat([new_lin, new_qop.unsqueeze(1)], dim=1)

# ─────────────────────────────────────────────────────────────────
# 完整模型：IterativeTracker
# ─────────────────────────────────────────────────────────────────

class IterativeTracker(nn.Module):
    """
    InitNet → [RefineNet × K]

    forward 返回所有步的 θ 列表，供损失函数使用。
    """
    def __init__(self,
                 K        = 4,
                 d_model  = 64,
                 n_heads  = 4,
                 n_layers = 2,
                 d_ffn    = 128,
                 dropout  = 0.0,
                 d_model_r  = None,
                 n_heads_r  = None,
                 n_layers_r = None,
                 d_ffn_r    = None):
        super().__init__()
        self.K = K

        # RefineNet 超参（默认与 InitNet 相同）
        dmr = d_model_r  or d_model
        nhr = n_heads_r  or n_heads
        nlr = n_layers_r or n_layers
        dfr = d_ffn_r    or d_ffn

        self.init_net   = InitNet(d_model, n_heads, n_layers, d_ffn, dropout)
        self.refine_net = RefineNet(dmr, nhr, nlr, dfr, dropout)

    def forward(self, hits, x_pos_t, x_pos_list):
        """
        返回 thetas: list of (B,5), 长度 K+1
          thetas[0] = θ₀（InitNet 输出）
          thetas[k] = θₖ（第 k 次精化后）
        """
        thetas = []
        theta  = self.init_net(hits, x_pos_t)
        thetas.append(theta)

        for _ in range(self.K):
            theta = self.refine_net(hits, x_pos_t, theta, x_pos_list)
            thetas.append(theta)

        return thetas

# ─────────────────────────────────────────────────────────────────
# 损失
# ─────────────────────────────────────────────────────────────────

def hit_loss_single(theta, hits, mask, x_pos_list):
    ph    = pred_hits(theta, x_pos_list)
    diff2 = ((ph - hits) ** 2).sum(-1)
    mf    = mask.float()
    return (diff2 * mf).sum(1).div(mf.sum(1).clamp(1)).mean()


def bias_penalty(theta, hits, mask, x_pos_list):
    """
    Bias 惩罚：惩罚 batch 内每层预测残差的均值偏离零。

    L_bias = mean_layer [ mean_batch(r_y_t)² + mean_batch(r_z_t)² ]

    动机：L_hit 只惩罚方差（个体误差），对系统偏移（μ）不敏感。
          加入 L_bias 后，网络被显式要求 batch 内残差均值为零。
          这直接针对观察到的 y 方向线性漂移问题。
    """
    ph  = pred_hits(theta, x_pos_list)       # (B, T, 2)
    res = ph - hits                           # (B, T, 2)
    mf  = mask.float().unsqueeze(-1)          # (B, T, 1)

    # 每层有效 track 的残差均值
    res_sum   = (res * mf).sum(0)             # (T, 2)
    count     = mf.sum(0).clamp(min=1)        # (T, 1)
    layer_mu  = res_sum / count               # (T, 2)  每层均值

    return (layer_mu ** 2).mean()             # 标量


def iter_loss(thetas, hits, mask, x_pos_list, lambda_bias=0.0):
    """
    加权多步损失 + bias 惩罚（仅作用于最后一步）：

      L = Σₖ wₖ · L_hit(θₖ) + λ_bias · L_bias(θ_K)

      wₖ = exp(k - K)：最后一步权重=1，早期步骤指数衰减
      λ_bias：bias 惩罚强度，默认 0（向后兼容），建议 0.1~1.0
    """
    K     = len(thetas) - 1
    total = 0.0
    for k, theta in enumerate(thetas):
        w     = math.exp(k - K)
        total = total + w * hit_loss_single(theta, hits, mask, x_pos_list)
    norm  = sum(math.exp(k - K) for k in range(K + 1))
    loss  = total / norm

    if lambda_bias > 0.0:
        loss = loss + lambda_bias * bias_penalty(thetas[-1], hits, mask, x_pos_list)

    return loss

# ─────────────────────────────────────────────────────────────────
# 训练 / 验证 epoch
# ─────────────────────────────────────────────────────────────────

def run_epoch(model, loader, x_pos_t, x_pos_list,
              optimizer=None, scaler=None, use_amp=False,
              lambda_bias=0.0, warmup_factor=1.0):
    """
    warmup_factor：当前 epoch 的 LR 缩放系数（warmup 阶段 <1）。
                   由 main 计算后传入，run_epoch 内不直接修改 LR。
    """
    training = optimizer is not None
    model.train(training)
    tot = 0.0
    ctx = torch.enable_grad() if training else torch.no_grad()
    nb  = x_pos_t.device.type == 'cuda'

    with ctx:
        for hits, truth_x0, _, mask in loader:
            dev  = x_pos_t.device
            hits = hits.to(dev, non_blocking=nb)
            mask = mask.to(dev, non_blocking=nb)

            if training and use_amp:
                with autocast('cuda', dtype=torch.bfloat16):
                    thetas = model(hits, x_pos_t, x_pos_list)
                thetas = [t.float() for t in thetas]
                loss   = iter_loss(thetas, hits, mask, x_pos_list, lambda_bias)
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # ← 1.0（原5.0）
                scaler.step(optimizer)
                scaler.update()
            elif training:
                thetas = model(hits, x_pos_t, x_pos_list)
                loss   = iter_loss(thetas, hits, mask, x_pos_list, lambda_bias)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # ← 1.0（原5.0）
                optimizer.step()
            else:
                thetas = model(hits, x_pos_t, x_pos_list)
                loss   = hit_loss_single(thetas[-1], hits, mask, x_pos_list)

            tot += loss.item()

    return tot / len(loader)

# ─────────────────────────────────────────────────────────────────
# 评估
# ─────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate(model, loader, x_pos_t, x_pos_list):
    model.eval()
    dev = x_pos_t.device
    nb  = dev.type == 'cuda'
    r_x0_steps = [[] for _ in range(model.K + 1)]
    r_hit_final = []

    for hits, truth_x0, _, mask in loader:
        hits     = hits.to(dev,     non_blocking=nb)
        truth_x0 = truth_x0.to(dev, non_blocking=nb)
        thetas   = model(hits, x_pos_t, x_pos_list)

        for k, theta in enumerate(thetas):
            r_x0_steps[k].append((theta - truth_x0).cpu())

        r_hit_final.append(
            (pred_hits(thetas[-1], x_pos_list) - hits).cpu())

    r_x0_steps = [torch.cat(r, dim=0).numpy() for r in r_x0_steps]
    r_hit_final = torch.cat(r_hit_final, dim=0).numpy()
    return r_x0_steps, r_hit_final

# ─────────────────────────────────────────────────────────────────
# 打印
# ─────────────────────────────────────────────────────────────────

def print_results(r_x0_steps, r_hit, x_pos):
    K = len(r_x0_steps) - 1

    # 每步参数 σ 汇总
    print(f'\nParameter σ per refinement step:')
    header = f"{'Step':>5}  " + "  ".join(f"{n:>10}" for n in PARAM_NAMES)
    print(header)
    print('─' * (5 + 14 * 5))
    for k, r in enumerate(r_x0_steps):
        tag  = f'θ_{k}' + (' ← final' if k == K else '')
        vals = "  ".join(f"{np.std(r[:,p]):10.6f}" for p in range(D_STATE))
        print(f'{tag:>5}  {vals}')

    # 最终步 hit 残差
    print(f'\nFinal hit residuals (step {K}):')
    print(f"{'Lyr':>4}  {'x[cm]':>7}  "
          f"{'y μ':>12}  {'y σ':>12}  {'z μ':>12}  {'z σ':>12}")
    print('─' * 70)
    for t in range(N_LAYERS):
        ry, rz = r_hit[:, t, 0], r_hit[:, t, 1]
        print(f'  {t:2d}   {float(x_pos[t]):7.1f}  '
              f'{np.mean(ry):+12.6f}  {np.std(ry):12.6f}  '
              f'{np.mean(rz):+12.6f}  {np.std(rz):12.6f}')

# ─────────────────────────────────────────────────────────────────
# 画图
# ─────────────────────────────────────────────────────────────────

def _panel(ax, data, color='#4477AA'):
    data = data[np.isfinite(data)]
    if not len(data): return
    mu, sg = np.mean(data), np.std(data)
    lo, hi = mu - 5*sg, mu + 5*sg
    ax.hist(data, bins=80, range=(lo, hi), color=color,
            alpha=0.72, density=True, linewidth=0)
    if sg > 0:
        xx = np.linspace(lo, hi, 300)
        ax.plot(xx, np.exp(-(xx-mu)**2/(2*sg**2))/(sg*(2*np.pi)**0.5),
                '#CC3333', lw=1.4)
    ax.axvline(0,  color='k',       lw=0.7)
    ax.axvline(mu, color='#CC3333', lw=1.0, ls='--')
    ax.text(0.97, 0.96, f'μ={mu:+.3g}\nσ={sg:.3g}',
            transform=ax.transAxes, ha='right', va='top', fontsize=7,
            family='monospace', bbox=dict(fc='w', ec='none', alpha=0.7))
    ax.grid(True, alpha=0.2)
    ax.tick_params(labelsize=6.5)


def _save(fig, path):
    import matplotlib.pyplot as plt
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  -> {path}')


def plot_convergence(r_x0_steps, out_dir, tag):
    """σ vs 精化步数，所有参数"""
    import matplotlib.pyplot as plt
    K      = len(r_x0_steps) - 1
    steps  = list(range(K + 1))
    colors = ['#4477AA', '#CC4444', '#44AA44', '#AA44AA', '#AAAA44']

    fig, ax = plt.subplots(figsize=(9, 5))
    for p, name in enumerate(PARAM_NAMES):
        sigmas = [np.std(r[:, p]) for r in r_x0_steps]
        ax.semilogy(steps, sigmas, 'o-', color=colors[p % len(colors)],
                    lw=2, label=name)
    ax.set_xlabel('Refinement step k')
    ax.set_ylabel('σ (pred − truth)')
    ax.set_title(f'Parameter σ vs Refinement Step  [{tag}]')
    ax.set_xticks(steps)
    ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    _save(fig, os.path.join(out_dir, f'convergence_{tag}.png'))


def plot_all(r_x0_steps, r_hit, x_pos, out_dir, tag):
    import matplotlib.pyplot as plt
    K = len(r_x0_steps) - 1

    # 最终步参数残差
    fig, axes = plt.subplots(1, 5, figsize=(22, 4))
    for p in range(D_STATE):
        _panel(axes[p], r_x0_steps[K][:, p])
        axes[p].set_title(f'x=0  {PARAM_NAMES[p]}  (step {K})', fontsize=9)
        axes[p].set_xlabel('pred − truth', fontsize=8)
    fig.suptitle(f'x=0 Residuals  [{tag}]')
    plt.tight_layout()
    _save(fig, os.path.join(out_dir, f'x0_{tag}.png'))

    # 各层 hit 残差
    fig, axes = plt.subplots(N_LAYERS, 2, figsize=(10, 2.6*N_LAYERS),
                             squeeze=False)
    for t in range(N_LAYERS):
        for d, name in enumerate(['y [cm]', 'z [cm]']):
            ax = axes[t][d]
            _panel(ax, r_hit[:, t, d])
            if t == 0: ax.set_title(f'Hit resid {name}', fontsize=9)
            if d == 0: ax.set_ylabel(
                f'Layer {t}  x={float(x_pos[t]):.0f}cm', fontsize=7.5)
    fig.suptitle(f'Hit Residuals  [{tag}]', y=1.001)
    plt.tight_layout(rect=[0, 0, 1, 1])
    _save(fig, os.path.join(out_dir, f'hits_{tag}.png'))

    # σ vs 层号
    layers = np.arange(N_LAYERS)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for d, name in enumerate(['y hit σ [cm]', 'z hit σ [cm]']):
        ax = axes[d]
        ax.plot(layers, [np.std(r_hit[:, t, d])  for t in range(N_LAYERS)],
                's-', lw=2, label='σ')
        ax.plot(layers, [np.mean(r_hit[:, t, d]) for t in range(N_LAYERS)],
                'd--', lw=1.2, label='μ', alpha=0.7)
        ax.axhline(SIGMA_HIT, color='red', lw=1.2, ls=':', label='σ_hit')
        ax.axhline(0, color='gray', lw=0.5)
        ax.set_title(name); ax.set_xlabel('Layer')
        ax.set_xticks(layers); ax.legend(fontsize=7); ax.grid(True, alpha=0.25)
    fig.suptitle(f'σ vs Layer  [{tag}]')
    plt.tight_layout()
    _save(fig, os.path.join(out_dir, f'sigma_{tag}.png'))


def plot_training(hist, out_dir, tag):
    import matplotlib.pyplot as plt
    ep = range(1, len(hist['train']) + 1)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.semilogy(ep, hist['train'], label='Train loss')
    ax.semilogy(ep, hist['val'],   label='Val L_hit (final step)')
    ax.set_xlabel('Epoch')
    ax.set_title(f'Loss  [{tag}]')
    ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    _save(fig, os.path.join(out_dir, f'train_{tag}.png'))

# ─────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────

def main():
    pa = argparse.ArgumentParser()
    pa.add_argument('--data_dir',    default='./data')
    pa.add_argument('--out_dir',     default='./iter_output')
    pa.add_argument('--epochs',      type=int,   default=200)
    pa.add_argument('--batch',       type=int,   default=None)
    pa.add_argument('--lr',          type=float, default=3e-4)   # ← 降低（原1e-3）
    # InitNet 超参
    pa.add_argument('--d_model',     type=int,   default=64)
    pa.add_argument('--n_heads',     type=int,   default=4)
    pa.add_argument('--n_layers',    type=int,   default=2)
    pa.add_argument('--d_ffn',       type=int,   default=128)
    # RefineNet 超参（默认与 InitNet 相同）
    pa.add_argument('--d_model_r',   type=int,   default=None)
    pa.add_argument('--n_heads_r',   type=int,   default=None)
    pa.add_argument('--n_layers_r',  type=int,   default=None)
    pa.add_argument('--d_ffn_r',     type=int,   default=None)
    # 迭代次数
    pa.add_argument('--K',           type=int,   default=4,
                    help='精化步数（K=0 退化为原始 Transformer）')
    pa.add_argument('--dropout',     type=float, default=0.0)
    # LR 调度
    pa.add_argument('--warmup',      type=int,   default=5,
                    help='线性 warmup epoch 数，从 lr/10 线性升到 lr')
    pa.add_argument('--patience',    type=int,   default=10)      # ← 收紧（原20）
    pa.add_argument('--factor',      type=float, default=0.5)
    pa.add_argument('--min_lr',      type=float, default=1e-6)
    # Bias 惩罚
    pa.add_argument('--lambda_bias', type=float, default=0.1,
                    help='bias 惩罚强度，0=关闭，建议 0.1~1.0')
    pa.add_argument('--no_amp',      action='store_true')
    pa.add_argument('--eval_only',   action='store_true')
    pa.add_argument('--ckpt',        default=None)
    pa.add_argument('--tag',         default=None)
    args = pa.parse_args()

    if args.tag is None:
        args.tag = f'iter_K{args.K}_{args.epochs}ep'

    os.makedirs(args.out_dir, exist_ok=True)
    dev     = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    bs      = args.batch or (2048 if dev.type == 'cuda' else 256)
    use_amp = dev.type == 'cuda' and _AMP and not args.no_amp
    print(f'Device: {dev}  |  AMP: {use_amp}  |  Batch: {bs}')

    x_pos      = np.load(os.path.join(args.data_dir, 'normalization.npz'))['x_pos']
    x_pos_t    = torch.tensor(x_pos, dtype=torch.float32, device=dev)
    x_pos_list = x_pos_t.tolist()

    nw  = 4 if dev.type == 'cuda' else 2
    lkw = dict(batch_size=bs, num_workers=nw,
               pin_memory=dev.type == 'cuda', persistent_workers=nw > 0)

    model = IterativeTracker(
        K          = args.K,
        d_model    = args.d_model,
        n_heads    = args.n_heads,
        n_layers   = args.n_layers,
        d_ffn      = args.d_ffn,
        dropout    = args.dropout,
        d_model_r  = args.d_model_r,
        n_heads_r  = args.n_heads_r,
        n_layers_r = args.n_layers_r,
        d_ffn_r    = args.d_ffn_r,
    ).to(dev)

    n_par      = sum(p.numel() for p in model.parameters())
    n_init     = sum(p.numel() for p in model.init_net.parameters())
    n_refine   = sum(p.numel() for p in model.refine_net.parameters())
    print(f'Total parameters : {n_par:,}')
    print(f'  InitNet        : {n_init:,}')
    print(f'  RefineNet      : {n_refine:,}  (shared, K={args.K} steps)')
    print(f'  d_model={args.d_model}  n_heads={args.n_heads}'
          f'  n_layers={args.n_layers}  d_ffn={args.d_ffn}  K={args.K}')

    if args.eval_only:
        assert args.ckpt, '--ckpt required for eval_only'
        model.load_state_dict(
            torch.load(args.ckpt, map_location=dev, weights_only=True))
        print(f'Loaded: {args.ckpt}')
    else:
        tr_ds  = TrackDataset(os.path.join(args.data_dir, 'train.npz'))
        va_ds  = TrackDataset(os.path.join(args.data_dir, 'val.npz'))
        tr_ldr = DataLoader(tr_ds, shuffle=True,  **lkw)
        va_ldr = DataLoader(va_ds, shuffle=False, **lkw)
        print(f'Train {len(tr_ds):,}  Val {len(va_ds):,}')

        opt    = torch.optim.Adam(model.parameters(), lr=args.lr)
        sch    = torch.optim.lr_scheduler.ReduceLROnPlateau(
                     opt, patience=args.patience,
                     factor=args.factor, min_lr=args.min_lr)
        scaler = GradScaler('cuda') if use_amp else None

        hist      = {'train': [], 'val': []}
        best_val  = float('inf')
        ckpt_path = os.path.join(args.out_dir, 'best.pt')
        bad_epochs = 0          # 连续退化 epoch 计数
        ES_PATIENCE = 15        # 连续退化超过此值则停止（原30）
        ES_RATIO    = 100.0     # val 比 best 差此倍数时计为退化（原5，改大以只拦截爆炸）
        EXPLOSION   = 1000.0    # val 比 best 差此倍数时立即停止（单epoch爆炸）

        print('\n' + '='*60)
        print(f'Training — IterativeTracker  K={args.K}')
        print(f'  lr={args.lr}  warmup={args.warmup}ep'
              f'  clip=1.0  patience={args.patience}  λ_bias={args.lambda_bias}')
        print('='*60)
        print(f"{'Ep':>6}  {'tr_loss':>12}  {'va_hit_K':>12}  {'lr':>8}")

        for ep in range(1, args.epochs + 1):

            # 线性 warmup：epoch 1~warmup 从 lr/10 线性升到 lr
            if args.warmup > 0 and ep <= args.warmup:
                wf = (ep / args.warmup)           # 0.2, 0.4, ..., 1.0
                for pg in opt.param_groups:
                    pg['lr'] = args.lr * max(wf, 0.1)

            tr = run_epoch(model, tr_ldr, x_pos_t, x_pos_list,
                           optimizer=opt, scaler=scaler, use_amp=use_amp,
                           lambda_bias=args.lambda_bias)
            va = run_epoch(model, va_ldr, x_pos_t, x_pos_list)

            # warmup 结束后才让 scheduler 介入
            if ep > args.warmup:
                sch.step(va)

            hist['train'].append(tr)
            hist['val'].append(va)

            if va < best_val:
                best_val = va
                bad_epochs = 0
                torch.save(model.state_dict(), ckpt_path)
            else:
                # 检测退化
                if best_val < float('inf') and va > best_val * ES_RATIO:
                    bad_epochs += 1
                else:
                    bad_epochs = max(0, bad_epochs - 1)

            # NaN 检测：立即停止并回滚
            if math.isnan(tr) or math.isnan(va):
                print(f'\n[NaN at epoch {ep}] Rolling back to best={best_val:.6f}')
                model.load_state_dict(
                    torch.load(ckpt_path, map_location=dev, weights_only=True))
                break

            # 单 epoch 爆炸检测：立即回滚并降 lr 重试
            if best_val < float('inf') and va > best_val * EXPLOSION:
                print(f'\n[Explosion at epoch {ep}]'
                      f' va={va:.6f} >> best={best_val:.6f}  Rolling back.')
                model.load_state_dict(
                    torch.load(ckpt_path, map_location=dev, weights_only=True))
                # 强制降 lr
                for pg in opt.param_groups:
                    pg['lr'] = max(pg['lr'] * 0.5, args.min_lr)
                bad_epochs = 0
                print(f'  lr reduced to {opt.param_groups[0]["lr"]:.1e}')

            # Early stopping
            if bad_epochs >= ES_PATIENCE:
                print(f'\n[Early stopping at epoch {ep}]'
                      f' val={va:.6f} >> best={best_val:.6f}')
                break

            if ep % 10 == 0 or ep == 1:
                lr_cur = opt.param_groups[0]['lr']
                print(f'{ep:6d}  {tr:12.6f}  {va:12.6f}  {lr_cur:8.1e}')

        print(f'\nBest val L_hit (final step): {best_val:.6f}  →  {ckpt_path}')
        plot_training(hist, args.out_dir, args.tag)
        model.load_state_dict(
            torch.load(ckpt_path, map_location=dev, weights_only=True))

    # 评估
    te_ds  = TrackDataset(os.path.join(args.data_dir, 'test.npz'))
    te_ldr = DataLoader(te_ds, shuffle=False, **lkw)
    print(f'\nTest {len(te_ds):,}')

    r_x0_steps, r_hit = evaluate(model, te_ldr, x_pos_t, x_pos_list)
    print_results(r_x0_steps, r_hit, x_pos)
    plot_convergence(r_x0_steps, args.out_dir, args.tag)
    plot_all(r_x0_steps, r_hit, x_pos, args.out_dir, args.tag)
    np.savez(os.path.join(args.out_dir, f'results_{args.tag}.npz'),
             r_hit=r_hit,
             **{f'r_x0_step{k}': r for k, r in enumerate(r_x0_steps)})
    print('\ndone')


if __name__ == '__main__':
    main()
