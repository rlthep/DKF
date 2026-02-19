"""
generate_dataset.py
====================
从 simulation.py 生成 DKF 离线训练数据，保存为 .npz。

每个事例存储：
  hits        : (10, 2)  各层测量值 [y, z]（已加高斯噪声）
  x_pos       : (10,)    各层 x 坐标 [cm]
  truth_x0    : (5,)     x=0 平面真值 [y, z, ty, tz, qop]
  truth_layers: (10, 5)  各层真值（从 x=0 解析传播）
  params      : (5,)     生成参数 [y0, z0, phi, theta, inv_p]
  hit_mask    : (10,)    各层是否有有效 Hit（本仿真全为 True）

规模（由命令行参数控制）：
  默认：总 10 万事例，按 train=0.70, val=0.15, test=0.15 划分
  快速测试：python generate_dataset.py --total 1000 --out_dir ./data
"""

import argparse
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from simulation import (generate_events, get_hits_for_track,
                        helix_intersect_plane_x, B_FIELD_T, YZ_SIGMA_CM)
from geometry import Detector, DetectorConfig

# ─────────────────────────────────────────────────────────────────
# Truth computation
# ─────────────────────────────────────────────────────────────────

def truth_at_x0(y0, z0, phi, theta, inv_p):
    """
    解析计算 x=0 平面的径迹状态。
    state = [y, z, ty, tz, qop]
    """
    ty  = np.tan(phi)
    tz  = np.cos(theta) / (np.sin(theta) * np.cos(phi) + 1e-12)
    return np.array([y0, z0, ty, tz, float(inv_p)])


def truth_at_layer(y0, z0, phi, theta, inv_p, x_plane, charge=1):
    """
    计算螺旋线与 x=x_plane 的精确交点处的状态 [y, z, ty, tz, qop]。
    利用 simulation.py 的 helix_intersect_plane_x。
    """
    inter = helix_intersect_plane_x(
        0.0, y0, z0, phi, theta, inv_p,
        x_plane, charge=charge, B=B_FIELD_T)
    if inter is None:
        return None
    s, x, y, z = inter
    # 局部切线方向（与 ekf_tracker 一致）
    p  = 1.0 / (float(inv_p) + 1e-12)
    norm = np.sqrt(1 + np.tan(phi)**2 + (np.cos(theta)/(np.sin(theta)*np.cos(phi)+1e-12))**2)
    # 直接从螺旋线参数化求切线
    from simulation import _helix_params
    hp = _helix_params(0.0, y0, phi, theta, inv_p, charge=charge, B=B_FIELD_T)
    if hp is None:
        return None
    R, cx, cy, angle0, sign, pzop = (
        hp['R_cm'], hp['cx'], hp['cy'], hp['angle0'], hp['sign'], hp['p_z_over_p'])
    alpha = angle0 - sign * s / R
    px_dir = sign * np.sin(alpha)   # dx/ds 方向
    py_dir = sign * np.cos(alpha)   # dy/ds 方向
    if abs(px_dir) < 1e-9:
        return None
    ty = py_dir / px_dir
    # tz = (pz/p) / (px/p * norm_factor)
    sin_theta = np.sin(theta)
    tz = pzop / (px_dir / 1.0)   # pzop = pz/p, px/p = sin(theta)*cos(phi)/norm ... 近似
    # 更精确：用矢量分量
    p_T = p * sin_theta
    if p_T < 1e-9:
        return None
    p_x_at_s = p * px_dir
    p_z_at_s = p * pzop
    p_y_at_s = p * py_dir
    if abs(p_x_at_s) < 1e-9:
        return None
    ty_at_s = p_y_at_s / p_x_at_s
    tz_at_s = p_z_at_s / p_x_at_s
    qop = float(inv_p)
    return np.array([y, z, ty_at_s, tz_at_s, qop])


# ─────────────────────────────────────────────────────────────────
# Normalization constants (物理量程归一化)
# ─────────────────────────────────────────────────────────────────
#   归一化后各参数应落在 [-1, 1] 附近

NORM_CENTER = np.array([0.0,   0.0,   0.0,    0.0,    0.998])
NORM_SCALE  = np.array([50.0,  50.0,  0.09,   0.09,   0.004])
# qop: sin(theta)/p_T, theta in [85°,95°], p_T=1 → qop ∈ [0.9962, 1.0]
# center=0.998, scale=0.004 → 范围 [-0.5, 0.5] ✓

def normalize_state(state):
    """(5,) or (N,5) → 归一化"""
    return (state - NORM_CENTER) / NORM_SCALE

def denormalize_state(state_norm):
    """逆归一化"""
    return state_norm * NORM_SCALE + NORM_CENTER

def normalize_hit(hit):
    """hit [y,z] → 归一化：除以探测器半宽 50 cm"""
    return hit / 50.0


# ─────────────────────────────────────────────────────────────────
# Single-event data builder
# ─────────────────────────────────────────────────────────────────

def build_event(y0, z0, phi, theta, inv_p, det, x_pos, rng):
    """
    生成一个事例的完整数据。
    返回 dict 或 None（若 hits 不足）。
    """
    hits_raw = get_hits_for_track(
        0.0, y0, z0, phi, theta, inv_p,
        charge=1, detector=det, rng=rng)

    # 要求全部 10 层都有 Hit（本仿真几乎总是满足）
    hits_by_layer = {}
    for h in hits_raw:
        hits_by_layer[h['layer']] = (h['y'], h['z'])

    n_layers = len(x_pos)
    hit_mask = np.zeros(n_layers, dtype=bool)
    hits_arr = np.zeros((n_layers, 2), dtype=np.float32)
    for l in range(n_layers):
        if l in hits_by_layer:
            hit_mask[l] = True
            hits_arr[l, 0] = hits_by_layer[l][0]   # y
            hits_arr[l, 1] = hits_by_layer[l][1]   # z

    if hit_mask.sum() < 3:
        return None

    # ── Truth at x=0 ─────────────────────────────────────────────
    t_x0 = truth_at_x0(y0, z0, phi, theta, inv_p).astype(np.float32)

    # ── Truth at each layer ───────────────────────────────────────
    truth_layers = np.zeros((n_layers, 5), dtype=np.float32)
    layer_mask   = np.zeros(n_layers, dtype=bool)
    for l in range(n_layers):
        t_l = truth_at_layer(y0, z0, phi, theta, inv_p, x_pos[l])
        if t_l is not None:
            truth_layers[l] = t_l.astype(np.float32)
            layer_mask[l] = True

    return {
        'hits':          hits_arr,                           # (10, 2) raw cm
        'hits_norm':     normalize_hit(hits_arr).astype(np.float32),  # (10, 2)
        'hit_mask':      hit_mask,                           # (10,) bool
        'truth_x0':      t_x0,                              # (5,)  raw
        'truth_x0_norm': normalize_state(t_x0).astype(np.float32),    # (5,)
        'truth_layers':  truth_layers,                       # (10, 5) raw
        'truth_layers_norm': normalize_state(truth_layers).astype(np.float32),  # (10,5)
        'layer_mask':    layer_mask,                         # (10,) bool
        'params':        np.array([y0, z0, phi, theta, float(inv_p)], dtype=np.float32),
    }


# ─────────────────────────────────────────────────────────────────
# Dataset generation
# ─────────────────────────────────────────────────────────────────

def generate_split(params, det, x_pos, seed_offset=0, verbose=True):
    """生成一组事例，返回 list of dicts。"""
    rng = np.random.default_rng(seed_offset)
    events = []
    n_skip = 0
    for i, (y0, z0, phi, theta, inv_p) in enumerate(params):
        ev = build_event(y0, z0, phi, theta, inv_p, det, x_pos, rng)
        if ev is None:
            n_skip += 1
        else:
            events.append(ev)
        if verbose and (i + 1) % 100 == 0:
            print(f'    {i+1}/{len(params)} events processed, {n_skip} skipped')
    return events


def events_to_npz(events, path):
    """将事例列表堆叠成 numpy 数组并保存。"""
    if not events:
        print(f'  [警告] 无有效事例，跳过保存 {path}')
        return
    arrays = {}
    for key in events[0].keys():
        arrays[key] = np.stack([ev[key] for ev in events], axis=0)
    np.savez_compressed(path, **arrays)
    n = len(events)
    print(f'  已保存 {n} 事例 → {path}')
    for k, v in arrays.items():
        print(f'    {k:25s}: {v.shape}  dtype={v.dtype}')


# ─────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='生成 DKF 训练数据集')
    parser.add_argument('--total',   type=int, default=100000, help='总事例数（默认 10 万）')
    parser.add_argument('--train',   type=float, default=0.70, help='训练集比例')
    parser.add_argument('--val',     type=float, default=0.15, help='验证集比例')
    parser.add_argument('--seed',    type=int, default=42)
    parser.add_argument('--out_dir', type=str, default='./data')
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    n_total = args.total
    n_train = int(n_total * args.train)
    n_val   = int(n_total * args.val)
    n_test  = n_total - n_train - n_val

    print('=' * 60)
    print('DKF 数据集生成')
    print(f'  总事例: {n_total}  (train={n_train}, val={n_val}, test={n_test})')
    print(f'  输出目录: {args.out_dir}')
    print('=' * 60)

    # 生成全部参数（固定 seed 保证可复现）
    all_params = generate_events(n_events=n_total, seed=args.seed)

    det   = Detector()
    x_pos = det.get_all_x()

    # 保存归一化常数（训练时需要）
    norm_path = os.path.join(args.out_dir, 'normalization.npz')
    np.savez(norm_path,
             norm_center=NORM_CENTER,
             norm_scale=NORM_SCALE,
             x_pos=x_pos)
    print(f'  归一化常数 → {norm_path}')

    splits = [
        ('train', all_params[:n_train],              args.seed + 1),
        ('val',   all_params[n_train:n_train+n_val], args.seed + 2),
        ('test',  all_params[n_train+n_val:],         args.seed + 3),
    ]

    for name, params, seed_off in splits:
        print(f'\n[{name}]  {len(params)} 事例')
        events = generate_split(params, det, x_pos, seed_offset=seed_off)
        path   = os.path.join(args.out_dir, f'{name}.npz')
        events_to_npz(events, path)

    print('\n✓ 数据集生成完成')

    # 简单验证
    print('\n── 验证 train.npz ──')
    d = np.load(os.path.join(args.out_dir, 'train.npz'))
    hits     = d['hits']          # (N, 10, 2)
    t_layers = d['truth_layers']  # (N, 10, 5)
    t_x0     = d['truth_x0']      # (N, 5)
    print(f'  hits shape      : {hits.shape}')
    print(f'  truth_layers    : {t_layers.shape}')
    print(f'  truth_x0        : {t_x0.shape}')
    print(f'  y0 mean±std     : {t_x0[:,0].mean():.5f} ± {t_x0[:,0].std():.5f} cm')
    print(f'  qop mean±std    : {t_x0[:,4].mean():.5f} ± {t_x0[:,4].std():.5f}')
    print(f'  hits y range    : [{hits[:,:,0].min():.2f}, {hits[:,:,0].max():.2f}] cm')


if __name__ == '__main__':
    main()
