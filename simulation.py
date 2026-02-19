"""
单粒子模拟：探测器沿 X 轴，磁场沿 Z；顶点在 x=0 平面 (0, y0, z0)。

参考面为 x=0 平面；顶点在该平面上对 y、z 做高斯弥散。
五参数 (y0, z0, phi, theta, 1/p)：
- y0, z0: x=0 平面上顶点的 y、z 坐标 [cm]，高斯 σ=0.01 cm
- theta: 轨迹方向与 Z 轴夹角 [rad]，85°~95° 均匀
- phi: [rad]，-5°~5° 均匀（XY 平面方位角）
- 固定 p_T = 1 GeV（相对 B 的横向动量），inv_p = sin(theta)/p_T
- 动量：p_z = p*cos(theta)，p_T = p*sin(theta)，p_x = p_T*cos(phi)，p_y = p_T*sin(phi)
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'SimSun', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 模拟参数（顶点在 x=0 平面上对 y、z 的弥散）
YZ_SIGMA_CM = 0.01       # x=0 平面上顶点 y、z 偏差 0.1 mm
PT_GEV = 1.0
THETA_DEG_MIN = 85
THETA_DEG_MAX = 95
PHI_DEG_MIN = -5         # phi 范围 [度]，-5°~5° 均匀
PHI_DEG_MAX = 5
B_FIELD_T = 1.0           # 磁场 [T]，沿 Z
# 画图显示范围（放大以显示整体）
VIS_X_MIN = -100.0        # X 轴范围 [cm]
VIS_X_MAX = 100.0
VIS_YZ_HALF = 80.0        # Y/Z 轴显示 ±80 cm
TRACK_X_MAX = 120.0       # 轨迹计算到 120 cm，便于看到整体弯曲
LOCAL_AXIS_LEN = 12.0     # 探测器局部坐标系轴在 3D 图中的显示长度 [cm]


def generate_events(n_events=10000, seed=42):
    """
    顶点在 x=0 平面 (0, y0, z0)，对 y0、z0 做高斯弥散。五参数: (y0, z0, phi, theta, 1/p)。
    返回 shape (n_events, 5)，列顺序 [y0, z0, phi, theta, inv_p]。
    """
    rng = np.random.default_rng(seed)
    y0 = rng.normal(0, YZ_SIGMA_CM, size=n_events)
    z0 = rng.normal(0, YZ_SIGMA_CM, size=n_events)
    phi = rng.uniform(np.deg2rad(PHI_DEG_MIN), np.deg2rad(PHI_DEG_MAX), size=n_events)
    theta = rng.uniform(np.deg2rad(THETA_DEG_MIN), np.deg2rad(THETA_DEG_MAX), size=n_events)
    inv_p = np.sin(theta) / PT_GEV
    return np.column_stack([y0, z0, phi, theta, inv_p])


def trajectory_points(x0, y0, z0, phi, theta, x_min=0.0, x_max=90.0, n_pts=200):
    """直线轨迹（无磁场），theta 为与 Z 轴夹角。顶点 (x0, y0, z0)。"""
    x = np.linspace(max(float(x_min), float(x0)), float(x_max), n_pts)
    dx = x - x0
    stcp = np.sin(theta) * np.cos(phi) + 1e-12
    s = dx / stcp
    y = y0 + s * np.sin(theta) * np.sin(phi)
    z = z0 + s * np.cos(theta)
    return np.column_stack([x, y, z])


def _helix_params(x0, y0, phi, theta, inv_p, charge=1, B=B_FIELD_T):
    """从五参数得到螺旋线几何量：R_cm, cx, cy, angle0, sign, p_z_over_p。若 p_T≈0 返回 None。"""
    p = 1.0 / (float(inv_p) + 1e-12)
    p_T = p * np.sin(theta)
    p_z = p * np.cos(theta)
    p_x = p_T * np.cos(phi)
    p_y = p_T * np.sin(phi)
    if p_T < 1e-9:
        return None
    R_cm = 100.0 * p_T / (0.3 * B)
    sign = np.sign(charge)
    cx = x0 - R_cm * p_y / p_T
    cy = y0 + R_cm * p_x / p_T
    angle0 = np.arctan2(p_x, p_y)
    return {
        'R_cm': R_cm, 'cx': cx, 'cy': cy, 'angle0': angle0,
        'sign': sign, 'p_z_over_p': p_z / p,
    }


def helix_intersect_plane_x(x0, y0, z0, phi, theta, inv_p, x_plane, charge=1, B=B_FIELD_T):
    """
    求螺旋线与平面 x = x_plane 的交点（第一个 s>=0 的穿越点）。顶点 (x0, y0, z0)。
    返回 (s, x, y, z) 或 None。
    """
    hp = _helix_params(x0, y0, phi, theta, inv_p, charge=charge, B=B)
    if hp is None:
        return None
    R, cx, cy, angle0, sign, p_z_over_p = hp['R_cm'], hp['cx'], hp['cy'], hp['angle0'], hp['sign'], hp['p_z_over_p']
    delta = (x_plane - cx) / (R + 1e-12)
    if abs(delta) > 1.0:
        return None
    ac = np.arccos(np.clip(delta, -1.0, 1.0))
    s1 = R / sign * (angle0 - ac)
    s2 = R / sign * (angle0 + ac)
    candidates = [s for s in (s1, s2) if s >= 0]
    if not candidates:
        return None
    s = min(candidates)
    x = x_plane
    y = cy - R * np.sin(angle0 - sign * s / R)
    z = z0 + s * p_z_over_p
    return (s, x, y, z)


def get_hits_for_track(x0, y0, z0, phi, theta, inv_p, charge=1, detector=None, B=B_FIELD_T, rng=None):
    """
    计算一条螺旋线与各探测器平面的交点，再在探测器局部坐标系下按分辨率做二维高斯弥散，得到 Hit。
    顶点 (x0, y0, z0)；参考面 x=0 时顶点在 (0, y0, z0)，对 y、z 弥散。
    返回 list of Hit。
    """
    from geometry import Detector
    det = detector or Detector()
    if rng is None:
        rng = np.random.default_rng()
    sigma = getattr(det.config, 'measurement_sigma', 0.001)
    hits = []
    for layer_id in range(det.n_layers):
        x_plane = det.get_layer_x(layer_id)
        inter = helix_intersect_plane_x(x0, y0, z0, phi, theta, inv_p, x_plane, charge=charge, B=B)
        if inter is None:
            continue
        s, x, y, z = inter
        if not det.plane_contains(layer_id, y, z):
            continue
        # 局部坐标系：local_x = 全局 Z, local_y = 全局 Y
        local_x = float(z)
        local_y = float(y)
        # 两维独立高斯弥散（探测器分辨）
        local_x_smeared = local_x + rng.normal(0, sigma)
        local_y_smeared = local_y + rng.normal(0, sigma)
        # 转回全局：(x, y, z) = (x_plane, local_y_smeared, local_x_smeared)；并保存真值供残差计算
        hits.append({
            'layer': layer_id,
            'x': float(x_plane),
            'y': float(local_y_smeared),
            'z': float(local_x_smeared),
            'local_x_true': local_x,
            'local_y_true': local_y,
        })
    return hits


def helix_trajectory_points(x0, y0, z0, phi, theta, inv_p, charge=1, B=B_FIELD_T, x_min=0.0, x_max=90.0, n_pts=500):
    """磁场沿 Z，顶点 (x0, y0, z0)。theta=与Z轴夹角。"""
    p = 1.0 / (inv_p + 1e-12)
    p_T = p * np.sin(theta)
    p_z = p * np.cos(theta)
    p_x = p_T * np.cos(phi)
    p_y = p_T * np.sin(phi)
    if p_T < 1e-9:
        return trajectory_points(x0, y0, z0, phi, theta, x_min, x_max, n_pts)
    R_cm = 100.0 * p_T / (0.3 * B)
    sign = np.sign(charge)
    cx = x0 - R_cm * p_y / p_T
    cy = y0 + R_cm * p_x / p_T
    angle0 = np.arctan2(p_x, p_y)
    s_max = 2.0 * np.pi * R_cm * 3
    s_arr = np.linspace(0, s_max, n_pts * 4)
    xx = cx + R_cm * np.cos(angle0 - sign * s_arr / R_cm)
    yy = cy - R_cm * np.sin(angle0 - sign * s_arr / R_cm)
    zz = z0 + s_arr * (p_z / p)
    over = np.where(xx > x_max)[0]
    end = over[0] if len(over) else len(xx)
    if end < 2:
        return trajectory_points(x0, y0, z0, phi, theta, x_min, x_max, n_pts)
    xx, yy, zz = xx[:end], yy[:end], zz[:end]
    idx = np.linspace(0, len(xx) - 1, min(n_pts, len(xx))).astype(int)
    return np.column_stack([xx[idx], yy[idx], zz[idx]])


def plot_trajectories_with_geometry(n_particles=5, seed=42, save_path='trajectories_with_detector.png'):
    """3D 图：将现在的 y 轴替换为 z 轴，即显示 (X, Z, Y)。"""
    from geometry import Detector
    det = Detector()
    x_pos = det.get_all_x()
    half = det.plane_half
    params = generate_events(n_events=n_particles, seed=seed)
    rng = np.random.default_rng(seed)
    fig = plt.figure(figsize=(14, 7))
    ax = fig.add_subplot(111, projection='3d')
    for i, x in enumerate(x_pos):
        y = np.linspace(-half, half, 2)
        z = np.linspace(-half, half, 2)
        Y, Z = np.meshgrid(y, z)
        X = np.full_like(Y, x)
        ax.plot_surface(X, Z, Y, alpha=0.25, color='steelblue', edgecolor='navy', linewidth=0.5)
        ax.text(x, 0, half + 5, f'x={x:.0f}cm', fontsize=8, ha='center')
        # 局部坐标系：原点为探测器中心，局部 x = 全局 Z，局部 y = 全局 Y
        L = LOCAL_AXIS_LEN
        is_first = (i == 0)
        ax.plot([x, x], [0, L], [0, 0], color='red', linewidth=2, label='局部 x (Z)' if is_first else None)
        ax.plot([x, x], [0, 0], [0, L], color='darkgreen', linewidth=2, label='局部 y (Y)' if is_first else None)
    colors = ['green', 'red', 'orange', 'purple', 'brown']
    hit_plotted = False
    for i in range(n_particles):
        y0, z0, phi, theta, inv_p = params[i, 0], params[i, 1], params[i, 2], params[i, 3], params[i, 4]
        traj = helix_trajectory_points(0, y0, z0, phi, theta, inv_p, charge=1, x_min=0, x_max=TRACK_X_MAX, n_pts=300)
        ax.plot(traj[:, 0], traj[:, 2], traj[:, 1], color=colors[i % len(colors)], linewidth=2, alpha=0.85, label=f'粒子 {i+1}')
        hits = get_hits_for_track(0, y0, z0, phi, theta, inv_p, charge=1, detector=det, rng=rng)
        if hits:
            hx = [h['x'] for h in hits]
            hy = [h['y'] for h in hits]
            hz = [h['z'] for h in hits]
            ax.scatter(hx, hz, hy, color=colors[i % len(colors)], s=80, marker='o', edgecolors='black', linewidths=1.2, zorder=5)
            if not hit_plotted:
                ax.scatter([], [], [], color='gray', s=80, marker='o', edgecolors='black', linewidths=1.2, label='Hit')
                hit_plotted = True
    ax.set_xlabel('X [cm]')
    ax.set_ylabel('Z [cm]')
    ax.set_zlabel('Y [cm]')
    ax.set_xlim(VIS_X_MIN, VIS_X_MAX)
    ax.set_ylim(-VIS_YZ_HALF, VIS_YZ_HALF)
    ax.set_zlim(-VIS_YZ_HALF, VIS_YZ_HALF)
    ax.view_init(elev=20, azim=-60)
    ax.set_title('探测器沿 X 轴 + 磁场沿 Z：5 条粒子轨迹（螺旋线）')
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.4)
    plt.tight_layout()
    plt.savefig(save_path, dpi=180, bbox_inches='tight')
    print(f"✓ 轨迹+几何图已保存: {save_path}")
    plt.close()


def plot_trajectories_zx_with_geometry(n_particles=5, seed=42, save_path='trajectories_zx_with_detector.png'):
    """Z-X 平面投影：横轴 Z，纵轴 X。探测器层在 X=10,20,...,80，每层 Z∈[-50,50]。"""
    from geometry import Detector
    det = Detector()
    x_pos = det.get_all_x()
    half = det.plane_half
    params = generate_events(n_events=n_particles, seed=seed)
    rng = np.random.default_rng(seed)
    fig, ax = plt.subplots(1, 1, figsize=(10, 8))
    # 探测器：每层在 X=x_pos[i]，Z 方向 [-half, half]；横轴 Z、纵轴 X
    z_span = np.linspace(-half, half, 50)
    ax.fill_between(z_span, x_pos[0], x_pos[-1], color='steelblue', alpha=0.08, label='探测器 (Z-X 接受度)')
    for x in x_pos:
        ax.hlines(x, -half, half, colors='steelblue', linewidth=1.2, alpha=0.6)
    colors = ['green', 'red', 'orange', 'purple', 'brown']
    hit_plotted = False
    for i in range(n_particles):
        y0, z0, phi, theta, inv_p = params[i, 0], params[i, 1], params[i, 2], params[i, 3], params[i, 4]
        traj = helix_trajectory_points(0, y0, z0, phi, theta, inv_p, charge=1, x_min=0, x_max=TRACK_X_MAX, n_pts=300)
        ax.plot(traj[:, 2], traj[:, 0], color=colors[i % len(colors)], linewidth=2, alpha=0.85, label=f'粒子 {i+1}')
        hits = get_hits_for_track(0, y0, z0, phi, theta, inv_p, charge=1, detector=det, rng=rng)
        if hits:
            hz = [h['z'] for h in hits]
            hx = [h['x'] for h in hits]
            ax.scatter(hz, hx, color=colors[i % len(colors)], s=80, marker='o', edgecolors='black', linewidths=1.2, zorder=5)
            if not hit_plotted:
                ax.scatter([], [], color='gray', s=80, marker='o', edgecolors='black', linewidths=1.2, label='Hit')
                hit_plotted = True
    ax.set_xlabel('Z [cm]')
    ax.set_ylabel('X [cm]')
    ax.set_title('Z-X 平面投影：探测器与 5 条粒子轨迹')
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.4)
    ax.set_xlim(-VIS_YZ_HALF, VIS_YZ_HALF)
    ax.set_ylim(VIS_X_MIN, VIS_X_MAX)
    plt.tight_layout()
    plt.savefig(save_path, dpi=180, bbox_inches='tight')
    print(f"✓ Z-X 投影+几何图已保存: {save_path}")
    plt.close()


def plot_trajectories_xy_with_geometry(n_particles=5, seed=42, save_path='trajectories_xy_with_detector.png'):
    """X-Y 平面投影：横轴 X，纵轴 Y。探测器层在 X=10,20,...,80，每层 Y∈[-50,50]。"""
    from geometry import Detector
    det = Detector()
    x_pos = det.get_all_x()
    half = det.plane_half
    params = generate_events(n_events=n_particles, seed=seed)
    rng = np.random.default_rng(seed)
    fig, ax = plt.subplots(1, 1, figsize=(10, 8))
    # 探测器：每层在 X=x_pos[i]，Y 方向 [-half, half]；横轴 X、纵轴 Y
    x_span = np.linspace(x_pos[0], x_pos[-1], 50)
    ax.fill_between(x_span, -half, half, color='steelblue', alpha=0.08, label='探测器 (X-Y 接受度)')
    for x in x_pos:
        ax.axvline(x, color='steelblue', linewidth=1.2, alpha=0.6)
    colors = ['green', 'red', 'orange', 'purple', 'brown']
    hit_plotted = False
    for i in range(n_particles):
        y0, z0, phi, theta, inv_p = params[i, 0], params[i, 1], params[i, 2], params[i, 3], params[i, 4]
        traj = helix_trajectory_points(0, y0, z0, phi, theta, inv_p, charge=1, x_min=0, x_max=TRACK_X_MAX, n_pts=300)
        ax.plot(traj[:, 0], traj[:, 1], color=colors[i % len(colors)], linewidth=2, alpha=0.85, label=f'粒子 {i+1}')
        hits = get_hits_for_track(0, y0, z0, phi, theta, inv_p, charge=1, detector=det, rng=rng)
        if hits:
            hx = [h['x'] for h in hits]
            hy = [h['y'] for h in hits]
            ax.scatter(hx, hy, color=colors[i % len(colors)], s=80, marker='o', edgecolors='black', linewidths=1.2, zorder=5)
            if not hit_plotted:
                ax.scatter([], [], color='gray', s=80, marker='o', edgecolors='black', linewidths=1.2, label='Hit')
                hit_plotted = True
    ax.set_xlabel('X [cm]')
    ax.set_ylabel('Y [cm]')
    ax.set_title('X-Y 平面投影：探测器与 5 条粒子轨迹')
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.4)
    ax.set_aspect('equal')
    ax.set_xlim(VIS_X_MIN, VIS_X_MAX)
    ax.set_ylim(-VIS_YZ_HALF, VIS_YZ_HALF)
    plt.tight_layout()
    plt.savefig(save_path, dpi=180, bbox_inches='tight')
    print(f"✓ X-Y 投影+几何图已保存: {save_path}")
    plt.close()


def plot_hits_local_coords(n_particles=1000, seed=42, save_path='hits_local_coords.png'):
    """
    对每条径迹计算各层 Hit，在探测器局部坐标系下：局部 x = 全局 Z，局部 y = 全局 Y。
    展示每层 Hit 的局部 x 统计分布（直方图）和每层局部 y 统计分布（直方图）。
    布局：上两行为各层 x 分布，下两行为各层 y 分布。默认统计 1000 个粒子。
    """
    from geometry import Detector
    det = Detector()
    params = generate_events(n_events=n_particles, seed=seed)
    rng = np.random.default_rng(seed)
    # 按层收集 Hit，每层为 list of (local_x, local_y) = (z_global, y_global)，Hit 已按探测器分辨高斯弥散
    hits_by_layer = [[] for _ in range(det.n_layers)]
    for i in range(n_particles):
        y0, z0, phi, theta, inv_p = params[i, 0], params[i, 1], params[i, 2], params[i, 3], params[i, 4]
        hits = get_hits_for_track(0, y0, z0, phi, theta, inv_p, charge=1, detector=det, rng=rng)
        for h in hits:
            layer_id = h['layer']
            local_x = h['z']   # 局部 x = 全局 Z
            local_y = h['y']   # 局部 y = 全局 Y
            hits_by_layer[layer_id].append((local_x, local_y))
    n_layers = det.n_layers
    n_cols = 5
    # 4 行：第 1～2 行各层 x 分布，第 3～4 行各层 y 分布
    n_rows = 4
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 3 * n_rows))
    # 直方图范围：10 cm（±5 cm）
    hist_half_cm = 5.0
    bins_x = np.linspace(-hist_half_cm, hist_half_cm, 21)
    bins_y = np.linspace(-hist_half_cm, hist_half_cm, 21)
    for layer_id in range(n_layers):
        data = hits_by_layer[layer_id]
        x_plane = det.get_layer_x(layer_id)
        title_suffix = f'层{layer_id} (x={x_plane:.0f}cm)'
        # 上行：x 分布（局部 x = Z）
        row_x = layer_id // n_cols
        col_x = layer_id % n_cols
        ax_x = axes[row_x, col_x]
        if data:
            lx = [d[0] for d in data]
            ax_x.hist(lx, bins=bins_x, color='steelblue', alpha=0.8, edgecolor='black')
            ax_x.axvline(np.mean(lx), color='red', linestyle='--', linewidth=1.5, label=f'均值={np.mean(lx):.2f}')
        ax_x.set_xlabel('局部 x (Z) [cm]')
        ax_x.set_ylabel('Hit 数')
        ax_x.set_title(f'x 分布 · {title_suffix}')
        ax_x.set_xlim(-hist_half_cm, hist_half_cm)
        ax_x.grid(True, alpha=0.4)
        ax_x.legend(fontsize=7)
        # 下行：y 分布（局部 y = Y）
        row_y = 2 + layer_id // n_cols
        col_y = layer_id % n_cols
        ax_y = axes[row_y, col_y]
        if data:
            ly = [d[1] for d in data]
            ax_y.hist(ly, bins=bins_y, color='seagreen', alpha=0.8, edgecolor='black')
            ax_y.axvline(np.mean(ly), color='red', linestyle='--', linewidth=1.5, label=f'均值={np.mean(ly):.2f}')
        ax_y.set_xlabel('局部 y (Y) [cm]')
        ax_y.set_ylabel('Hit 数')
        ax_y.set_title(f'y 分布 · {title_suffix}')
        ax_y.set_xlim(-hist_half_cm, hist_half_cm)
        ax_y.grid(True, alpha=0.4)
        ax_y.legend(fontsize=7)
    for r in range(n_rows):
        for c in range(n_cols):
            if r < 2 and r * n_cols + c >= n_layers:
                axes[r, c].set_visible(False)
            if r >= 2 and (r - 2) * n_cols + c >= n_layers:
                axes[r, c].set_visible(False)
    plt.suptitle(f'各层 Hit 局部坐标统计分布（{n_particles} 个粒子）：上两行 = 局部 x (Z)，下两行 = 局部 y (Y)', fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=180, bbox_inches='tight')
    print(f"✓ Hit 局部坐标分布已保存: {save_path}")
    plt.close()


def plot_hit_residuals(n_particles=1000, seed=42, save_path='hits_residuals.png'):
    """
    画出每个探测器平面 x 维和 y 维 Hit 的残差分布直方图。
    残差 = 测量值 - 真值（局部坐标系下，测量值为高斯弥散后的 Hit，真值为精确交点）。
    布局：上两行为各层 x 残差分布，下两行为各层 y 残差分布。
    """
    from geometry import Detector
    det = Detector()
    sigma = getattr(det.config, 'measurement_sigma', 0.001)
    params = generate_events(n_events=n_particles, seed=seed)
    rng = np.random.default_rng(seed)
    # 按层收集残差：(residual_x, residual_y)
    residuals_by_layer = [[] for _ in range(det.n_layers)]
    for i in range(n_particles):
        y0, z0, phi, theta, inv_p = params[i, 0], params[i, 1], params[i, 2], params[i, 3], params[i, 4]
        hits = get_hits_for_track(0, y0, z0, phi, theta, inv_p, charge=1, detector=det, rng=rng)
        for h in hits:
            # 测量值：h['z']=local_x_smeared, h['y']=local_y_smeared
            res_x = h['z'] - h['local_x_true']
            res_y = h['y'] - h['local_y_true']
            residuals_by_layer[h['layer']].append((res_x, res_y))
    n_layers = det.n_layers
    n_cols = 5
    n_rows = 4
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 3 * n_rows))
    # 残差直方图范围：约 ±5 sigma
    res_half = 5 * sigma
    bins_res = np.linspace(-res_half, res_half, 51)
    for layer_id in range(n_layers):
        data = residuals_by_layer[layer_id]
        x_plane = det.get_layer_x(layer_id)
        title_suffix = f'层{layer_id} (x={x_plane:.0f}cm)'
        # 上两行：x 残差
        row_x = layer_id // n_cols
        col_x = layer_id % n_cols
        ax_x = axes[row_x, col_x]
        if data:
            rx = [d[0] for d in data]
            ax_x.hist(rx, bins=bins_res, color='steelblue', alpha=0.8, edgecolor='black')
            ax_x.axvline(0, color='black', linestyle='-', linewidth=0.8)
            ax_x.axvline(np.mean(rx), color='red', linestyle='--', linewidth=1.5, label=f'均值={np.mean(rx):.4f}, σ={np.std(rx):.4f}')
        ax_x.set_xlabel('x 残差 [cm]')
        ax_x.set_ylabel('Hit 数')
        ax_x.set_title(f'x 残差 · {title_suffix}')
        ax_x.set_xlim(-res_half, res_half)
        ax_x.grid(True, alpha=0.4)
        ax_x.legend(fontsize=7)
        # 下两行：y 残差
        row_y = 2 + layer_id // n_cols
        col_y = layer_id % n_cols
        ax_y = axes[row_y, col_y]
        if data:
            ry = [d[1] for d in data]
            ax_y.hist(ry, bins=bins_res, color='seagreen', alpha=0.8, edgecolor='black')
            ax_y.axvline(0, color='black', linestyle='-', linewidth=0.8)
            ax_y.axvline(np.mean(ry), color='red', linestyle='--', linewidth=1.5, label=f'均值={np.mean(ry):.4f}, σ={np.std(ry):.4f}')
        ax_y.set_xlabel('y 残差 [cm]')
        ax_y.set_ylabel('Hit 数')
        ax_y.set_title(f'y 残差 · {title_suffix}')
        ax_y.set_xlim(-res_half, res_half)
        ax_y.grid(True, alpha=0.4)
        ax_y.legend(fontsize=7)
    for r in range(n_rows):
        for c in range(n_cols):
            if r < 2 and r * n_cols + c >= n_layers:
                axes[r, c].set_visible(False)
            if r >= 2 and (r - 2) * n_cols + c >= n_layers:
                axes[r, c].set_visible(False)
    plt.suptitle(f'各层 Hit 残差分布（{n_particles} 个粒子，残差=测量-真值）：上两行=x 维，下两行=y 维', fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=180, bbox_inches='tight')
    print(f"✓ Hit 残差分布已保存: {save_path}")
    plt.close()


def plot_five_param_distribution(params, save_path='simulation_five_params.png'):
    labels = [r'$y_0$ [cm]', r'$z_0$ [cm]', r'$\phi$ [rad]', r'$\theta$ [rad]', r'$1/p$ [1/GeV]']
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.flatten()
    for i in range(5):
        ax = axes[i]
        ax.hist(params[:, i], bins=50, color='steelblue', alpha=0.8, edgecolor='black')
        ax.set_xlabel(labels[i])
        ax.set_ylabel('事例数')
        ax.set_title(f'{labels[i]}  均值={params[:, i].mean():.4f}  标准差={params[:, i].std():.4f}')
        ax.grid(True, alpha=0.3)
    ax6 = axes[5]
    ax6.hist2d(params[:, 2], params[:, 3], bins=40, cmap='Blues', cmin=1)
    ax6.set_xlabel(labels[2])
    ax6.set_ylabel(labels[3])
    ax6.set_title(r'$\phi$-$\theta$ 分布')
    ax6.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"✓ 五参数分布已保存: {save_path}")
    plt.close()


if __name__ == '__main__':
    n_events = 100000   # 10 万事例
    print("=" * 60)
    print("单粒子模拟：探测器沿 X，磁场沿 Z；顶点在 x=0 平面 (0,y0,z0)，五参数 (y0,z0,φ,θ,1/p)")
    print("  theta 与Z轴夹角 85°~95°，phi -5°~5°")
    print("=" * 60)
    print(f"  事例数: {n_events}")
    params = generate_events(n_events=n_events)
    print(f"  参数数组形状: {params.shape}")
    inv_p = params[:, 4]
    print(f"  inv_p (1/p) [1/GeV]: 前10个 = {inv_p[:10].tolist()}")
    print(f"  inv_p: min={inv_p.min():.4f}, max={inv_p.max():.4f}, mean={inv_p.mean():.4f}")
    print()
    plot_five_param_distribution(params, save_path='simulation_five_params.png')
    print()
    plot_trajectories_with_geometry(n_particles=5, seed=42, save_path='trajectories_with_detector.png')
    plot_trajectories_xy_with_geometry(n_particles=5, seed=42, save_path='trajectories_xy_with_detector.png')
    plot_trajectories_zx_with_geometry(n_particles=5, seed=42, save_path='trajectories_zx_with_detector.png')
    plot_hits_local_coords(n_particles=1000, seed=42, save_path='hits_local_coords.png')
    plot_hit_residuals(n_particles=1000, seed=42, save_path='hits_residuals.png')
