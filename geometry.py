"""
本目录下统一的探测器几何

探测器排布方向为 X 轴：10 层平板垂直于 X，位于 x = 10~80 cm 等间距。
每层为 YZ 平面，y,z ∈ [-plane_half, plane_half]。磁场沿 Z 轴。
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'SimSun', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# =============================================================================
# 探测器
# =============================================================================

# 可视化显示范围（放大以显示整体）
VIS_X_MIN = -100.0   # X 轴范围 [cm]
VIS_X_MAX = 100.0
VIS_YZ_HALF = 80.0   # Y/Z 轴显示 ±80 cm


class DetectorConfig:
    """探测器几何与刻度（排布沿 X 轴）"""
    n_layers = 10
    x_min = 10.0
    x_max = 80.0
    x_positions = np.linspace(x_min, x_max, n_layers)
    plane_half = 50.0
    measurement_sigma = 0.001


class Detector:
    """
    探测器：多层平板垂直于 X 轴，位于 x = x_positions[i]。
    每层为 YZ 平面，y,z ∈ [-plane_half, plane_half]。
    """
    
    def __init__(self, config=None):
        self.config = config or DetectorConfig
        self.x_positions = np.asarray(self.config.x_positions)
        self.plane_half = self.config.plane_half
        self.n_layers = len(self.x_positions)
    
    def get_layer_x(self, layer_id):
        return float(self.x_positions[layer_id])
    
    def get_all_x(self):
        return self.x_positions.copy()
    
    def plane_contains(self, layer_id, y, z):
        return (abs(y) <= self.plane_half and abs(z) <= self.plane_half)


def plot_detector_visual(detector=None, save_path='detector_visual.png'):
    """3D 图：将 y 轴替换为 z 轴，即显示 (X, Z, Y)。"""
    det = detector or Detector()
    x_pos = det.get_all_x()
    half = det.plane_half
    fig = plt.figure(figsize=(14, 7))
    ax = fig.add_subplot(111, projection='3d')
    for i, x in enumerate(x_pos):
        y = np.linspace(-half, half, 2)
        z = np.linspace(-half, half, 2)
        Y, Z = np.meshgrid(y, z)
        X = np.full_like(Y, x)
        ax.plot_surface(X, Z, Y, alpha=0.25, color='steelblue', edgecolor='navy', linewidth=0.5)
        ax.text(x, 0, half + 5, f'x={x:.0f}cm', fontsize=8, ha='center')
    ax.set_xlabel('X [cm]')
    ax.set_ylabel('Z [cm]')
    ax.set_zlabel('Y [cm]')
    ax.set_xlim(VIS_X_MIN, VIS_X_MAX)
    ax.set_ylim(-VIS_YZ_HALF, VIS_YZ_HALF)
    ax.set_zlim(-VIS_YZ_HALF, VIS_YZ_HALF)
    ax.view_init(elev=20, azim=-60)
    ax.set_title('探测器几何：10 层沿 X 轴，x = 10~80 cm；磁场沿 Z')
    ax.grid(True, alpha=0.4)
    plt.tight_layout()
    plt.savefig(save_path, dpi=180, bbox_inches='tight')
    print(f"✓ 探测器可视化已保存: {save_path}")
    plt.close()


def plot_detector_side_view(save_path='detector_visual_side.png'):
    det = Detector()
    x_pos = det.get_all_x()
    half = det.plane_half
    fig, ax = plt.subplots(1, 1, figsize=(10, 5))
    for x in x_pos:
        ax.axvline(x, color='steelblue', linewidth=2, alpha=0.8)
        ax.fill_between([x - 0.5, x + 0.5], 0, half, color='steelblue', alpha=0.2)
    ax.axhline(half, color='gray', linestyle=':', alpha=0.6, label=f'r = ±{half} cm')
    ax.set_xlabel('X [cm]')
    ax.set_ylabel('r [cm]')
    ax.set_title('探测器侧视图 (x-r)：10 层沿 X，x = 10~80 cm')
    ax.set_xlim(VIS_X_MIN, VIS_X_MAX)
    ax.set_ylim(0, VIS_YZ_HALF)
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal')
    plt.tight_layout()
    plt.savefig(save_path, dpi=180, bbox_inches='tight')
    print(f"✓ 探测器侧视图已保存: {save_path}")
    plt.close()


if __name__ == '__main__':
    print("=" * 60)
    print("探测器几何（沿 X 轴排布，磁场沿 Z）")
    print("=" * 60)
    det = Detector()
    print(f"  层数: {det.n_layers}")
    print(f"  X 位置 [cm]: {det.x_positions}")
    print(f"  平板半宽 (Y,Z): ±{det.plane_half} cm")
    print()
    plot_detector_visual(detector=det, save_path='detector_visual.png')
    plot_detector_side_view(save_path='detector_visual_side.png')
