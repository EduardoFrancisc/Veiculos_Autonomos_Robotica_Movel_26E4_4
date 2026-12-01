# -*- coding: utf-8 -*-
"""
Exemplo didático autocontido de LiDAR 2D / ICP / EKF-SLAM.
Este arquivo não importa common.py, slam_lab ou qualquer módulo local do pacote.
Dependências externas: NumPy e, conforme o exemplo, Matplotlib/SciPy.
"""
from pathlib import Path

# Se o script estiver em examples/, salva em results/ na raiz do pacote.
# Se for copiado para outra pasta, cria results/ ao lado do próprio script.
_THIS_DIR = Path(__file__).resolve().parent
ROOT = _THIS_DIR.parent if _THIS_DIR.name.lower() == "examples" else _THIS_DIR
OUT = ROOT / "results"
OUT.mkdir(parents=True, exist_ok=True)


# ===== IMPLEMENTAÇÃO AUTOCONTIDA: SIM =====
import numpy as np

# Mundo sintético em metros: paredes retangulares e pilares circulares fixos.
WORLD_BOUNDS = (-8.0, 14.0, -8.0, 10.0)  # xmin, xmax, ymin, ymax
LANDMARKS = np.array([
    [2.0, 2.0], [5.0, 5.0], [8.0, 2.0], [11.0, 6.0],
    [11.0, -3.0], [7.0, -5.0], [3.0, -4.0], [-2.0, 5.0]
], dtype=float)
LANDMARK_RADIUS = 0.28

def wrap_angle(angle: float) -> float:
    """Normaliza um ângulo para [-pi, pi)."""
    return (angle + np.pi) % (2.0 * np.pi) - np.pi

def ground_truth_poses(n_scans: int = 50) -> np.ndarray:
    """Gera trajetória 2D suave; pose = [x, y, theta], em metros/radianos."""
    poses = []
    for i in range(n_scans):
        x = 0.14 * i
        y = 0.6 * (1.0 - np.cos(i / 12.0))
        dydx = (0.6 / 12.0 * np.sin(i / 12.0)) / 0.14
        theta = np.arctan(dydx)
        poses.append([x, y, theta])
    return np.asarray(poses, dtype=float)

def polar_to_cartesian(ranges: np.ndarray, angles: np.ndarray) -> np.ndarray:
    """Converte range/ângulo em pontos locais [x,y]."""
    ranges = np.asarray(ranges, dtype=float)
    angles = np.asarray(angles, dtype=float)
    return np.column_stack((ranges * np.cos(angles), ranges * np.sin(angles)))

def transform_points(points: np.ndarray, pose: np.ndarray) -> np.ndarray:
    """Transforma pontos do referencial local do LiDAR para o referencial global."""
    x, y, theta = np.asarray(pose, dtype=float)
    c, s = np.cos(theta), np.sin(theta)
    R = np.array([[c, -s], [s, c]])
    return np.asarray(points) @ R.T + np.array([x, y])

def raycast_scan(
    pose: np.ndarray,
    n_rays: int = 360,
    noise_sigma: float = 0.05,
    max_range: float = 16.0,
    rng: np.random.Generator | None = None,
) -> dict:
    """
    Simula uma varredura planar de 360 graus.
    Cada raio encontra a primeira interseção com a parede retangular ou um pilar.
    O ruído gaussiano é aplicado à distância medida, com sigma em metros.
    """
    if rng is None:
        rng = np.random.default_rng()
    x, y, theta = np.asarray(pose, dtype=float)
    angles = np.linspace(-np.pi, np.pi, n_rays, endpoint=False)
    world_angles = angles + theta
    dx, dy = np.cos(world_angles), np.sin(world_angles)
    xmin, xmax, ymin, ymax = WORLD_BOUNDS

    # Interseção de cada raio com a parede do retângulo.
    tx = np.full(n_rays, max_range, dtype=float)
    ty = np.full(n_rays, max_range, dtype=float)
    mask = dx > 1e-9
    tx[mask] = (xmax - x) / dx[mask]
    mask = dx < -1e-9
    tx[mask] = (xmin - x) / dx[mask]
    mask = dy > 1e-9
    ty[mask] = (ymax - y) / dy[mask]
    mask = dy < -1e-9
    ty[mask] = (ymin - y) / dy[mask]
    ranges = np.minimum(max_range, np.minimum(np.where(tx > 0, tx, max_range),
                                               np.where(ty > 0, ty, max_range)))

    # Interseção raio-círculo para cada pilar.
    for cx, cy in LANDMARKS:
        ox, oy = x - cx, y - cy
        b = dx * ox + dy * oy
        c = ox * ox + oy * oy - LANDMARK_RADIUS ** 2
        discriminant = b * b - c
        t_hit = -b - np.sqrt(np.maximum(discriminant, 0.0))
        valid = (discriminant >= 0.0) & (t_hit > 0.0)
        ranges = np.minimum(ranges, np.where(valid, t_hit, max_range))

    ranges = np.minimum(ranges, max_range)
    noisy_ranges = np.maximum(0.05, ranges + rng.normal(0.0, noise_sigma, n_rays))
    points = polar_to_cartesian(noisy_ranges, angles)
    return {"angles": angles, "ranges": noisy_ranges, "points": points}

def generate_dataset(
    n_scans: int = 50,
    n_rays: int = 360,
    noise_sigma: float = 0.05,
    seed: int = 42,
) -> dict:
    """Gera ground truth, 50 scans (por padrão) e nuvens de pontos locais."""
    rng = np.random.default_rng(seed)
    poses = ground_truth_poses(n_scans)
    scans = [raycast_scan(p, n_rays, noise_sigma, rng=rng) for p in poses]
    return {
        "poses": poses,
        "scans": scans,
        "landmarks": LANDMARKS.copy(),
        "bounds": WORLD_BOUNDS,
        "noise_sigma": noise_sigma,
        "seed": seed,
        "angles": scans[0]["angles"],
    }


# ===== IMPLEMENTAÇÃO AUTOCONTIDA: GRAPH =====
import numpy as np
from scipy.optimize import least_squares

def relative_pose(pose_i: np.ndarray, pose_j: np.ndarray) -> np.ndarray:
    """Movimento de j expresso no referencial de i."""
    xi, yi, ti = pose_i
    xj, yj, tj = pose_j
    c, s = np.cos(ti), np.sin(ti)
    dx, dy = xj - xi, yj - yi
    return np.array([c*dx + s*dy, -s*dx + c*dy, wrap_angle(tj-ti)])

def integrate_relative(pose_i: np.ndarray, measurement: np.ndarray) -> np.ndarray:
    dx, dy, dt = measurement
    x, y, theta = pose_i
    c, s = np.cos(theta), np.sin(theta)
    return np.array([x+c*dx-s*dy, y+s*dx+c*dy, wrap_angle(theta+dt)])

def demo_loop_graph(n_steps: int = 24, seed: int = 7) -> dict:
    """
    Demonstra pose-graph 2D: fatores de odometria e um fator de fechamento de loop.
    A primeira pose é fixada para remover a liberdade de gauge.
    """
    rng = np.random.default_rng(seed)
    n = n_steps + 1
    radius = 5.0
    true = []
    for k in range(n):
        a = 2*np.pi*k/n_steps
        true.append([radius*np.cos(a)-radius, radius*np.sin(a), wrap_angle(a+np.pi/2)])
    true = np.asarray(true)
    true[-1, :2] = true[0, :2]
    true[-1, 2] = true[0, 2]

    odom_measurements = []
    for k in range(n_steps):
        z = relative_pose(true[k], true[k+1])
        z += rng.normal(0, [0.055, 0.055, 0.018])
        z[2] = wrap_angle(z[2])
        odom_measurements.append(z)
    odom_measurements = np.asarray(odom_measurements)

    odom = [true[0].copy()]
    for z in odom_measurements:
        odom.append(integrate_relative(odom[-1], z))
    odom = np.asarray(odom)

    # Fator de fechamento de loop: última pose coincide com a primeira.
    loop_measurement = np.array([0.0, 0.0, 0.0])
    sigma_odom = np.array([0.055, 0.055, 0.018])
    sigma_loop = np.array([0.04, 0.04, 0.015])

    def residual(flat):
        poses = np.vstack((true[0], flat.reshape(-1, 3)))
        res = []
        for k, z in enumerate(odom_measurements):
            pred = relative_pose(poses[k], poses[k+1])
            err = pred - z
            err[2] = wrap_angle(err[2])
            res.extend(err / sigma_odom)
        loop = relative_pose(poses[0], poses[-1]) - loop_measurement
        loop[2] = wrap_angle(loop[2])
        res.extend(loop / sigma_loop)
        return np.asarray(res)

    optimized = least_squares(residual, odom[1:].ravel(), max_nfev=300)
    opt = np.vstack((true[0], optimized.x.reshape(-1, 3)))
    return {"ground_truth": true, "odometry": odom, "optimized": opt,
            "cost": float(np.sum(optimized.fun**2)), "success": bool(optimized.success)}


# ===== EXECUÇÃO DO EXEMPLO =====
"""Exemplo 39 — Graph-SLAM: fatores de odometria e fechamento de loop."""
import numpy as np
import matplotlib.pyplot as plt
g = demo_loop_graph()
for key in ["ground_truth","odometry","optimized"]:
    err = np.linalg.norm(g[key][:,:2]-g["ground_truth"][:,:2],axis=1)
    print(key, "erro médio:",round(float(err.mean()),3),"m")
plt.figure(figsize=(6,6))
plt.plot(g["ground_truth"][:,0],g["ground_truth"][:,1],"k-",label="Ground truth")
plt.plot(g["odometry"][:,0],g["odometry"][:,1],"r--",label="Odometria")
plt.plot(g["optimized"][:,0],g["optimized"][:,1],"b-",label="Pose graph")
plt.axis("equal"); plt.grid(True); plt.legend()
plt.title("Graph-SLAM simplificado com loop closure")
plt.savefig(OUT/"ex39_graph_slam.png",dpi=150,bbox_inches="tight")
plt.show()

print("\nDiscussão:")
print("- EKF-SLAM mantém um estado conjunto e uma covariância densa que cresce com os landmarks.")
print("- Graph-SLAM organiza poses e restrições em um grafo e otimiza o conjunto, explorando esparsidade.")
print("- Esta demonstração usa fatores de odometria e fechamento de loop; não implementa fatores LiDAR-landmark completos.")
