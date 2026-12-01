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


# ===== IMPLEMENTAÇÃO AUTOCONTIDA: ICP =====
import numpy as np

def best_fit_transform_2d(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Encontra R,t que minimizam ||R*source + t - target|| por SVD."""
    P = np.asarray(source, dtype=float)
    Q = np.asarray(target, dtype=float)
    if len(P) < 3 or len(Q) != len(P):
        raise ValueError("São necessários ao menos três pares correspondentes.")
    p_mean, q_mean = P.mean(axis=0), Q.mean(axis=0)
    H = (P - p_mean).T @ (Q - q_mean)
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    t = q_mean - R @ p_mean
    return R, t

def nearest_correspondences(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Associa cada ponto da origem ao ponto-alvo mais próximo (busca NumPy)."""
    delta = source[:, None, :] - target[None, :, :]
    d2 = np.einsum("ijk,ijk->ij", delta, delta)
    indices = np.argmin(d2, axis=1)
    distances = np.sqrt(d2[np.arange(len(source)), indices])
    return indices, distances

def icp_2d(
    source: np.ndarray,
    target: np.ndarray,
    max_iterations: int = 30,
    max_correspondence_distance: float = 0.9,
    tolerance: float = 1e-6,
    initial_guess: np.ndarray | None = None,
) -> dict:
    """
    ICP ponto-a-ponto 2D.
    A transformação devolvida leva source para target.
    """
    original = np.asarray(source, dtype=float)
    target = np.asarray(target, dtype=float)
    # Uma estimativa inicial aproximada evita mínimos locais em cenas com paredes longas.
    # No laboratório, ela representa um prior nominal de movimento (encoder/IMU),
    # não usa o ground truth. Para testar ICP sem prior, passe [0, 0, 0].
    if initial_guess is None:
        initial_guess = np.array([0.14, 0.0, 0.0])
    gx, gy, gtheta = np.asarray(initial_guess, dtype=float)
    c0, s0 = np.cos(gtheta), np.sin(gtheta)
    R_total = np.array([[c0, -s0], [s0, c0]])
    t_total = np.array([gx, gy], dtype=float)
    transformed = original @ R_total.T + t_total
    previous_rmse = np.inf
    rmse = np.inf
    inliers = 0

    for iteration in range(max_iterations):
        indices, distances = nearest_correspondences(transformed, target)
        mask = distances < max_correspondence_distance
        inliers = int(mask.sum())
        if inliers < 8:
            break
        P = transformed[mask]
        Q = target[indices[mask]]
        R_delta, t_delta = best_fit_transform_2d(P, Q)
        transformed = transformed @ R_delta.T + t_delta
        R_total = R_delta @ R_total
        t_total = R_delta @ t_total
        residual = transformed[mask] - Q
        rmse = float(np.sqrt(np.mean(np.sum(residual ** 2, axis=1))))
        if abs(previous_rmse - rmse) < tolerance:
            break
        previous_rmse = rmse

    fitness = inliers / max(len(original), 1)
    return {
        "R": R_total, "t": t_total,
        "theta": float(np.arctan2(R_total[1, 0], R_total[0, 0])),
        "rmse": float(rmse), "fitness": float(fitness),
        "inliers": inliers, "iterations": iteration + 1,
        "aligned": transformed,
    }

def compose_pose(pose: np.ndarray, relative_translation: np.ndarray, relative_theta: float) -> np.ndarray:
    """Compõe movimento local [dx,dy,dtheta] com pose global [x,y,theta]."""
    x, y, theta = np.asarray(pose, dtype=float)
    dx, dy = np.asarray(relative_translation, dtype=float)
    c, s = np.cos(theta), np.sin(theta)
    return np.array([
        x + c * dx - s * dy,
        y + s * dx + c * dy,
        wrap_angle(theta + relative_theta),
    ])

def estimate_odometry(scans: list[dict], initial_pose: np.ndarray | None = None) -> dict:
    """Registra scans consecutivos e acumula as transformações relativas."""
    if not scans:
        raise ValueError("A sequência de scans está vazia.")
    if initial_pose is None:
        initial_pose = np.zeros(3)
    poses = [np.asarray(initial_pose, dtype=float).copy()]
    controls, registrations = [], []
    for k in range(1, len(scans)):
        # source = scan novo; target = scan anterior.
        result = icp_2d(scans[k]["points"], scans[k - 1]["points"])
        u = np.array([result["t"][0], result["t"][1], result["theta"]])
        controls.append(u)
        poses.append(compose_pose(poses[-1], u[:2], u[2]))
        registrations.append(result)
    return {
        "poses": np.asarray(poses),
        "controls": np.asarray(controls),
        "registrations": registrations,
    }


# ===== IMPLEMENTAÇÃO AUTOCONTIDA: LANDMARKS =====
import numpy as np

def detect_circle_landmarks(
    points: np.ndarray,
    gap_threshold: float = 0.75,
    min_points: int = 4,
    max_points: int = 25,
    radius_min: float = 0.15,
    radius_max: float = 0.45,
    residual_max: float = 0.02,
) -> np.ndarray:
    """
    Segmenta retornos consecutivos e ajusta círculos por mínimos quadrados.
    Os centros dos pequenos pilares funcionam como landmarks didáticos.
    """
    points = np.asarray(points, dtype=float)
    if len(points) < min_points:
        return np.empty((0, 2))
    gaps = np.linalg.norm(np.diff(points, axis=0), axis=1)
    groups = np.split(points, np.where(gaps > gap_threshold)[0] + 1)
    # Une o último e o primeiro cluster quando atravessam o ângulo -pi/pi.
    if len(groups) > 1 and np.linalg.norm(groups[0][0] - groups[-1][-1]) < gap_threshold:
        groups[0] = np.vstack((groups[-1], groups[0]))
        groups = groups[:-1]

    centers = []
    for group in groups:
        if not min_points <= len(group) <= max_points:
            continue
        A = np.column_stack((2 * group[:, 0], 2 * group[:, 1], np.ones(len(group))))
        b = np.sum(group ** 2, axis=1)
        solution, *_ = np.linalg.lstsq(A, b, rcond=None)
        cx, cy, c = solution
        radius = np.sqrt(max(c + cx * cx + cy * cy, 0.0))
        residual = np.mean((np.linalg.norm(group - [cx, cy], axis=1) - radius) ** 2)
        if radius_min < radius < radius_max and residual < residual_max:
            centers.append([cx, cy])
    return np.asarray(centers, dtype=float).reshape(-1, 2)

def local_to_world(pose: np.ndarray, points_local: np.ndarray) -> np.ndarray:
    """Converte pontos locais do LiDAR para coordenadas globais."""
    x, y, theta = np.asarray(pose, dtype=float)
    c, s = np.cos(theta), np.sin(theta)
    R = np.array([[c, -s], [s, c]])
    return np.asarray(points_local) @ R.T + [x, y]

def associate_nearest(observation_world: np.ndarray, map_landmarks: np.ndarray, gate: float = 0.85):
    """Associação por distância euclidiana mínima; retorna índice ou None."""
    if len(map_landmarks) == 0:
        return None, np.inf
    distances = np.linalg.norm(np.asarray(map_landmarks) - observation_world, axis=1)
    index = int(np.argmin(distances))
    distance = float(distances[index])
    return (index if distance < gate else None), distance


# ===== IMPLEMENTAÇÃO AUTOCONTIDA: PLOTS =====
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

def plot_scan(scan: dict, output_path=None, title="Varredura LiDAR 2D"):
    fig, ax = plt.subplots(figsize=(7, 6))
    pts = scan["points"]
    ax.scatter(pts[:,0], pts[:,1], s=5, c=scan["ranges"], cmap="viridis")
    ax.scatter([0], [0], c="red", marker="^", s=65, label="LiDAR")
    ax.set_aspect("equal"); ax.set_xlabel("x local (m)"); ax.set_ylabel("y local (m)")
    ax.set_title(title); ax.grid(True, alpha=.25); ax.legend()
    if output_path: fig.savefig(output_path, dpi=160, bbox_inches="tight")
    return fig, ax

def plot_icp_alignment(source, target, aligned, output_path=None):
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(target[:,0], target[:,1], s=7, label="Scan anterior")
    ax.scatter(source[:,0], source[:,1], s=7, alpha=.45, label="Scan novo")
    ax.scatter(aligned[:,0], aligned[:,1], s=7, alpha=.6, label="Novo após ICP")
    ax.set_aspect("equal"); ax.grid(True, alpha=.25); ax.legend()
    ax.set_title("Registro ICP: alinhamento de dois scans")
    if output_path: fig.savefig(output_path, dpi=160, bbox_inches="tight")
    return fig, ax

def accumulated_map(scans, poses):
    clouds = [local_to_world(pose, scan["points"]) for pose, scan in zip(poses, scans)]
    return np.vstack(clouds)

def plot_trajectory_map(data, odometry, output_path=None):
    fig, ax = plt.subplots(figsize=(9, 6))
    cloud = accumulated_map(data["scans"], odometry["poses"])
    ax.scatter(cloud[:,0], cloud[:,1], s=1.2, alpha=.25, label="Mapa acumulado (ICP)")
    gt, odo = data["poses"], odometry["poses"]
    ax.plot(gt[:,0], gt[:,1], "g-", lw=2, label="Ground truth")
    ax.plot(odo[:,0], odo[:,1], "r--", lw=2, label="Odometria ICP")
    ax.scatter(data["landmarks"][:,0], data["landmarks"][:,1], marker="x", c="black", label="Landmarks reais")
    ax.set_aspect("equal"); ax.grid(True, alpha=.25); ax.legend()
    ax.set_title("Mapa 2D acumulado e trajetória estimada")
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    if output_path: fig.savefig(output_path, dpi=160, bbox_inches="tight")
    return fig, ax

def plot_trajectory_comparison(data, odometry, ekf_result, output_path=None):
    fig, ax = plt.subplots(figsize=(9, 6))
    gt, odo, ekf = data["poses"], odometry["poses"], ekf_result["poses"]
    ax.plot(gt[:,0], gt[:,1], "k-", lw=2.6, label="Ground truth")
    ax.plot(odo[:,0], odo[:,1], "r--", lw=2, label="Odometria ICP")
    ax.plot(ekf[:,0], ekf[:,1], "b-", lw=2, label="EKF-SLAM")
    ax.scatter(ekf_result["landmarks"][:,0], ekf_result["landmarks"][:,1],
               marker="x", c="tab:green", label="Landmarks estimados")
    # Elipses de covariância marginal 2x2 dos landmarks.
    P = ekf_result["covariance"]
    for j, lm in enumerate(ekf_result["landmarks"]):
        block = P[3+2*j:5+2*j, 3+2*j:5+2*j]
        vals, vecs = np.linalg.eigh(block)
        vals = np.maximum(vals, 1e-8)
        angle = np.degrees(np.arctan2(vecs[1,1], vecs[0,1]))
        ellipse = Ellipse(lm, 2*2*np.sqrt(vals[1]), 2*2*np.sqrt(vals[0]),
                          angle=angle, fill=False, lw=1, alpha=.65, color="tab:green")
        ax.add_patch(ellipse)
    ax.set_aspect("equal"); ax.grid(True, alpha=.25); ax.legend()
    ax.set_title("EKF-SLAM: trajetória corrigida e incerteza dos landmarks")
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    if output_path: fig.savefig(output_path, dpi=160, bbox_inches="tight")
    return fig, ax

def plot_position_error(data, odometry, ekf_result, output_path=None):
    gt = data["poses"][:, :2]
    e_odo = np.linalg.norm(odometry["poses"][:, :2] - gt, axis=1)
    e_ekf = np.linalg.norm(ekf_result["poses"][:, :2] - gt, axis=1)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(e_odo, label="Erro odometria ICP")
    ax.plot(e_ekf, label="Erro EKF-SLAM")
    ax.set_xlabel("Scan"); ax.set_ylabel("Erro de posição (m)")
    ax.set_title("Erro de posição ao longo dos 50 scans")
    ax.grid(True, alpha=.25); ax.legend()
    if output_path: fig.savefig(output_path, dpi=160, bbox_inches="tight")
    return fig, ax, e_odo, e_ekf


# ===== FUNÇÕES DE CONVENIÊNCIA INCORPORADAS =====
def data(n=50, seed=42):
    """Gera n scans com 360 raios e ruído gaussiano sigma=0,05 m."""
    return generate_dataset(n_scans=n, n_rays=360, noise_sigma=0.05, seed=seed)

def odom(dataset):
    """Calcula odometria registrando cada scan ao scan anterior com ICP."""
    return estimate_odometry(dataset["scans"], initial_pose=dataset["poses"][0])


# ===== EXECUÇÃO DO EXEMPLO =====
import matplotlib.pyplot as plt
"""Exemplo 22 — Mapa global acumulado usando poses ICP."""
d = data(n=50); o = odom(d)
fig, ax = plot_trajectory_map(d,o,OUT/"ex22_mapa_icp.png")
plt.show()
