
from pathlib import Path
import numpy as np


_THIS_DIR = Path(__file__).resolve().parent
ROOT = _THIS_DIR
OUT = ROOT / "resultados" / "main"
OUT.mkdir(parents=True, exist_ok=True)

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


# ===== FUNÇÕES DE CONVENIÊNCIA INCORPORADAS =====
def data(n=50, seed=42):
    """Gera n scans com 360 raios e ruído gaussiano sigma=0,05 m."""
    return generate_dataset(n_scans=n, n_rays=360, noise_sigma=0.05, seed=seed)


# ===== EXECUÇÃO DO EXEMPLO =====
"""Exemplo 06 — Paredes e pilares que compõem o mundo sintético."""
d = data(n=1)
print("Limites do mundo [xmin,xmax,ymin,ymax]:", d["bounds"])
print("Landmarks reais (centros dos pilares):\n", d["landmarks"])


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

# ===== FUNÇÕES DE CONVENIÊNCIA INCORPORADAS =====
def data(n=50, seed=42):
    """Gera n scans com 360 raios e ruído gaussiano sigma=0,05 m."""
    return generate_dataset(n_scans=n, n_rays=360, noise_sigma=0.05, seed=seed)


