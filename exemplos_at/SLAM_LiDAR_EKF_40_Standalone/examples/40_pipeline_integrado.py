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


# ===== IMPLEMENTAÇÃO AUTOCONTIDA: EKF =====
import numpy as np

class EKFSLAM2D:
    """
    EKF-SLAM 2D com estado [x,y,theta,l1x,l1y,...].
    A associação é por distância mínima com gate; observações são range/bearing.
    """
    def __init__(
        self,
        initial_pose: np.ndarray,
        motion_std=(0.025, 0.025, 0.012),
        measurement_std=(0.18, 0.08),
        association_gate=0.85,
    ):
        self.mu = np.asarray(initial_pose, dtype=float).copy()
        self.P = np.diag([0.02**2, 0.02**2, 0.01**2])
        self.Q = np.diag(np.asarray(motion_std, dtype=float) ** 2)
        self.R = np.diag(np.asarray(measurement_std, dtype=float) ** 2)
        self.association_gate = association_gate
        self.last_associations = []

    @property
    def pose(self):
        return self.mu[:3].copy()

    @property
    def landmarks(self):
        return self.mu[3:].reshape(-1, 2).copy()

    def predict(self, control: np.ndarray):
        """Predição: aplica deslocamento local estimado pelo ICP."""
        dx, dy, dtheta = np.asarray(control, dtype=float)
        theta = self.mu[2]
        c, s = np.cos(theta), np.sin(theta)
        self.mu[0] += c * dx - s * dy
        self.mu[1] += s * dx + c * dy
        self.mu[2] = wrap_angle(self.mu[2] + dtheta)

        G = np.eye(len(self.mu))
        G[0, 2] = -s * dx - c * dy
        G[1, 2] =  c * dx - s * dy
        Fx = np.zeros((3, len(self.mu)))
        Fx[:, :3] = np.eye(3)
        self.P = G @ self.P @ G.T + Fx.T @ self.Q @ Fx
        self.P = (self.P + self.P.T) / 2

    def _augment_landmark(self, measurement_xy: np.ndarray):
        """Insere landmark novo e amplia estado e covariância."""
        lx, ly = np.asarray(measurement_xy, dtype=float)
        r = np.hypot(lx, ly)
        bearing = np.arctan2(ly, lx)
        angle = self.mu[2] + bearing
        landmark = np.array([
            self.mu[0] + r * np.cos(angle),
            self.mu[1] + r * np.sin(angle),
        ])
        old_n = len(self.mu)
        Gx = np.array([
            [1.0, 0.0, -r * np.sin(angle)],
            [0.0, 1.0,  r * np.cos(angle)],
        ])
        Gz = np.array([
            [np.cos(angle), -r * np.sin(angle)],
            [np.sin(angle),  r * np.cos(angle)],
        ])
        cross = self.P[:, :3] @ Gx.T
        P_new = np.zeros((old_n + 2, old_n + 2))
        P_new[:old_n, :old_n] = self.P
        P_new[:old_n, old_n:] = cross
        P_new[old_n:, :old_n] = cross.T
        P_new[old_n:, old_n:] = Gx @ self.P[:3, :3] @ Gx.T + Gz @ self.R @ Gz.T
        self.mu = np.r_[self.mu, landmark]
        self.P = (P_new + P_new.T) / 2
        return (len(self.mu) - 3) // 2 - 1

    def _measurement_model(self, landmark_index: int):
        """Prediz range/bearing e calcula Jacobiana H para um landmark."""
        j = landmark_index
        lx, ly = self.mu[3 + 2*j:5 + 2*j]
        dx, dy = lx - self.mu[0], ly - self.mu[1]
        q = max(dx*dx + dy*dy, 1e-12)
        r = np.sqrt(q)
        h = np.array([r, wrap_angle(np.arctan2(dy, dx) - self.mu[2])])
        H = np.zeros((2, len(self.mu)))
        H[0, 0], H[0, 1] = -dx/r, -dy/r
        H[1, 0], H[1, 1], H[1, 2] = dy/q, -dx/q, -1.0
        H[0, 3 + 2*j], H[0, 4 + 2*j] = dx/r, dy/r
        H[1, 3 + 2*j], H[1, 4 + 2*j] = -dy/q, dx/q
        return h, H

    def update_observations(self, observations_local: np.ndarray):
        """Associa observações locais e atualiza pose/mapa pelo EKF."""
        self.last_associations = []
        used = set()
        for zxy in np.asarray(observations_local, dtype=float).reshape(-1, 2):
            r = float(np.linalg.norm(zxy))
            if r < 1e-6:
                continue
            bearing = float(np.arctan2(zxy[1], zxy[0]))
            z = np.array([r, bearing])

            theta = self.mu[2]
            c, s = np.cos(theta), np.sin(theta)
            observation_world = self.mu[:2] + np.array([[c, -s], [s, c]]) @ zxy
            current_map = self.landmarks
            index, distance = associate_nearest(observation_world, current_map, self.association_gate)
            if index in used:
                index = None
            if index is None:
                index = self._augment_landmark(zxy)
                self.last_associations.append(("new", index, distance))
                used.add(index)
                continue

            used.add(index)
            h, H = self._measurement_model(index)
            innovation = z - h
            innovation[1] = wrap_angle(innovation[1])
            S = H @ self.P @ H.T + self.R
            K = self.P @ H.T @ np.linalg.inv(S)
            self.mu = self.mu + K @ innovation
            self.mu[2] = wrap_angle(self.mu[2])
            I = np.eye(len(self.mu))
            # Forma de Joseph: preserva melhor a simetria/positividade numérica.
            self.P = (I - K @ H) @ self.P @ (I - K @ H).T + K @ self.R @ K.T
            self.P = (self.P + self.P.T) / 2
            self.last_associations.append(("match", index, distance))

    def step(self, control: np.ndarray | None, observations_local: np.ndarray):
        if control is not None:
            self.predict(control)
        self.update_observations(observations_local)
        return self.pose

def run_ekf_slam(scans: list[dict], controls: np.ndarray, initial_pose: np.ndarray, **kwargs):
    """Executa EKF-SLAM em todos os scans e devolve histórico, estado e covariância."""
    ekf = EKFSLAM2D(initial_pose, **kwargs)
    poses = []
    landmark_counts = []
    for k, scan in enumerate(scans):
        control = None if k == 0 else controls[k - 1]
        observations = detect_circle_landmarks(scan["points"])
        ekf.step(control, observations)
        poses.append(ekf.pose)
        landmark_counts.append(len(ekf.landmarks))
    return {
        "poses": np.asarray(poses),
        "landmarks": ekf.landmarks,
        "covariance": ekf.P.copy(),
        "landmark_counts": np.asarray(landmark_counts),
        "ekf": ekf,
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


# ===== IMPLEMENTAÇÃO AUTOCONTIDA: PIPELINE =====
import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

def run_full_pipeline(output_dir="results", seed=42, n_scans=50, n_rays=360, noise_sigma=0.05):
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    data = generate_dataset(n_scans=n_scans, n_rays=n_rays, noise_sigma=noise_sigma, seed=seed)
    odom = estimate_odometry(data["scans"], initial_pose=data["poses"][0])
    ekf = run_ekf_slam(data["scans"], odom["controls"], data["poses"][0])

    plot_scan(data["scans"][0], out/"01_scan_360.png")
    if odom["registrations"]:
        k = min(1, len(odom["registrations"])-1)
        reg = odom["registrations"][k]
        plot_icp_alignment(data["scans"][k+1]["points"], data["scans"][k]["points"],
                           reg["aligned"], out/"02_icp_alignment.png")
    plot_trajectory_map(data, odom, out/"03_mapa_odom_ground_truth.png")
    plot_trajectory_comparison(data, odom, ekf, out/"04_ekf_landmarks_covariancia.png")
    _, _, e_odo, e_ekf = plot_position_error(data, odom, ekf, out/"05_erro_posicao.png")

    graph = demo_loop_graph()
    fig, ax = plt.subplots(figsize=(7,6))
    ax.plot(graph["ground_truth"][:,0], graph["ground_truth"][:,1], "k-", label="Ground truth")
    ax.plot(graph["odometry"][:,0], graph["odometry"][:,1], "r--", label="Odometria")
    ax.plot(graph["optimized"][:,0], graph["optimized"][:,1], "b-", label="Graph-SLAM otimizado")
    ax.set_aspect("equal"); ax.grid(True, alpha=.25); ax.legend()
    ax.set_title("Demonstração didática de pose graph e fechamento de loop")
    fig.savefig(out/"06_graph_slam_loop.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    mean_odo = float(np.mean(e_odo)); mean_ekf = float(np.mean(e_ekf))
    final_odo = float(e_odo[-1]); final_ekf = float(e_ekf[-1])
    reduction = 100.0 * (1.0 - mean_ekf / max(mean_odo, 1e-12))
    with (out/"trajectory_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["scan","gt_x","gt_y","icp_x","icp_y","ekf_x","ekf_y","error_icp_m","error_ekf_m"])
        for i in range(n_scans):
            w.writerow([i,*data["poses"][i,:2],*odom["poses"][i,:2],*ekf["poses"][i,:2],e_odo[i],e_ekf[i]])
    with (out/"landmarks_estimated.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["landmark_id","x_m","y_m","sigma_x_m","sigma_y_m"])
        P = ekf["covariance"]
        for j,lm in enumerate(ekf["landmarks"]):
            block=P[3+2*j:5+2*j,3+2*j:5+2*j]
            w.writerow([j,lm[0],lm[1],np.sqrt(max(block[0,0],0)),np.sqrt(max(block[1,1],0))])
    np.savez_compressed(out/"synthetic_lidar_dataset.npz",
                        poses=data["poses"],
                        scans=np.stack([s["points"] for s in data["scans"]]),
                        ranges=np.stack([s["ranges"] for s in data["scans"]]),
                        angles=data["angles"], landmarks=data["landmarks"])
    summary = {
        "scans": n_scans, "rays_per_scan": n_rays, "noise_sigma_m": noise_sigma,
        "landmarks_estimated": int(len(ekf["landmarks"])),
        "mean_position_error_icp_m": mean_odo,
        "mean_position_error_ekf_m": mean_ekf,
        "final_drift_icp_m": final_odo,
        "final_error_ekf_m": final_ekf,
        "mean_error_reduction_percent": reduction,
        "graph_slam_optimization_success": graph["success"],
    }
    with (out/"summary.txt").open("w", encoding="utf-8") as f:
        for key,value in summary.items(): f.write(f"{key}: {value}\n")
    plt.close("all")
    print("=== RESULTADOS DO PIPELINE LiDAR / ICP / EKF-SLAM ===")
    for key,value in summary.items(): print(f"{key}: {value}")
    print(f"Arquivos gerados em: {out.resolve()}")
    return {"data":data,"odometry":odom,"ekf":ekf,"summary":summary,"graph":graph}


# ===== EXECUÇÃO DO EXEMPLO =====
"""Exemplo 40 — Pipeline completo: LiDAR, ICP, drift, EKF-SLAM e Graph-SLAM."""
run_full_pipeline(output_dir=ROOT/"results",seed=42,n_scans=50,n_rays=360,noise_sigma=0.05)
