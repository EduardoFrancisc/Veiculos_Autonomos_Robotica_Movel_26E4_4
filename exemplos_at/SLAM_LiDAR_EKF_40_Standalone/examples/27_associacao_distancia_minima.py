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


# ===== EXECUÇÃO DO EXEMPLO =====
"""Exemplo 27 — Associação de dados por distância mínima."""
import numpy as np
mapa = np.array([[1,1],[4,2],[7,-1]],float)
obs = np.array([4.2,2.1])
idx,dist = associate_nearest(obs,mapa,gate=.85)
print("Observação:",obs,"índice associado:",idx,"distância:",round(dist,3),"m")
