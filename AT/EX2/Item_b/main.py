from pathlib import Path
from matplotlib.patches import Ellipse
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import utils
import json

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "resultados" / "main"
OUT.mkdir(parents=True, exist_ok=True)

matplotlib.use("Agg")

def ellipse_from_cov(ax, center, cov, color, scale=2.0, lw=1.0):
    vals, vecs = np.linalg.eigh(np.asarray(cov, dtype=float))
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    angle = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
    width, height = 2.0 * scale * np.sqrt(np.maximum(vals, 0.0))
    ell = Ellipse(xy=center, width=width, height=height, angle=angle,
                  edgecolor=color, fc="None", lw=lw)
    ax.add_patch(ell)


def main():
    d = utils.data(n=50, seed=42)
    o = utils.odom(d)
    e = utils.ekf_result(d, o)

    poses_gt = d["poses"]
    poses_odom = o["poses"]
    poses_ekf = e["poses"]
    landmarks = e["landmarks"]
    P = e["covariance"]

    # Mapa com landmarks, elipses de incerteza e trajetos.
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.plot(poses_gt[:, 0], poses_gt[:, 1], "--", label="Ground truth", color="black")
    ax.plot(poses_odom[:, 0], poses_odom[:, 1], label="Odometria pura (ICP)", color="tab:orange")
    ax.plot(poses_ekf[:, 0], poses_ekf[:, 1], label="EKF-SLAM", color="tab:blue")
    ax.scatter(landmarks[:, 0], landmarks[:, 1], c="red", marker="x", s=60, label="Landmarks EKF")

    # Elipses dos landmarks (2 sigma).
    for i in range(len(landmarks)):
        idx = 3 + 2 * i
        cov = P[idx:idx + 2, idx:idx + 2]
        ellipse_from_cov(ax, landmarks[i], cov, color="red", scale=2.0, lw=1.0)
    # Elipse da pose final (2 sigma).
    ellipse_from_cov(ax, poses_ekf[-1, :2], P[:2, :2], color="blue", scale=2.0, lw=1.5)

    ax.set_title("EKF-SLAM: landmarks, incerteza e trajeto corrigido")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.axis("equal")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "ekf_slam_mapa.png", dpi=150)
    plt.close(fig)
    print("Grafico salvo:", OUT / "ekf_slam_mapa.png")

    # Reducao de erro.
    err_odom_final = float(np.linalg.norm(poses_odom[-1, :2] - poses_gt[-1, :2]))
    err_ekf_final = float(np.linalg.norm(poses_ekf[-1, :2] - poses_gt[-1, :2]))
    mean_odom = float(np.mean(np.linalg.norm(poses_odom[:, :2] - poses_gt[:, :2], axis=1)))
    mean_ekf = float(np.mean(np.linalg.norm(poses_ekf[:, :2] - poses_gt[:, :2], axis=1)))
    reducao_final = err_odom_final - err_ekf_final
    reducao_media = mean_odom - mean_ekf

    print("Pose final - Odometria:", poses_odom[-1].round(4))
    print("Pose final - EKF     :", poses_ekf[-1].round(4))
    print("Pose final - GT      :", poses_gt[-1].round(4))
    print("Erro final odometria (m):", round(err_odom_final, 4))
    print("Erro final EKF (m):", round(err_ekf_final, 4))
    print("Reducao de erro final (m):", round(reducao_final, 4))
    print("Erro medio odometria (m):", round(mean_odom, 4))
    print("Erro medio EKF (m):", round(mean_ekf, 4))
    print("Reducao de erro medio (m):", round(reducao_media, 4))
    print("Landmarks estimados:", len(landmarks))


    (OUT / "ekf_slam_metricas.json").write_text(json.dumps({
        "err_odom_final_m": err_odom_final,
        "err_ekf_final_m": err_ekf_final,
        "reducao_final_m": reducao_final,
        "mean_odom_m": mean_odom,
        "mean_ekf_m": mean_ekf,
        "reducao_media_m": reducao_media,
        "n_landmarks": int(len(landmarks)),
    }, indent=2), encoding="utf-8")

    # Discussao de limitacoes.
    discussao = (
        "Limitacoes do EKF-SLAM: custo quadratico no numero de landmarks, "
        "sensibilidade a associacao incorreta e linearizacao de Jacobianas. "
        "Graph-SLAM (pose graph) endereca isso com otimizacao global esparsa, "
        "fechamento de loop e menos dependencia de associacao sequencial."
    )
    (OUT / "discussao_ekf_slam.txt").write_text(discussao, encoding="utf-8")
    print(discussao)
    print("AT EX2 Item B concluido em:", OUT)


if __name__ == "__main__":
    main()
    print("AT EX2 Item B concluido em:", OUT)