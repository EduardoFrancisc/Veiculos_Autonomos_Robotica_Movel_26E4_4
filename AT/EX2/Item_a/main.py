from pathlib import Path
import json
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import utils


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "resultados" / "main"
OUT.mkdir(parents=True, exist_ok=True)
matplotlib.use("Agg")

def main():
    d = utils.data(n=50, seed=42)
    poses_gt = d["poses"]
    scans = d["scans"]

    # Parte 2: ICP entre dois scans consecutivos.
    src = scans[1]["points"]
    tgt = scans[0]["points"]
    result = utils.icp_2d(src, tgt)
    print("ICP - iteracoes:", result["iterations"])
    print("ICP - inliers:", result["inliers"])
    print("ICP - fitness:", round(result["fitness"], 3))
    print("ICP - RMSE (m):", round(result["rmse"], 4))
    print("ICP - translacao estimada (m):", result["t"].round(4))
    print("ICP - rotacao estimada (graus):", round(np.degrees(result["theta"]), 3))

    aligned = result["aligned"]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(tgt[:, 0], tgt[:, 1], s=2, c="black", label="Target (scan0)")
    ax.scatter(src[:, 0], src[:, 1], s=2, c="red", alpha=0.3, label="Source original")
    ax.scatter(aligned[:, 0], aligned[:, 1], s=2, c="blue", alpha=0.3, label="Source alinhado")
    ax.set_title("ICP: registro de dois scans consecutivos")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.axis("equal")
    ax.grid(True, alpha=0.3)
    ax.legend(markerscale=4)
    fig.tight_layout()
    fig.savefig(OUT / "icp_registro_dois_scans.png", dpi=150)
    plt.close(fig)

    # Parte 3: odometria acumulada ao longo de 50 scans.
    odom = utils.estimate_odometry(scans)
    est_poses = odom["poses"]

    # Mapa global acumulado usando poses estimadas.
    global_points = []
    for pose, scan in zip(est_poses, scans):
        pts = utils.transform_points(scan["points"], pose)
        global_points.append(pts)
    global_points = np.vstack(global_points)

    fig, ax = plt.subplots(figsize=(9, 7))
    ax.scatter(global_points[:, 0], global_points[:, 1], s=1, alpha=0.25, c="gray", label="Mapa acumulado")
    ax.plot(est_poses[:, 0], est_poses[:, 1], "-o", markersize=3, label="Trajeto estimado (ICP)")
    ax.plot(poses_gt[:, 0], poses_gt[:, 1], "--", label="Ground truth")
    ax.set_title("Mapa 2D acumulado e trajeto estimado (50 scans)")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.axis("equal")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "mapa_trajeto_icp_50.png", dpi=150)
    plt.close(fig)
    print("Grafico salvo:", OUT / "mapa_trajeto_icp_50.png")

    # Erro de drift acumulado.
    drift_final = float(np.linalg.norm(est_poses[-1, :2] - poses_gt[-1, :2]))
    mean_pose_error = float(np.mean(np.linalg.norm(est_poses[:, :2] - poses_gt[:, :2], axis=1)))
    print("Drift final (m):", round(drift_final, 4))
    print("Erro medio de pose (m):", round(mean_pose_error, 4))

    
    (OUT / "odometria_metricas.json").write_text(json.dumps({
        "drift_final_m": drift_final,
        "mean_pose_error_m": mean_pose_error,
        "n_scans": len(scans),
        "icp_rmse": result["rmse"],
        "icp_fitness": result["fitness"],
    }, indent=2), encoding="utf-8")
    print("AT EX2 Item A (partes 2-3) concluido em:", OUT)


if __name__ == "__main__":
    main()
    print("AT EX2 Item A (partes 2-3) concluido em:", OUT)