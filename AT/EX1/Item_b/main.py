from pathlib import Path
import utils

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "resultados" / "main"
OUT.mkdir(parents=True, exist_ok=True)


def main():
    step_rows, episode_rows = utils.run_meta_pipeline(
        episodes=3, steps=300, seed=100, render=False,
        yolo_every=1, lane_change_step=120, traffic_density=0.08,
        yolo_weights=str(ROOT / "yolov8n.pt"), yolo_imgsz=320,
    )
    if episode_rows:
        collisions = sum(bool(r["collision"]) for r in episode_rows)
        print("\nResumo:")
        for row in episode_rows:
            print(row)
        print(f"Taxa de episodios com colisao: {collisions}/{len(episode_rows)}")
        print("CSV por step:", OUT / "metadrive_step_metrics.csv")
        print("CSV por episodio:", OUT / "metadrive_episode_metrics.csv")

    # Diagrama de blocos do sistema.
    diagram_path = utils.make_block_diagram(OUT / "diagrama_blocos_pipeline.png")
    print("Diagrama de blocos salvo:", diagram_path)

    # Analise de gargalo de latencia (media por modulo).
    if episode_rows:
        names = ["lane", "YOLO", "flow", "planning", "control", "simulation"]
        cols = ["mean_lane_ms", "mean_yolo_ms", "mean_flow_ms", "mean_planning_ms",
                "mean_control_ms", "mean_simulation_ms"]
        vals = [float(__import__("numpy").nanmean([r[c] for r in episode_rows])) for c in cols]
        bottleneck = names[int(__import__("numpy").argmax(vals))]
        relatorio = (
            "Analise de gargalo de latencia:\n"
            f"Modulo mais lento (media): {bottleneck} "
            f"({max(vals):.2f} ms).\n"
            "O pipeline total e dominado pelo simulador/YOLO; otimizacoes "
            "incluem frame skip, resolucao reduzida e execucao em GPU.\n"
        )
        (OUT / "analise_gargalo.txt").write_text(relatorio, encoding="utf-8")
        print(relatorio)
    print("AT EX1 Item B concluido em:", OUT)


if __name__ == "__main__":
    main()
    print("AT EX1 Item B concluido em:", OUT)