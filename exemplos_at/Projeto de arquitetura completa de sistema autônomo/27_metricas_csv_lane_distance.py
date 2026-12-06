"""Exemplo 27 — Calcular métricas por episódio e gravar CSV."""
import csv
from pathlib import Path
import numpy as np

rows=[
 {"episode":1,"steps":500,"fps_pipeline_mean":18.4,"collision":0,"distance_m":410.2,"lane_time_pct":92.4},
 {"episode":2,"steps":500,"fps_pipeline_mean":17.9,"collision":0,"distance_m":398.8,"lane_time_pct":90.1},
]
path=Path("metricas_demo.csv")
with path.open("w",newline="",encoding="utf-8") as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
print("CSV:",path.resolve())
print("FPS médio:",np.mean([r["fps_pipeline_mean"] for r in rows]))
