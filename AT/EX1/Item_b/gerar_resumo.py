import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rows = list(csv.DictReader(open("AT/EX1/Item_b/resultados/main/metadrive_episode_metrics.csv", encoding="utf-8")))
ep = [int(r["episode"]) for r in rows]
steps = [int(r["steps_completed"]) for r in rows]
target = [int(r["target_steps"]) for r in rows]
dist = [float(r["distance_m"]) for r in rows]
lat = [float(r["mean_latency_ms"]) for r in rows]
coll = [1 if r["collision"] == "True" else 0 for r in rows]

fig, axes = plt.subplots(2, 2, figsize=(10, 8))
axes[0,0].bar(ep, steps, label="executados")
axes[0,0].plot(ep, target, "r--", label="alvo 300")
axes[0,0].set_title("Steps por episodio")
axes[0,0].set_xlabel("Episodio")
axes[0,0].set_ylabel("Steps")
axes[0,0].legend()
axes[0,1].bar(ep, dist, color="seagreen")
axes[0,1].set_title("Distancia media percorrida")
axes[0,1].set_xlabel("Episodio")
axes[0,1].set_ylabel("m")
axes[1,0].bar(ep, coll, color="firebrick")
axes[1,0].set_title("Colisao por episodio (0/1)")
axes[1,0].set_xlabel("Episodio")
axes[1,0].set_ylabel("colisao")
axes[1,1].bar(ep, lat, color="steelblue")
axes[1,1].set_title("Latencia media do pipeline")
axes[1,1].set_xlabel("Episodio")
axes[1,1].set_ylabel("ms")
fig.suptitle("Resumo: 3 episodios integrados (latencia, colisao, distancia)")
fig.tight_layout()
fig.savefig("AT/EX1/Item_b/resultados/main/resumo_episodios.png", dpi=150)
plt.close(fig)
print("salvo")