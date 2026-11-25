"""
EXEMPLO 04 — HISTOGRAMA DOS COMANDOS DE DIREÇÃO

OBJETIVO
Mostrar a distribuição dos valores de steering no conjunto de dados.

COMO FUNCIONA
O código lê os valores da coluna steering e plota um histograma. Valores próximos de zero representam condução aproximadamente reta; valores positivos e negativos indicam comandos para lados opostos, conforme a convenção do dataset.

IMPORTÂNCIA NA DIREÇÃO AUTÔNOMA
Datasets de direção costumam conter muito mais retas que curvas. O histograma mostra esse desequilíbrio, que pode levar a rede a prever quase sempre valores próximos de zero.

COMO EXECUTAR
python exemplos/04_histograma_steering.py

DADOS UTILIZADOS
O programa lê frames e comandos de direção do dataset Udacity Self-Driving Car
Simulator. O steering é mantido na unidade original do CSV (comando normalizado),
não convertido artificialmente para graus. Se o dataset completo não estiver
presente, execute primeiro download_udacity_dataset.py.
"""

import os,csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
DATA=Path(os.environ.get("UDACITY_DATA_DIR",ROOT/"data"/"udacity"))
if not (DATA/"driving_log.csv").exists(): DATA=ROOT/"data"/"udacity_sample"
with open(DATA/"driving_log.csv",newline="",encoding="utf-8") as f: rows=list(csv.DictReader(f))
y=np.array([float(r["steering"]) for r in rows])
plt.figure(figsize=(9,4))
plt.hist(y,bins=30,edgecolor="black")
plt.xlabel("Steering (comando normalizado)"); plt.ylabel("Número de frames")
plt.title("Distribuição original do steering — Udacity")
plt.grid(alpha=.2); plt.tight_layout(); plt.show()
print("Mínimo:",y.min(),"Máximo:",y.max(),"Média:",y.mean(),"Desvio:",y.std())
