"""
EXEMPLO 05 — DIVIDIR STEERING EM BINS

OBJETIVO
Transformar temporariamente o steering contínuo em faixas para estratificação.

COMO FUNCIONA
O código usa limites fixos entre -1 e +1 e conta quantos frames pertencem a cada intervalo. Os bins são apenas uma ferramenta estatística; os rótulos continuam contínuos para regressão.

IMPORTÂNCIA NA DIREÇÃO AUTÔNOMA
A estratificação por bins ajuda a preservar a presença de curvas e retas nos conjuntos de treino, validação e teste.

COMO EXECUTAR
python exemplos/05_bins_steering.py

DADOS UTILIZADOS
O programa lê frames e comandos de direção do dataset Udacity Self-Driving Car
Simulator. O steering é mantido na unidade original do CSV (comando normalizado),
não convertido artificialmente para graus. Se o dataset completo não estiver
presente, execute primeiro download_udacity_dataset.py.
"""

import os,csv
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
DATA=Path(os.environ.get("UDACITY_DATA_DIR",ROOT/"data"/"udacity"))
if not (DATA/"driving_log.csv").exists(): DATA=ROOT/"data"/"udacity_sample"
with open(DATA/"driving_log.csv",newline="",encoding="utf-8") as f: rows=list(csv.DictReader(f))
y=np.array([float(r["steering"]) for r in rows])
edges=np.array([-1,-.75,-.50,-.25,-.10,.10,.25,.50,.75,1.00001])
bins=np.digitize(y,edges[1:-1])
for b in range(len(edges)-1):
    print(f"[{edges[b]:.2f}, {edges[b+1]:.2f}): {int(np.sum(bins==b))} frames")
