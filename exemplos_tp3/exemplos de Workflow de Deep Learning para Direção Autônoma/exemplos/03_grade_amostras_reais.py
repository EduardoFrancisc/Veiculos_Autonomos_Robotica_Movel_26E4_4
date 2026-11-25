"""
EXEMPLO 03 — MONTAR UMA GRADE DE FRAMES REAIS

OBJETIVO
Visualizar 24 frames da câmera central com seus rótulos.

COMO FUNCIONA
O programa percorre registros do CSV, abre os arquivos de imagem, converte para RGB e monta uma grade 4×6. Cada quadro recebe o valor de steering correspondente, permitindo comparar retas e curvas.

IMPORTÂNCIA NA DIREÇÃO AUTÔNOMA
A grade revela diversidade, repetição de frames, enquadramentos e possíveis erros de rótulo antes do treinamento.

COMO EXECUTAR
python exemplos/03_grade_amostras_reais.py

DADOS UTILIZADOS
O programa lê frames e comandos de direção do dataset Udacity Self-Driving Car
Simulator. O steering é mantido na unidade original do CSV (comando normalizado),
não convertido artificialmente para graus. Se o dataset completo não estiver
presente, execute primeiro download_udacity_dataset.py.
"""

import os, csv
from pathlib import Path
import cv2
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
DATA=Path(os.environ.get("UDACITY_DATA_DIR",ROOT/"data"/"udacity"))
if not (DATA/"driving_log.csv").exists(): DATA=ROOT/"data"/"udacity_sample"
with open(DATA/"driving_log.csv",newline="",encoding="utf-8") as f: rows=list(csv.DictReader(f))
if len(rows)<24: raise SystemExit("A grade precisa de 24 imagens. Execute download_udacity_dataset.py.")
fig,axes=plt.subplots(4,6,figsize=(15,8))
shown=0
for ax,row in zip(axes.flat,rows):
    p=Path(row["center"])
    if not p.is_absolute(): p=DATA/p
    if not p.exists(): p=DATA/"IMG"/Path(row["center"]).name
    img=cv2.imread(str(p))
    if img is None: ax.axis("off"); continue
    img=cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
    ax.imshow(img); ax.set_title(f"steering={float(row['steering']):.2f}",fontsize=8); ax.axis("off")
    shown+=1
plt.suptitle(f"Amostras do Udacity — {shown} frames",fontsize=14)
plt.tight_layout(); plt.show()
