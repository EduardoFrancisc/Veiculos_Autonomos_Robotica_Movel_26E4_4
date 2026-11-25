"""
EXEMPLO 16 — CROP ALEATÓRIO MANTENDO A REGIÃO INFERIOR

OBJETIVO
Variar a parte superior removida e manter a região da estrada.

COMO FUNCIONA
O código sorteia uma porcentagem da parte superior do frame, recorta a imagem e redimensiona para 160×96. O rótulo de steering permanece igual porque o recorte não desloca horizontalmente a cena.

IMPORTÂNCIA NA DIREÇÃO AUTÔNOMA
Esse crop reduz a influência de céu e capô. Recortes laterais exigiriam correção geométrica e do rótulo.

COMO EXECUTAR
python exemplos/16_crop_aleatorio.py

DADOS UTILIZADOS
O programa lê frames e comandos de direção do dataset Udacity Self-Driving Car
Simulator. O steering é mantido na unidade original do CSV (comando normalizado),
não convertido artificialmente para graus. Se o dataset completo não estiver
presente, execute primeiro download_udacity_dataset.py.
"""

import os,csv
from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
DATA=Path(os.environ.get("UDACITY_DATA_DIR",ROOT/"data"/"udacity"))
if not (DATA/"driving_log.csv").exists():DATA=ROOT/"data"/"udacity_sample"
with open(DATA/"driving_log.csv",newline="",encoding="utf-8") as f:row=next(csv.DictReader(f))
p=Path(row["center"])
if not p.is_absolute():p=DATA/p
if not p.exists():p=DATA/"IMG"/Path(row["center"]).name
img=cv2.cvtColor(cv2.imread(str(p)),cv2.COLOR_BGR2RGB)
rng=np.random.default_rng(16);fig,ax=plt.subplots(1,4,figsize=(12,3))
for a in ax:
    top=int(rng.uniform(.05,.25)*img.shape[0])
    crop=cv2.resize(img[top:,:],(160,96))
    a.imshow(crop);a.set_title(f"top={top}px");a.axis("off")
plt.tight_layout();plt.show()
