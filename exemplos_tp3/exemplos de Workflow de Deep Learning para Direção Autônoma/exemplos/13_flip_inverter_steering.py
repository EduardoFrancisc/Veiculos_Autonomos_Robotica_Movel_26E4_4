"""
EXEMPLO 13 — FLIP HORIZONTAL COM INVERSÃO DO STEERING

OBJETIVO
Espelhar a imagem e inverter o sinal do comando de direção.

COMO FUNCIONA
O flip troca a posição esquerda/direita da pista. Para manter coerência semântica, o novo rótulo é calculado como steering multiplicado por -1. O exemplo mostra a imagem original e a espelhada.

IMPORTÂNCIA NA DIREÇÃO AUTÔNOMA
Se o frame for espelhado sem corrigir o rótulo, a rede recebe uma associação contraditória. O flip é uma transformação geométrica que exige transformar também o alvo.

COMO EXECUTAR
python exemplos/13_flip_inverter_steering.py

DADOS UTILIZADOS
O programa lê frames e comandos de direção do dataset Udacity Self-Driving Car
Simulator. O steering é mantido na unidade original do CSV (comando normalizado),
não convertido artificialmente para graus. Se o dataset completo não estiver
presente, execute primeiro download_udacity_dataset.py.
"""

import os,csv
from pathlib import Path
import cv2
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
DATA=Path(os.environ.get("UDACITY_DATA_DIR",ROOT/"data"/"udacity"))
if not (DATA/"driving_log.csv").exists():DATA=ROOT/"data"/"udacity_sample"
with open(DATA/"driving_log.csv",newline="",encoding="utf-8") as f:row=next(csv.DictReader(f))
p=Path(row["center"])
if not p.is_absolute():p=DATA/p
if not p.exists():p=DATA/"IMG"/Path(row["center"]).name
img=cv2.cvtColor(cv2.imread(str(p)),cv2.COLOR_BGR2RGB)
angle=float(row["steering"]); flipped=cv2.flip(img,1); new_angle=-angle
fig,ax=plt.subplots(1,2,figsize=(9,3))
ax[0].imshow(img);ax[0].set_title(f"Original: {angle:.3f}")
ax[1].imshow(flipped);ax[1].set_title(f"Flip: {new_angle:.3f}")
for a in ax:a.axis("off")
plt.tight_layout();plt.show()
