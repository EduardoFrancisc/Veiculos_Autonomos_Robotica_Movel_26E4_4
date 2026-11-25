"""
EXEMPLO 10 — RECORTAR A REGIÃO ÚTIL DA PISTA

OBJETIVO
Remover parte do céu e do capô, preservando a estrada.

COMO FUNCIONA
O código lê uma imagem central, remove uma faixa superior e uma pequena parte inferior e compara o resultado. O recorte concentra a entrada na região em que aparecem as faixas e a geometria da via.

IMPORTÂNCIA NA DIREÇÃO AUTÔNOMA
Reduzir informação irrelevante pode facilitar o aprendizado da CNN, mas um corte agressivo pode eliminar contexto necessário. O mesmo recorte deve ser usado no treino e na inferência.

COMO EXECUTAR
python exemplos/10_crop_regiao_pista.py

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
if not (DATA/"driving_log.csv").exists(): DATA=ROOT/"data"/"udacity_sample"
with open(DATA/"driving_log.csv",newline="",encoding="utf-8") as f: row=next(csv.DictReader(f))
p=Path(row["center"])
if not p.is_absolute(): p=DATA/p
if not p.exists(): p=DATA/"IMG"/Path(row["center"]).name
img=cv2.cvtColor(cv2.imread(str(p)),cv2.COLOR_BGR2RGB)
h=img.shape[0]; crop=img[int(h*.12):int(h*.92),:]
fig,ax=plt.subplots(1,2,figsize=(10,3))
ax[0].imshow(img); ax[0].set_title("Frame original"); ax[1].imshow(crop); ax[1].set_title("Região recortada")
for a in ax:a.axis("off")
plt.tight_layout();plt.show()
