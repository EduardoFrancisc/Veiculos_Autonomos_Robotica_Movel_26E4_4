"""
EXEMPLO 12 — NORMALIZAR OS PIXELS

OBJETIVO
Converter os pixels de 0–255 para float32 entre 0 e 1.

COMO FUNCIONA
O código carrega um frame pré-processado, converte para float32 e divide por 255. Mostra o tipo numérico e os valores mínimo e máximo antes e depois.

IMPORTÂNCIA NA DIREÇÃO AUTÔNOMA
A normalização coloca a entrada em uma escala numérica estável. O modelo deste pacote também contém uma camada Rescaling; não aplique a divisão duas vezes no mesmo pipeline.

COMO EXECUTAR
python exemplos/12_normalizar_pixels.py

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
ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
DATA=Path(os.environ.get("UDACITY_DATA_DIR",ROOT/"data"/"udacity"))
if not (DATA/"driving_log.csv").exists():DATA=ROOT/"data"/"udacity_sample"
with open(DATA/"driving_log.csv",newline="",encoding="utf-8") as f:row=next(csv.DictReader(f))
p=Path(row["center"])
if not p.is_absolute():p=DATA/p
if not p.exists():p=DATA/"IMG"/Path(row["center"]).name
img=cv2.cvtColor(cv2.imread(str(p)),cv2.COLOR_BGR2RGB)
img=cv2.resize(img[int(img.shape[0]*.12):int(img.shape[0]*.92)],(160,96))
norm=img.astype(np.float32)/255.0
print("Antes:",img.dtype,img.min(),img.max())
print("Depois:",norm.dtype,float(norm.min()),float(norm.max()))
