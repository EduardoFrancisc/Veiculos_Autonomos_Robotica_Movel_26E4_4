"""
EXEMPLO 14 — VARIAÇÃO ALEATÓRIA DE BRILHO

OBJETIVO
Simular diferenças de exposição sem alterar o rótulo de direção.

COMO FUNCIONA
O programa converte o frame de RGB para HSV, multiplica o canal V por fatores diferentes e volta para RGB. Como a geometria não muda, o steering permanece igual.

IMPORTÂNCIA NA DIREÇÃO AUTÔNOMA
Variações de brilho ajudam a rede a não depender de uma única condição de iluminação. Valores extremos podem apagar marcações e criar exemplos pouco plausíveis.

COMO EXECUTAR
python exemplos/14_brilho_aleatorio.py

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
fig,ax=plt.subplots(1,4,figsize=(12,3))
for a,factor in zip(ax,[.65,.85,1.0,1.25]):
    hsv=cv2.cvtColor(img,cv2.COLOR_RGB2HSV)
    hsv[:,:,2]=np.clip(hsv[:,:,2].astype(np.float32)*factor,0,255).astype(np.uint8)
    out=cv2.cvtColor(hsv,cv2.COLOR_HSV2RGB)
    a.imshow(out);a.set_title(f"Brilho × {factor}");a.axis("off")
plt.tight_layout();plt.show()
