"""
EXEMPLO 15 — ADICIONAR SOMBRA SINTÉTICA

OBJETIVO
Simular uma sombra projetada sobre a estrada.

COMO FUNCIONA
O código desenha um polígono em uma máscara e reduz a intensidade dos pixels cobertos. A geometria da pista não muda, portanto o steering permanece igual.

IMPORTÂNCIA NA DIREÇÃO AUTÔNOMA
Sombras de árvores, edifícios e veículos alteram fortemente a aparência da estrada. O augmentation ajuda a reduzir a dependência da rede em relação à iluminação uniforme.

COMO EXECUTAR
python exemplos/15_sombra_sintetica.py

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
h,w=img.shape[:2];mask=np.zeros((h,w),np.uint8)
cv2.fillPoly(mask,[np.array([[(int(w*.1),int(h*.25)),(int(w*.7),int(h*.2)),(int(w*.95),h),(int(w*.35),h)]],np.int32)],255)
shadow=img.copy();shadow[mask>0]=(shadow[mask>0].astype(np.float32)*.55).astype(np.uint8)
fig,ax=plt.subplots(1,2,figsize=(9,3))
ax[0].imshow(img);ax[0].set_title("Original");ax[1].imshow(shadow);ax[1].set_title("Sombra sintética")
for a in ax:a.axis("off")
plt.tight_layout();plt.show()
