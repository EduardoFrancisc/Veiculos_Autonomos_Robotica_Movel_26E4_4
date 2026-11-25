"""
EXEMPLO 11 — REDIMENSIONAR PARA A ENTRADA DA CNN

OBJETIVO
Padronizar os frames em 160×96 pixels.

COMO FUNCIONA
O programa aplica o recorte da pista e redimensiona a imagem para largura 160 e altura 96. Em seguida, imprime as dimensões originais e finais.

IMPORTÂNCIA NA DIREÇÃO AUTÔNOMA
Uma CNN precisa receber tensores com dimensões consistentes. A resolução menor reduz memória e custo, mas pode eliminar detalhes finos da pista.

COMO EXECUTAR
python exemplos/11_resize_entrada.py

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
if not p.is_absolute():p=DATA/p
if not p.exists():p=DATA/"IMG"/Path(row["center"]).name
img=cv2.cvtColor(cv2.imread(str(p)),cv2.COLOR_BGR2RGB)
crop=img[int(img.shape[0]*.12):int(img.shape[0]*.92)]
resized=cv2.resize(crop,(160,96),interpolation=cv2.INTER_AREA)
print("Original:",img.shape,"Entrada CNN:",resized.shape)
plt.figure(figsize=(8,3));plt.imshow(resized);plt.title("Frame 160×96");plt.axis("off");plt.show()
