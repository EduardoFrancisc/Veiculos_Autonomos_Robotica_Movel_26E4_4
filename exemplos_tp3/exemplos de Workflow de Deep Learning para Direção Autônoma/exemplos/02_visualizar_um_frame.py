"""
EXEMPLO 02 — VISUALIZAR AS CÂMERAS DISPONÍVEIS

OBJETIVO
Exibir as imagens de câmera disponíveis no registro (center/left/right) e o steering associado.

COMO FUNCIONA
O código lê a primeira linha do CSV, localiza as imagens center/left/right que estiverem disponíveis, converte BGR para RGB e as mostra lado a lado com o valor de steering. O rótulo permanece na unidade original registrada pelo simulador.

IMPORTÂNCIA NA DIREÇÃO AUTÔNOMA
A associação visual entre imagem e rótulo é fundamental: um erro de sincronização ensina à rede uma relação incorreta entre cena e comando.

COMO EXECUTAR
python exemplos/02_visualizar_um_frame.py

DADOS UTILIZADOS
O programa lê frames e comandos de direção do dataset Udacity Self-Driving Car
Simulator. O steering é mantido na unidade original do CSV (comando normalizado),
não convertido artificialmente para graus. Se o dataset completo não estiver
presente, execute primeiro download_udacity_dataset.py.
"""

import csv, os
from pathlib import Path
import cv2
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
DATA = Path(os.environ.get("UDACITY_DATA_DIR", ROOT / "data" / "udacity"))
if not (DATA / "driving_log.csv").exists():
    DATA = ROOT / "data" / "udacity_sample"

with open(DATA / "driving_log.csv", newline="", encoding="utf-8") as f:
    row = next(csv.DictReader(f))

views = []
for camera in ("center", "left", "right"):
    value = row.get(camera, "").strip()
    if not value:
        continue
    p = Path(value)
    if not p.is_absolute():
        p = DATA / p
    if not p.exists():
        p = DATA / "IMG" / Path(value).name
    img = cv2.imread(str(p))
    if img is not None:
        views.append((camera, cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))

if not views:
    raise FileNotFoundError("Nenhuma imagem de câmera foi encontrada para este registro.")

fig, axes = plt.subplots(1, len(views), figsize=(5 * len(views), 3))
if len(views) == 1:
    axes = [axes]
for ax, (camera, img) in zip(axes, views):
    ax.imshow(img)
    ax.set_title(camera.upper())
    ax.axis("off")
fig.suptitle(f"Steering={float(row['steering']):.4f} (comando normalizado)")
plt.tight_layout()
plt.show()
