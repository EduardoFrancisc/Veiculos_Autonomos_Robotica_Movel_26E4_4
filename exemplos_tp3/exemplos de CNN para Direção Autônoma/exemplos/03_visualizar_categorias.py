"""
EXEMPLO 03 — VISUALIZAR AS CINCO CATEGORIAS

OBJETIVO: Inspecionar uma imagem de cada classe.
COMO FUNCIONA: Inspecionar uma imagem de cada classe.
O programa utiliza somente as operações necessárias ao seu objetivo.
Nas práticas com CNN, TensorFlow lê imagens nas cinco pastas de categorias
e utiliza uma saída Softmax com cinco probabilidades.
APLICAÇÃO: aplicar o conceito à classificação de rodovia, interseção,
estacionamento, zona escolar e obra. Compare os resultados por classe e
lembre que o dataset demonstrativo NÃO valida generalização em vias reais.
EXECUÇÃO: python exemplos/03_visualizar_categorias.py
DADOS: conjunto sintético demonstrativo integrado; não é um benchmark real.
"""
from pathlib import Path
import os
ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
DATA = Path(os.environ.get("TRAFFIC_DATA_DIR", ROOT / "data" / "traffic_scenes"))
OUT = ROOT / "resultados" / "03_visualizar_categorias"
OUT.mkdir(parents=True, exist_ok=True)
CLASSES = ("highway", "intersection", "parking", "school_zone", "construction")

from PIL import Image
import numpy as np

def sample_images(split="train", per_class=1, size=(128,96)):
    """Lê somente a quantidade de imagens necessária ao exemplo."""
    xs,ys=[],[]
    for idx,cls in enumerate(CLASSES):
        paths=sorted((DATA/split/cls).glob("*.jpg"))[:per_class]
        for p in paths:
            with Image.open(p) as im:
                xs.append(np.asarray(im.convert("RGB").resize(size),dtype=np.uint8))
            ys.append(idx)
    return np.stack(xs),np.asarray(ys)

import matplotlib.pyplot as plt
X,y=sample_images()
fig,axes=plt.subplots(1,5,figsize=(14,3))
for i,ax in enumerate(axes):
    ax.imshow(X[i]);ax.set_title(CLASSES[i]);ax.axis('off')
fig.tight_layout();fig.savefig(OUT/'cinco_categorias.png',dpi=150);plt.close(fig)
print('Grade salva:',OUT/'cinco_categorias.png')
