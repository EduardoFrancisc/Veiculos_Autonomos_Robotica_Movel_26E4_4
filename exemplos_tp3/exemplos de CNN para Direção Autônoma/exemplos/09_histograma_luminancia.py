"""
EXEMPLO 09 — HISTOGRAMA DE LUMINÂNCIA

OBJETIVO: Relacionar distribuição de pixels a mudanças de iluminação.
COMO FUNCIONA: Relacionar distribuição de pixels a mudanças de iluminação.
O programa utiliza somente as operações necessárias ao seu objetivo.
Nas práticas com CNN, TensorFlow lê imagens nas cinco pastas de categorias
e utiliza uma saída Softmax com cinco probabilidades.
APLICAÇÃO: aplicar o conceito à classificação de rodovia, interseção,
estacionamento, zona escolar e obra. Compare os resultados por classe e
lembre que o dataset demonstrativo NÃO valida generalização em vias reais.
EXECUÇÃO: python exemplos/09_histograma_luminancia.py
DADOS: conjunto sintético demonstrativo integrado; não é um benchmark real.
"""
from pathlib import Path
import os
ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
DATA = Path(os.environ.get("TRAFFIC_DATA_DIR", ROOT / "data" / "traffic_scenes"))
OUT = ROOT / "resultados" / "09_histograma_luminancia"
OUT.mkdir(parents=True, exist_ok=True)
CLASSES = ("highway", "intersection", "parking", "school_zone", "construction")

import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
p=next((DATA/'train'/'intersection').glob('*.jpg'))
with Image.open(p) as im: gray=np.asarray(im.convert('L'))
plt.hist(gray.ravel(),bins=32);plt.xlabel('Intensidade 0–255');plt.ylabel('Pixels')
plt.tight_layout();plt.savefig(OUT/'luminancia.png');plt.close()
