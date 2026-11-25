"""
EXEMPLO 08 — AUMENTAR BRILHO E CONTRASTE

OBJETIVO: Demonstrar perturbações fotométricas controladas.
COMO FUNCIONA: Demonstrar perturbações fotométricas controladas.
O programa utiliza somente as operações necessárias ao seu objetivo.
Nas práticas com CNN, TensorFlow lê imagens nas cinco pastas de categorias
e utiliza uma saída Softmax com cinco probabilidades.
APLICAÇÃO: aplicar o conceito à classificação de rodovia, interseção,
estacionamento, zona escolar e obra. Compare os resultados por classe e
lembre que o dataset demonstrativo NÃO valida generalização em vias reais.
EXECUÇÃO: python exemplos/08_brilho_e_contraste.py
DADOS: conjunto sintético demonstrativo integrado; não é um benchmark real.
"""
from pathlib import Path
import os
ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
DATA = Path(os.environ.get("TRAFFIC_DATA_DIR", ROOT / "data" / "traffic_scenes"))
OUT = ROOT / "resultados" / "08_brilho_e_contraste"
OUT.mkdir(parents=True, exist_ok=True)
CLASSES = ("highway", "intersection", "parking", "school_zone", "construction")

from PIL import Image,ImageEnhance
import matplotlib.pyplot as plt
p=next((DATA/'train'/CLASSES[0]).glob('*.jpg'))
im=Image.open(p).convert('RGB')
vars=[im,ImageEnhance.Brightness(im).enhance(.6),ImageEnhance.Contrast(im).enhance(1.5)]
fig,ax=plt.subplots(1,3,figsize=(12,3))
for a,v,n in zip(ax,vars,['original','escurecido','maior contraste']):
    a.imshow(v);a.set_title(n);a.axis('off')
fig.tight_layout();fig.savefig(OUT/'iluminacao.png');plt.close(fig)
