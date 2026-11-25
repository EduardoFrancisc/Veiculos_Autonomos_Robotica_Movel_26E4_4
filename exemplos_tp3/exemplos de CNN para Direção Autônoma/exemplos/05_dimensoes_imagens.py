"""
EXEMPLO 05 — EXAMINAR RESOLUÇÕES DAS IMAGENS

OBJETIVO: Verificar dimensões RGB e canais.
COMO FUNCIONA: Verificar dimensões RGB e canais.
O programa utiliza somente as operações necessárias ao seu objetivo.
Nas práticas com CNN, TensorFlow lê imagens nas cinco pastas de categorias
e utiliza uma saída Softmax com cinco probabilidades.
APLICAÇÃO: aplicar o conceito à classificação de rodovia, interseção,
estacionamento, zona escolar e obra. Compare os resultados por classe e
lembre que o dataset demonstrativo NÃO valida generalização em vias reais.
EXECUÇÃO: python exemplos/05_dimensoes_imagens.py
DADOS: conjunto sintético demonstrativo integrado; não é um benchmark real.
"""
from pathlib import Path
import os
ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
DATA = Path(os.environ.get("TRAFFIC_DATA_DIR", ROOT / "data" / "traffic_scenes"))
OUT = ROOT / "resultados" / "05_dimensoes_imagens"
OUT.mkdir(parents=True, exist_ok=True)
CLASSES = ("highway", "intersection", "parking", "school_zone", "construction")

from PIL import Image
for c in CLASSES:
    p=next((DATA/'train'/c).glob('*.jpg'))
    with Image.open(p) as im: print(c,'tamanho:',im.size,'modo:',im.mode)
