"""
EXEMPLO 02 — CONTAR IMAGENS POR CLASSE

OBJETIVO: Validar a presença das 5 categorias nos 3 splits.
COMO FUNCIONA: Validar a presença das 5 categorias nos 3 splits.
O programa utiliza somente as operações necessárias ao seu objetivo.
Nas práticas com CNN, TensorFlow lê imagens nas cinco pastas de categorias
e utiliza uma saída Softmax com cinco probabilidades.
APLICAÇÃO: aplicar o conceito à classificação de rodovia, interseção,
estacionamento, zona escolar e obra. Compare os resultados por classe e
lembre que o dataset demonstrativo NÃO valida generalização em vias reais.
EXECUÇÃO: python exemplos/02_contar_classes.py
DADOS: conjunto sintético demonstrativo integrado; não é um benchmark real.
"""
from pathlib import Path
import os
ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
DATA = Path(os.environ.get("TRAFFIC_DATA_DIR", ROOT / "data" / "traffic_scenes"))
OUT = ROOT / "resultados" / "02_contar_classes"
OUT.mkdir(parents=True, exist_ok=True)
CLASSES = ("highway", "intersection", "parking", "school_zone", "construction")

from collections import defaultdict
counts={}
for part in ('train','val','test'):
    counts[part]={c:len(list((DATA/part/c).glob('*.jpg'))) for c in CLASSES}
    print(part,counts[part])
assert all(v>0 for d in counts.values() for v in d.values()),'Há classe vazia!'
