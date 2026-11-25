"""
EXEMPLO 10 — AUDITAR DUPLICATAS EXATAS

OBJETIVO: Verificar risco de vazamento por arquivos idênticos.
COMO FUNCIONA: Verificar risco de vazamento por arquivos idênticos.
O programa utiliza somente as operações necessárias ao seu objetivo.
Nas práticas com CNN, TensorFlow lê imagens nas cinco pastas de categorias
e utiliza uma saída Softmax com cinco probabilidades.
APLICAÇÃO: aplicar o conceito à classificação de rodovia, interseção,
estacionamento, zona escolar e obra. Compare os resultados por classe e
lembre que o dataset demonstrativo NÃO valida generalização em vias reais.
EXECUÇÃO: python exemplos/10_auditoria_duplicatas.py
DADOS: conjunto sintético demonstrativo integrado; não é um benchmark real.
"""
from pathlib import Path
import os
ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
DATA = Path(os.environ.get("TRAFFIC_DATA_DIR", ROOT / "data" / "traffic_scenes"))
OUT = ROOT / "resultados" / "10_auditoria_duplicatas"
OUT.mkdir(parents=True, exist_ok=True)
CLASSES = ("highway", "intersection", "parking", "school_zone", "construction")

import hashlib
files=[p for s in ('train','val','test') for c in CLASSES for p in (DATA/s/c).glob('*.jpg')]
seen={};dups=[]
for p in files:
    h=hashlib.sha256(p.read_bytes()).hexdigest()
    if h in seen: dups.append((seen[h],p))
    else:seen[h]=p
print('Total:',len(files),'duplicatas exatas:',len(dups))
for a,b in dups[:5]:print(a,b)
print('Atenção: variantes visualmente similares podem escapar desta verificação.')
