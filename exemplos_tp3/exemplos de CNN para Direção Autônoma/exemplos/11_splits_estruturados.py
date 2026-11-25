"""
EXEMPLO 11 — VERIFICAR DIVISÃO TREINO/VALIDAÇÃO/TESTE

OBJETIVO: Conferir que as proporções e classes existem.
COMO FUNCIONA: Conferir que as proporções e classes existem.
O programa utiliza somente as operações necessárias ao seu objetivo.
Nas práticas com CNN, TensorFlow lê imagens nas cinco pastas de categorias
e utiliza uma saída Softmax com cinco probabilidades.
APLICAÇÃO: aplicar o conceito à classificação de rodovia, interseção,
estacionamento, zona escolar e obra. Compare os resultados por classe e
lembre que o dataset demonstrativo NÃO valida generalização em vias reais.
EXECUÇÃO: python exemplos/11_splits_estruturados.py
DADOS: conjunto sintético demonstrativo integrado; não é um benchmark real.
"""
from pathlib import Path
import os
ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
DATA = Path(os.environ.get("TRAFFIC_DATA_DIR", ROOT / "data" / "traffic_scenes"))
OUT = ROOT / "resultados" / "11_splits_estruturados"
OUT.mkdir(parents=True, exist_ok=True)
CLASSES = ("highway", "intersection", "parking", "school_zone", "construction")

counts=[]
for s in ('train','val','test'):
    n=sum(len(list((DATA/s/c).glob('*.jpg'))) for c in CLASSES)
    counts.append(n)
print('Contagens:',counts,'total:',sum(counts))
print('Proporções:',[round(n/sum(counts),3) for n in counts])
print('Imagens derivadas de cenas-base podem vazar semanticamente entre os splits!')
