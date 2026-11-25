"""
EXEMPLO 12 — BASELINE POR CLASSE MAJORITÁRIA

OBJETIVO: Calcular a acurácia de um classificador trivial.
COMO FUNCIONA: Calcular a acurácia de um classificador trivial.
O programa utiliza somente as operações necessárias ao seu objetivo.
Nas práticas com CNN, TensorFlow lê imagens nas cinco pastas de categorias
e utiliza uma saída Softmax com cinco probabilidades.
APLICAÇÃO: aplicar o conceito à classificação de rodovia, interseção,
estacionamento, zona escolar e obra. Compare os resultados por classe e
lembre que o dataset demonstrativo NÃO valida generalização em vias reais.
EXECUÇÃO: python exemplos/12_baseline_maioria.py
DADOS: conjunto sintético demonstrativo integrado; não é um benchmark real.
"""
from pathlib import Path
import os
ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
DATA = Path(os.environ.get("TRAFFIC_DATA_DIR", ROOT / "data" / "traffic_scenes"))
OUT = ROOT / "resultados" / "12_baseline_maioria"
OUT.mkdir(parents=True, exist_ok=True)
CLASSES = ("highway", "intersection", "parking", "school_zone", "construction")

import numpy as np
train=np.asarray([len(list((DATA/'train'/c).glob('*.jpg'))) for c in CLASSES])
test=np.asarray([len(list((DATA/'test'/c).glob('*.jpg'))) for c in CLASSES])
major=int(train.argmax());acc=float(test[major]/test.sum())
print('Classe prevista sempre:',CLASSES[major]);print('Acurácia no teste:',round(acc,3))
print('A CNN deve ser comparada também a baselines simples.')
