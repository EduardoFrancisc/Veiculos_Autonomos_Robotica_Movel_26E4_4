"""
EXEMPLO 13 — INTERPRETAR O SOFTMAX DE CINCO SAÍDAS

OBJETIVO: Entender a soma 1 das probabilidades de classe.
COMO FUNCIONA: Entender a soma 1 das probabilidades de classe.
O programa utiliza somente as operações necessárias ao seu objetivo.
Nas práticas com CNN, TensorFlow lê imagens nas cinco pastas de categorias
e utiliza uma saída Softmax com cinco probabilidades.
APLICAÇÃO: aplicar o conceito à classificação de rodovia, interseção,
estacionamento, zona escolar e obra. Compare os resultados por classe e
lembre que o dataset demonstrativo NÃO valida generalização em vias reais.
EXECUÇÃO: python exemplos/13_softmax_probabilidades.py
DADOS: conjunto sintético demonstrativo integrado; não é um benchmark real.
"""
from pathlib import Path
import os
ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
DATA = Path(os.environ.get("TRAFFIC_DATA_DIR", ROOT / "data" / "traffic_scenes"))
OUT = ROOT / "resultados" / "13_softmax_probabilidades"
OUT.mkdir(parents=True, exist_ok=True)
CLASSES = ("highway", "intersection", "parking", "school_zone", "construction")

import numpy as np
logits=np.array([1.2,2.8,-.3,1.4,.1])
e=np.exp(logits-logits.max());probs=e/e.sum()
for c,p in zip(CLASSES,probs):print(f'{c:14s} {p:.3f}')
print('Soma:',probs.sum(),'predição:',CLASSES[int(probs.argmax())])
