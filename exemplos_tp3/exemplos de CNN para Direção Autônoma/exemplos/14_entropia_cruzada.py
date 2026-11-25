"""
EXEMPLO 14 — CALCULAR A CROSS-ENTROPY MANUALMENTE

OBJETIVO: Compreender a penalização de probabilidades erradas.
COMO FUNCIONA: Compreender a penalização de probabilidades erradas.
O programa utiliza somente as operações necessárias ao seu objetivo.
Nas práticas com CNN, TensorFlow lê imagens nas cinco pastas de categorias
e utiliza uma saída Softmax com cinco probabilidades.
APLICAÇÃO: aplicar o conceito à classificação de rodovia, interseção,
estacionamento, zona escolar e obra. Compare os resultados por classe e
lembre que o dataset demonstrativo NÃO valida generalização em vias reais.
EXECUÇÃO: python exemplos/14_entropia_cruzada.py
DADOS: conjunto sintético demonstrativo integrado; não é um benchmark real.
"""
from pathlib import Path
import os
ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
DATA = Path(os.environ.get("TRAFFIC_DATA_DIR", ROOT / "data" / "traffic_scenes"))
OUT = ROOT / "resultados" / "14_entropia_cruzada"
OUT.mkdir(parents=True, exist_ok=True)
CLASSES = ("highway", "intersection", "parking", "school_zone", "construction")

import numpy as np
probs=np.asarray([[.8,.1,.05,.03,.02],[.1,.15,.6,.1,.05]])
y=np.array([0,2]);loss=-np.log(probs[np.arange(len(y)),y]).mean()
print('Rótulos corretos:',y,'loss média:',loss)
print('Uma probabilidade baixa na classe correta gera grande penalidade.')
