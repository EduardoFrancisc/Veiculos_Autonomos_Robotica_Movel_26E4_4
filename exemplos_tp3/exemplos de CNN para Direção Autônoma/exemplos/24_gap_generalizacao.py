"""
EXEMPLO 24 — CALCULAR O GAP DE GENERALIZAÇÃO

OBJETIVO: Comparar acurácias na mesma época.
COMO FUNCIONA: Comparar acurácias na mesma época.
O programa utiliza somente as operações necessárias ao seu objetivo.
Nas práticas com CNN, TensorFlow lê imagens nas cinco pastas de categorias
e utiliza uma saída Softmax com cinco probabilidades.
APLICAÇÃO: aplicar o conceito à classificação de rodovia, interseção,
estacionamento, zona escolar e obra. Compare os resultados por classe e
lembre que o dataset demonstrativo NÃO valida generalização em vias reais.
EXECUÇÃO: python exemplos/24_gap_generalizacao.py
DADOS: conjunto sintético demonstrativo integrado; não é um benchmark real.
"""
from pathlib import Path
import os
ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
DATA = Path(os.environ.get("TRAFFIC_DATA_DIR", ROOT / "data" / "traffic_scenes"))
OUT = ROOT / "resultados" / "24_gap_generalizacao"
OUT.mkdir(parents=True, exist_ok=True)
CLASSES = ("highway", "intersection", "parking", "school_zone", "construction")

import numpy as np
accuracy=[.65,.72,.81,.88];val_accuracy=[.63,.71,.70,.69]
gaps=np.asarray(accuracy)-np.asarray(val_accuracy)
for e,g in enumerate(gaps,1):print('Época',e,'gap',round(float(g),3))
print('Gap positivo alto sugere sobreajuste, mas deve ser visto junto à acurácia.')
