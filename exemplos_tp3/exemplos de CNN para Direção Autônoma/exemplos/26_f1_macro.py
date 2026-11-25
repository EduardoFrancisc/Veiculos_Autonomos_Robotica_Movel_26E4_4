"""
EXEMPLO 26 — CALCULAR MACRO-F1 POR CLASSE

OBJETIVO: Complementar acurácia com medida por categoria.
COMO FUNCIONA: Complementar acurácia com medida por categoria.
O programa utiliza somente as operações necessárias ao seu objetivo.
Nas práticas com CNN, TensorFlow lê imagens nas cinco pastas de categorias
e utiliza uma saída Softmax com cinco probabilidades.
APLICAÇÃO: aplicar o conceito à classificação de rodovia, interseção,
estacionamento, zona escolar e obra. Compare os resultados por classe e
lembre que o dataset demonstrativo NÃO valida generalização em vias reais.
EXECUÇÃO: python exemplos/26_f1_macro.py
DADOS: conjunto sintético demonstrativo integrado; não é um benchmark real.
"""
from pathlib import Path
import os
ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
DATA = Path(os.environ.get("TRAFFIC_DATA_DIR", ROOT / "data" / "traffic_scenes"))
OUT = ROOT / "resultados" / "26_f1_macro"
OUT.mkdir(parents=True, exist_ok=True)
CLASSES = ("highway", "intersection", "parking", "school_zone", "construction")

from sklearn.metrics import classification_report
import numpy as np
truth=[0,1,2,3,4,0,1,2,3,4]
pred =[0,1,2,4,4,0,2,2,3,4]
print(classification_report(truth,pred,target_names=CLASSES,zero_division=0))
