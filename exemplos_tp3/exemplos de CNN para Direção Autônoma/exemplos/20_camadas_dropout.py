"""
EXEMPLO 20 — OBSERVAR DROPOUT TREINO VS INFERÊNCIA

OBJETIVO: Verificar diferença entre treinamento e previsão.
COMO FUNCIONA: Verificar diferença entre treinamento e previsão.
O programa utiliza somente as operações necessárias ao seu objetivo.
Nas práticas com CNN, TensorFlow lê imagens nas cinco pastas de categorias
e utiliza uma saída Softmax com cinco probabilidades.
APLICAÇÃO: aplicar o conceito à classificação de rodovia, interseção,
estacionamento, zona escolar e obra. Compare os resultados por classe e
lembre que o dataset demonstrativo NÃO valida generalização em vias reais.
EXECUÇÃO: python exemplos/20_camadas_dropout.py
DADOS: conjunto sintético demonstrativo integrado; não é um benchmark real.
"""
from pathlib import Path
import os
ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
DATA = Path(os.environ.get("TRAFFIC_DATA_DIR", ROOT / "data" / "traffic_scenes"))
OUT = ROOT / "resultados" / "20_camadas_dropout"
OUT.mkdir(parents=True, exist_ok=True)
CLASSES = ("highway", "intersection", "parking", "school_zone", "construction")

import numpy as np
import tensorflow as tf
tf.keras.utils.set_random_seed(42)
layer=tf.keras.layers.Dropout(.5)
x=tf.ones((1,10))
print('Treinamento:',layer(x,training=True).numpy())
print('Inferência:',layer(x,training=False).numpy())
