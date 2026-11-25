"""
EXEMPLO 21 — BATCHNORM E ESTATÍSTICAS DO LOTE

OBJETIVO: Comparar média e desvio após normalização durante treinamento.
COMO FUNCIONA: Comparar média e desvio após normalização durante treinamento.
O programa utiliza somente as operações necessárias ao seu objetivo.
Nas práticas com CNN, TensorFlow lê imagens nas cinco pastas de categorias
e utiliza uma saída Softmax com cinco probabilidades.
APLICAÇÃO: aplicar o conceito à classificação de rodovia, interseção,
estacionamento, zona escolar e obra. Compare os resultados por classe e
lembre que o dataset demonstrativo NÃO valida generalização em vias reais.
EXECUÇÃO: python exemplos/21_batchnorm_estatisticas.py
DADOS: conjunto sintético demonstrativo integrado; não é um benchmark real.
"""
from pathlib import Path
import os
ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
DATA = Path(os.environ.get("TRAFFIC_DATA_DIR", ROOT / "data" / "traffic_scenes"))
OUT = ROOT / "resultados" / "21_batchnorm_estatisticas"
OUT.mkdir(parents=True, exist_ok=True)
CLASSES = ("highway", "intersection", "parking", "school_zone", "construction")

import tensorflow as tf
x=tf.random.normal((16,20),mean=4,stddev=2,seed=42)
bn=tf.keras.layers.BatchNormalization()
y=bn(x,training=True)
print('Média antes:',float(tf.reduce_mean(x)),'após:',float(tf.reduce_mean(y)))
print('DP antes:',float(tf.math.reduce_std(x)),'após:',float(tf.math.reduce_std(y)))
