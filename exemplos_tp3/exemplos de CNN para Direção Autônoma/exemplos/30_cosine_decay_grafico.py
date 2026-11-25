"""
EXEMPLO 30 — VISUALIZAR COSINEDECAYRESTARTS

OBJETIVO: Demonstrar reinícios quentes e amplitude decrescente.
COMO FUNCIONA: Demonstrar reinícios quentes e amplitude decrescente.
O programa utiliza somente as operações necessárias ao seu objetivo.
Nas práticas com CNN, TensorFlow lê imagens nas cinco pastas de categorias
e utiliza uma saída Softmax com cinco probabilidades.
APLICAÇÃO: aplicar o conceito à classificação de rodovia, interseção,
estacionamento, zona escolar e obra. Compare os resultados por classe e
lembre que o dataset demonstrativo NÃO valida generalização em vias reais.
EXECUÇÃO: python exemplos/30_cosine_decay_grafico.py
DADOS: conjunto sintético demonstrativo integrado; não é um benchmark real.
"""
from pathlib import Path
import os
ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
DATA = Path(os.environ.get("TRAFFIC_DATA_DIR", ROOT / "data" / "traffic_scenes"))
OUT = ROOT / "resultados" / "30_cosine_decay_grafico"
OUT.mkdir(parents=True, exist_ok=True)
CLASSES = ("highway", "intersection", "parking", "school_zone", "construction")

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
sch=tf.keras.optimizers.schedules.CosineDecayRestarts(
    initial_learning_rate=.001,first_decay_steps=5,t_mul=2.0,m_mul=.8)
e=np.arange(30);values=[float(sch(i)) for i in e]
plt.plot(e+1,values,marker='.');plt.xlabel('Época');plt.ylabel('LR')
plt.tight_layout();plt.savefig(OUT/'warm_restarts.png');plt.close()
print('Reinícios elevam LR periodicamente; não garantem escapar de mínimos locais.')
