"""
EXEMPLO 15 — CONSTRUIR CNN DE TRÊS BLOCOS

OBJETIVO: Conhecer a arquitetura base fixa do experimento.
COMO FUNCIONA: Conhecer a arquitetura base fixa do experimento.
O programa utiliza somente as operações necessárias ao seu objetivo.
Nas práticas com CNN, TensorFlow lê imagens nas cinco pastas de categorias
e utiliza uma saída Softmax com cinco probabilidades.
APLICAÇÃO: aplicar o conceito à classificação de rodovia, interseção,
estacionamento, zona escolar e obra. Compare os resultados por classe e
lembre que o dataset demonstrativo NÃO valida generalização em vias reais.
EXECUÇÃO: python exemplos/15_definir_cnn.py
DADOS: conjunto sintético demonstrativo integrado; não é um benchmark real.
"""
from pathlib import Path
import os
ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
DATA = Path(os.environ.get("TRAFFIC_DATA_DIR", ROOT / "data" / "traffic_scenes"))
OUT = ROOT / "resultados" / "15_definir_cnn"
OUT.mkdir(parents=True, exist_ok=True)
CLASSES = ("highway", "intersection", "parking", "school_zone", "construction")

import tensorflow as tf
IMG_SIZE=(96,128)
def make_cnn(dropout=False,batchnorm=False,lr=0.001):
    """Mesma CNN; só Dropout e BatchNorm variam no estudo 2×2."""
    inp=tf.keras.Input(shape=(*IMG_SIZE,3))
    x=tf.keras.layers.Rescaling(1/255)(inp)
    for n in (16,32,48):
        x=tf.keras.layers.Conv2D(n,3,padding="same")(x)
        if batchnorm:
            x=tf.keras.layers.BatchNormalization()(x)
        x=tf.keras.layers.Activation("relu")(x)
        x=tf.keras.layers.MaxPooling2D()(x)
    x=tf.keras.layers.GlobalAveragePooling2D()(x)
    x=tf.keras.layers.Dense(64,activation="relu")(x)
    if dropout:
        x=tf.keras.layers.Dropout(.5)(x)
    pred=tf.keras.layers.Dense(5,activation="softmax")(x)
    model=tf.keras.Model(inp,pred)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
                  loss="sparse_categorical_crossentropy",metrics=["accuracy"])
    return model

model=make_cnn();model.summary();print('Parâmetros:',model.count_params())
