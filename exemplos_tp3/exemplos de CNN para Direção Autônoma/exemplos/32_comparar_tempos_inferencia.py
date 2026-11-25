"""
EXEMPLO 32 — MEDIR LATÊNCIA DE INFERÊNCIA

OBJETIVO: Comparar lotes individuais e batches na mesma CNN.
COMO FUNCIONA: Comparar lotes individuais e batches na mesma CNN.
O programa utiliza somente as operações necessárias ao seu objetivo.
Nas práticas com CNN, TensorFlow lê imagens nas cinco pastas de categorias
e utiliza uma saída Softmax com cinco probabilidades.
APLICAÇÃO: aplicar o conceito à classificação de rodovia, interseção,
estacionamento, zona escolar e obra. Compare os resultados por classe e
lembre que o dataset demonstrativo NÃO valida generalização em vias reais.
EXECUÇÃO: python exemplos/32_comparar_tempos_inferencia.py
DADOS: conjunto sintético demonstrativo integrado; não é um benchmark real.
"""
from pathlib import Path
import os
ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
DATA = Path(os.environ.get("TRAFFIC_DATA_DIR", ROOT / "data" / "traffic_scenes"))
OUT = ROOT / "resultados" / "32_comparar_tempos_inferencia"
OUT.mkdir(parents=True, exist_ok=True)
CLASSES = ("highway", "intersection", "parking", "school_zone", "construction")

import tensorflow as tf
IMG_SIZE=(96,128)
SEED=42

def datasets(batch=16):
    """Carrega partições explícitas; sem vazamento causado pelo código."""
    def load(split,shuffle):
        return tf.keras.utils.image_dataset_from_directory(
            DATA/split, class_names=list(CLASSES), image_size=IMG_SIZE,
            label_mode="int", batch_size=batch, shuffle=shuffle,
            seed=SEED if shuffle else None).prefetch(tf.data.AUTOTUNE)
    return load("train",True),load("val",False),load("test",False)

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

def quick_train(dropout=False,batchnorm=False,epochs=5,callbacks=None,seed=42):
    """Treinamento curto didático; não substitui 30 épocas da ablação formal."""
    tf.keras.utils.set_random_seed(seed)
    train,val,test=datasets()
    model=make_cnn(dropout,batchnorm)
    history=model.fit(train,validation_data=val,epochs=epochs,
                      callbacks=callbacks or [],verbose=2)
    return model,history,train,val,test

import tensorflow as tf
import time
import numpy as np

model,h,_,_,_=quick_train(epochs=3)
X=np.random.default_rng(42).integers(0,256,(32,96,128,3),dtype=np.uint8)
model.predict(X[:1],verbose=0)
for n in (1,8,32):
    start=time.perf_counter();model.predict(X[:n],verbose=0)
    ms=(time.perf_counter()-start)*1000
    print(f'Batch={n}, total={ms:.1f} ms, por imagem={ms/n:.1f} ms')
