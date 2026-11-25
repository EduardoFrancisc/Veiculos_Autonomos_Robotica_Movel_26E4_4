"""
EXEMPLO 34 — EXPERIMENTO COMPLETO ITEM A

OBJETIVO: Treinar quatro variantes por até 30 épocas com EarlyStopping.
COMO FUNCIONA: Treinar quatro variantes por até 30 épocas com EarlyStopping.
O programa utiliza somente as operações necessárias ao seu objetivo.
Nas práticas com CNN, TensorFlow lê imagens nas cinco pastas de categorias
e utiliza uma saída Softmax com cinco probabilidades.
APLICAÇÃO: aplicar o conceito à classificação de rodovia, interseção,
estacionamento, zona escolar e obra. Compare os resultados por classe e
lembre que o dataset demonstrativo NÃO valida generalização em vias reais.
EXECUÇÃO: python exemplos/34_ablation_item_a_30epocas.py
DADOS: conjunto sintético demonstrativo integrado; não é um benchmark real.
"""
from pathlib import Path
import os
ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
DATA = Path(os.environ.get("TRAFFIC_DATA_DIR", ROOT / "data" / "traffic_scenes"))
OUT = ROOT / "resultados" / "34_ablation_item_a_30epocas"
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

import time
import pandas as pd
import numpy as np

VARIANTS={
    "baseline":(False,False),
    "dropout_05":(True,False),
    "batchnormalization":(False,True),
    "dropout_e_batchnorm":(True,True),
}

def execute_ablation(epochs=30,plot=True):
    """Treina 4 variantes; seleciona melhor apenas pela validação."""
    rows=[]; histories={}
    for name,(drop,bn) in VARIANTS.items():
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(SEED)
        train,val,test=datasets()
        model=make_cnn(drop,bn)
        stop=tf.keras.callbacks.EarlyStopping(monitor="val_loss",patience=5,
                 min_delta=1e-4,restore_best_weights=True)
        start=time.perf_counter()
        hist=model.fit(train,validation_data=val,epochs=epochs,
                       callbacks=[stop],verbose=2)
        seconds=time.perf_counter()-start
        loss=hist.history["val_loss"];best=int(np.argmin(loss))
        _,test_acc=model.evaluate(test,verbose=0)
        histories[name]=hist.history
        model.save(OUT/f"cnn_{name}.keras")
        rows.append({"variante":name,"val_accuracy_pico":max(hist.history["val_accuracy"]),
            "test_accuracy":float(test_acc),"epoca_convergencia":best+1,
            "gap_treino_val":hist.history["accuracy"][best]-hist.history["val_accuracy"][best],
            "val_loss_min":loss[best],"tempo_s":seconds,"epocas_executadas":len(loss)})
    df=pd.DataFrame(rows)
    df.to_csv(OUT/"tabela_ablation.csv",index=False)
    # Critério é val_loss mínimo (e val_accuracy pico em caso de empate), nunca teste.
    rank=df.sort_values(["val_loss_min","val_accuracy_pico"],ascending=[True,False])
    bestname=str(rank.iloc[0]["variante"])
    (OUT/"melhor_variante.json").write_text(json.dumps({"variante":bestname,
        "dropout":VARIANTS[bestname][0],"batchnorm":VARIANTS[bestname][1]},indent=2),encoding="utf-8")
    if plot:
        import matplotlib.pyplot as plt
        plt.figure(figsize=(9,5))
        for name,h in histories.items():
            plt.plot(range(1,len(h["val_loss"])+1),h["val_loss"],label=name)
        plt.xlabel("Época");plt.ylabel("Loss de validação")
        plt.title("Ablation 2×2: quatro curvas sobrepostas")
        plt.legend();plt.grid(alpha=.25);plt.tight_layout()
        plt.savefig(OUT/"quatro_curvas_val_loss.png",dpi=160);plt.close()
    print("\nTABELA ITEM A (resultados desta execução):")
    print(df.to_string(index=False))
    print(f"\nMelhor validação: {bestname}; gap menor pode indicar menor overfitting, "
          "mas a escolha deve considerar perda, acurácia e estabilidade.")
    return bestname,df

import tensorflow as tf
import json

execute_ablation(epochs=30,plot=True)
