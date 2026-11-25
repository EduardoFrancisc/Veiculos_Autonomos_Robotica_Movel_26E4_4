"""
TP3 - EX2 - Item A: Ablation de regularizacao em CNN de classificacao de cenas.

Baseado no exemplo 34_ablation_item_a_30epocas.py de
"exemplos_tp3/exemplos de CNN para Direcao Autonoma".
"""

from pathlib import Path
import os
import json
import time
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import tensorflow as tf

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "traffic_scenes"
OUT = ROOT / "resultados" / "main"
OUT.mkdir(parents=True, exist_ok=True)
CLASSES = ("highway", "intersection", "parking", "school_zone", "construction")

IMG_SIZE = (96, 128)
SEED = 42


def datasets(batch=16):
    def load(split, shuffle):
        return tf.keras.utils.image_dataset_from_directory(
            DATA / split, class_names=list(CLASSES), image_size=IMG_SIZE,
            label_mode="int", batch_size=batch, shuffle=shuffle,
            seed=SEED if shuffle else None).prefetch(tf.data.AUTOTUNE)
    return load("train", True), load("val", False), load("test", False)


def make_cnn(dropout=False, batchnorm=False, lr=0.001):
    inp = tf.keras.Input(shape=(*IMG_SIZE, 3))
    x = tf.keras.layers.Rescaling(1 / 255)(inp)
    for n in (16, 32, 48):
        x = tf.keras.layers.Conv2D(n, 3, padding="same")(x)
        if batchnorm:
            x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Activation("relu")(x)
        x = tf.keras.layers.MaxPooling2D()(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(64, activation="relu")(x)
    if dropout:
        x = tf.keras.layers.Dropout(0.5)(x)
    pred = tf.keras.layers.Dense(5, activation="softmax")(x)
    model = tf.keras.Model(inp, pred)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


VARIANTS = {
    "baseline": (False, False),
    "dropout_05": (True, False),
    "batchnormalization": (False, True),
    "dropout_e_batchnorm": (True, True),
}


def execute_ablation(epochs=30, plot=True):
    rows = []
    histories = {}
    for name, (drop, bn) in VARIANTS.items():
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(SEED)
        train, val, test = datasets()
        model = make_cnn(drop, bn)
        stop = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=10,
                 min_delta=1e-4, restore_best_weights=True)
        start = time.perf_counter()
        hist = model.fit(train, validation_data=val, epochs=epochs,
                         callbacks=[stop], verbose=2)
        seconds = time.perf_counter() - start
        loss = hist.history["val_loss"]
        best = int(np.argmin(loss))
        _, test_acc = model.evaluate(test, verbose=0)
        histories[name] = hist.history
        model.save(OUT / f"cnn_{name}.keras")
        rows.append({"variante": name,
                     "val_accuracy_pico": max(hist.history["val_accuracy"]),
                     "test_accuracy": float(test_acc),
                     "epoca_convergencia": best + 1,
                     "gap_treino_val": hist.history["accuracy"][best] -
                                      hist.history["val_accuracy"][best],
                     "val_loss_min": loss[best],
                     "tempo_s": seconds,
                     "epocas_executadas": len(loss)})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "tabela_ablation.csv", index=False)
    rank = df.sort_values(["val_loss_min", "val_accuracy_pico"],
                          ascending=[True, False])
    bestname = str(rank.iloc[0]["variante"])
    (OUT / "melhor_variante.json").write_text(
        json.dumps({"variante": bestname,
                    "dropout": VARIANTS[bestname][0],
                    "batchnorm": VARIANTS[bestname][1]}, indent=2),
        encoding="utf-8")
    if plot:
        plt.figure(figsize=(9, 5))
        for name, h in histories.items():
            plt.plot(range(1, len(h["val_loss"]) + 1), h["val_loss"], label=name)
        plt.xlabel("Epoca")
        plt.ylabel("Loss de validacao")
        plt.title("Ablation: quatro curvas sobrepostas")
        plt.legend()
        plt.grid(alpha=0.25)
        plt.tight_layout()
        plt.savefig(OUT / "quatro_curvas_val_loss.png", dpi=160)
        plt.close()
    print("\nTABELA ITEM A (resultados desta execucao):")
    print(df.to_string(index=False))
    print(f"\nMelhor validacao: {bestname}")
    print("Comentario: a combinacao com melhor generalizacao e a de menor "
          "val_loss e gap treino-validacao, considerando estabilidade.")
    return bestname, df


if __name__ == "__main__":
    execute_ablation(epochs=30, plot=True)
    print("TP3 EX2 Item A concluido em:", OUT)