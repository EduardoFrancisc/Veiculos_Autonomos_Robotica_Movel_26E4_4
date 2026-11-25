"""
TP3 - EX2 - Item B: Comparacao de schedulers de learning rate.

Baseado no exemplo 35_schedulers_item_b_30epocas.py de
"exemplos_tp3/exemplos de CNN para Direcao Autonoma".
"""

from pathlib import Path
import os
import json
import time

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf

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


class LRLogger(tf.keras.callbacks.Callback):
    def __init__(self):
        super().__init__()
        self.values = []

    def on_epoch_begin(self, epoch, logs=None):
        self.values.append(float(tf.keras.backend.get_value(
            self.model.optimizer.learning_rate)))


def execute_schedulers(dropout, batchnorm, epochs=30):
    rows = []
    for method in ("exponencial", "plateau", "cosseno_restarts"):
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(SEED)
        train, val, test = datasets()
        if method == "cosseno_restarts":
            schedule = tf.keras.optimizers.schedules.CosineDecayRestarts(
                initial_learning_rate=0.001, first_decay_steps=5 * len(train),
                t_mul=2.0, m_mul=0.8, alpha=1e-4)
            model = make_cnn(dropout, batchnorm, lr=schedule)
            callbacks = []
        else:
            model = make_cnn(dropout, batchnorm)
            if method == "exponencial":
                callbacks = [tf.keras.callbacks.LearningRateScheduler(
                    lambda epoch, lr: 0.001 * (0.90 ** epoch))]
            else:
                callbacks = [tf.keras.callbacks.ReduceLROnPlateau(
                    monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6)]
        logger = LRLogger()
        callbacks.append(logger)
        start = time.perf_counter()
        hist = model.fit(train, validation_data=val, epochs=epochs,
                         callbacks=callbacks, verbose=2)
        seconds = time.perf_counter() - start
        _, test_acc = model.evaluate(test, verbose=0)
        rows.append({"estrategia": method, "tempo_treino_s": seconds,
                     "acuracia_teste_final": float(test_acc),
                     "epocas": epochs})
        ep = np.arange(1, len(logger.values) + 1)
        fig, axs = plt.subplots(1, 2, figsize=(11, 4))
        axs[0].plot(ep, logger.values, marker=".")
        axs[0].set_title("Learning rate")
        axs[1].plot(ep, hist.history["val_loss"], marker=".")
        axs[1].set_title("Loss de validacao")
        for a in axs:
            a.set_xlabel("Epoca")
            a.grid(alpha=0.25)
        fig.suptitle(method)
        fig.tight_layout()
        fig.savefig(OUT / f"lr_e_val_loss_{method}.png", dpi=160)
        plt.close(fig)
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "tabela_schedulers.csv", index=False)
    print("\nTABELA ITEM B:")
    print(result.to_string(index=False))
    # Explicacao dos warm restarts.
    print("\nWarm restarts (Cosine Annealing): a taxa de aprendizado sobe "
          "novamente a cada reinicio, ampliando a exploracao do espaco de "
          "parametros e podendo ajudar a escapar de minimos rasos. Nao "
          "garante escapar de minimos locais nem melhorar acuracia.")
    return result


if __name__ == "__main__":
    source = OUT / "melhor_variante.json"
    if source.exists():
        best = json.loads(source.read_text(encoding="utf-8"))
        print("Selecao do Item A ja existente:", best["variante"])
    else:
        print("Sem resultado previo: usando baseline (False, False).")
        best = {"dropout": False, "batchnorm": False}
    execute_schedulers(bool(best["dropout"]), bool(best["batchnorm"]), epochs=30)
    print("TP3 EX2 Item B concluido em:", OUT)