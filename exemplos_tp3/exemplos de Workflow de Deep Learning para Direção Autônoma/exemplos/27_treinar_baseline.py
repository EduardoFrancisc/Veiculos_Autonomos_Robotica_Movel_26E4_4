"""
EXEMPLO 27 — TREINAR UMA CNN BASELINE

OBJETIVO
Treinar uma primeira CNN sem balanceamento e sem augmentation.

COMO FUNCIONA
O código carrega o dataset, separa treino/validação/teste, constrói a CNN e treina com MSE, MAE e callbacks. Essa baseline serve de referência para comparar as etapas posteriores.

IMPORTÂNCIA NA DIREÇÃO AUTÔNOMA
A baseline permite medir o efeito do balanceamento e do augmentation, desde que split, arquitetura e parâmetros sejam mantidos constantes.

COMO EXECUTAR
python exemplos/27_treinar_baseline.py

DADOS UTILIZADOS
O programa lê frames e comandos de direção do dataset Udacity Self-Driving Car
Simulator. O steering é mantido na unidade original do CSV (comando normalizado),
não convertido artificialmente para graus. Se o dataset completo não estiver
presente, execute primeiro download_udacity_dataset.py.
"""

import os, csv
from pathlib import Path
import numpy as np
import cv2

ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd() if "__file__" in globals() else Path.cwd()
DATA = Path(os.environ.get("UDACITY_DATA_DIR", str(ROOT / "data" / "udacity")))
if not (DATA / "driving_log.csv").exists():
    DATA = ROOT / "data" / "udacity_sample"
CSV_PATH = DATA / "driving_log.csv"

def read_records():
    with open(CSV_PATH, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))

def image_path(row):
    p = Path(row["center"])
    if not p.is_absolute():
        p = DATA / p
    if not p.exists():
        p = DATA / "IMG" / Path(row["center"]).name
    return p

def read_rgb(row):
    img = cv2.imread(str(image_path(row)))
    if img is None:
        return None
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

def preprocess(img):
    # Remove uma faixa superior e a parte inferior do capô; mantém a região da pista.
    h = img.shape[0]
    crop = img[int(h * 0.12):int(h * 0.92), :]
    return cv2.resize(crop, (160, 96), interpolation=cv2.INTER_AREA)

def load_arrays(min_rows=100, limit=None):
    X, y = [], []
    for row in read_records():
        img = read_rgb(row)
        if img is None:
            continue
        X.append(preprocess(img))
        y.append(float(row["steering"]))
        if limit and len(y) >= limit:
            break
    if len(y) < min_rows:
        raise SystemExit(
            f"Há somente {len(y)} imagens disponíveis. "
            "Execute: python download_udacity_dataset.py --limit 2500"
        )
    return np.asarray(X, dtype=np.uint8), np.asarray(y, dtype=np.float32)
from sklearn.model_selection import train_test_split

def split_indices(y, seed=42):
    # Bins temporários permitem estratificar uma variável contínua.
    edges = [-1, -.75, -.50, -.25, -.10, .10, .25, .50, .75, 1.00001]
    strata = np.digitize(y, edges[1:-1])
    idx = np.arange(len(y))
    train, temp = train_test_split(idx, test_size=.30, random_state=seed, stratify=strata)
    val, test = train_test_split(temp, test_size=.50, random_state=seed, stratify=strata[temp])
    return train, val, test
import tensorflow as tf

def build_model():
    inputs = tf.keras.Input(shape=(96, 160, 3))
    x = tf.keras.layers.Rescaling(1./255)(inputs)
    for filters in (32, 64, 128):
        x = tf.keras.layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.MaxPooling2D(pool_size=2)(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dropout(.30)(x)
    x = tf.keras.layers.Dense(64, activation="relu")(x)
    x = tf.keras.layers.Dropout(.50)(x)
    outputs = tf.keras.layers.Dense(1, activation="linear")(x)
    model = tf.keras.Model(inputs, outputs)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss="mse", metrics=["mae"])
    return model

def make_callbacks():
    return [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=10, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=.5, patience=4, min_lr=1e-6)
    ]
import matplotlib.pyplot as plt
X,y=load_arrays(min_rows=100)
tr,va,te=split_indices(y)
model=build_model()
history=model.fit(X[tr],y[tr],validation_data=(X[va],y[va]),
                  epochs=20,batch_size=32,callbacks=make_callbacks(),verbose=2)
model.save("udacity_baseline.keras")
plt.plot(history.history["loss"],label="treino")
plt.plot(history.history["val_loss"],label="validação")
plt.xlabel("Época");plt.ylabel("MSE");plt.legend();plt.grid();plt.show()
