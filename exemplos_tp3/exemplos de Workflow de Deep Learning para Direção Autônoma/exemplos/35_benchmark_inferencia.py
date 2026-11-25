"""
EXEMPLO 35 — MEDIR LATÊNCIA DE INFERÊNCIA

OBJETIVO
Medir o tempo de predição da CNN para batches de tamanhos diferentes.

COMO FUNCIONA
O código treina um modelo curto, realiza uma inferência de aquecimento e mede o tempo de predict para batches 1, 8, 16 e 32. O resultado é apresentado em milissegundos por imagem.

IMPORTÂNCIA NA DIREÇÃO AUTÔNOMA
A latência importa em sistemas embarcados e loops de percepção. A medição depende de hardware, resolução, batch e inicialização; não representa o tempo completo de um veículo autônomo.

COMO EXECUTAR
python exemplos/35_benchmark_inferencia.py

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
def balance_indices(y, seed=42):
    # Undersampling: limita cada faixa à quantidade da faixa menos frequente.
    edges = [-1, -.75, -.50, -.25, -.10, .10, .25, .50, .75, 1.00001]
    bins = np.digitize(y, edges[1:-1])
    groups = [np.where(bins == b)[0] for b in np.unique(bins)]
    target = min(len(g) for g in groups)
    rng = np.random.default_rng(seed)
    chosen = np.concatenate([rng.choice(g, target, replace=False) for g in groups])
    rng.shuffle(chosen)
    return chosen, target
def augment_one(img, steering, rng):
    out = img.copy()
    angle = float(steering)
    # Flip horizontal: a curva muda de lado, portanto o sinal do steering inverte.
    if rng.random() < .5:
        out = cv2.flip(out, 1)
        angle = -angle
    # Brilho: altera o canal V em HSV sem mudar a geometria da pista.
    hsv = cv2.cvtColor(out, cv2.COLOR_RGB2HSV)
    factor = rng.uniform(.70, 1.30)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2].astype(np.float32) * factor, 0, 255).astype(np.uint8)
    out = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    # Sombra poligonal: simula sombra de árvores, prédios ou veículos.
    if rng.random() < .5:
        h, w = out.shape[:2]
        mask = np.zeros((h, w), np.uint8)
        pts = np.array([[(int(w*.1), int(h*.25)), (int(w*.7), int(h*.2)),
                         (int(w*.95), h), (int(w*.35), h)]], np.int32)
        cv2.fillPoly(mask, pts, 255)
        out[mask > 0] = (out[mask > 0].astype(np.float32) * .60).astype(np.uint8)
    # Crop aleatório da parte superior: preserva a região inferior da estrada.
    h = out.shape[0]
    top = int(rng.uniform(0, .12) * h)
    out = cv2.resize(out[top:, :], (160, 96), interpolation=cv2.INTER_AREA)
    return out, angle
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
import time
X,y=load_arrays(min_rows=100);tr,va,te=split_indices(y)
idx,_=balance_indices(y[tr]);Xb,yb=X[tr][idx],y[tr][idx]
rng=np.random.default_rng(35);aug=[augment_one(im,float(a),rng) for im,a in zip(Xb,yb)]
Xa=np.concatenate([Xb,np.asarray([a[0] for a in aug])]);ya=np.concatenate([yb,np.asarray([a[1] for a in aug],np.float32)])
model=build_model();model.fit(Xa,ya,validation_data=(X[va],y[va]),epochs=5,batch_size=32,callbacks=make_callbacks(),verbose=0)
model.predict(X[te[:1]],verbose=0)
for n in [1,8,16,32]:
    batch=X[te[:n]]
    t=time.perf_counter();model.predict(batch,verbose=0);ms=(time.perf_counter()-t)*1000
    print(f"batch={len(batch):2d}: {ms:.2f} ms total | {ms/len(batch):.2f} ms/frame")
