"""
EXEMPLO 36 — PIPELINE COMPLETO DE DIREÇÃO AUTÔNOMA

OBJETIVO
Integrar leitura do Udacity, split, balanceamento, augmentation, CNN e avaliação.

COMO FUNCIONA
O programa executa o fluxo completo: carrega frames e rótulos, separa 70/15/15, balanceia apenas o treino, aplica augmentation, treina a CNN com callbacks, plota as curvas, calcula MAE no teste e exibe os cinco maiores erros.

IMPORTÂNCIA NA DIREÇÃO AUTÔNOMA
Este é o exemplo integrador. Ele reúne os requisitos centrais do exercício e deixa claro que o dataset de teste não recebe augmentation nem participa do ajuste dos pesos.

COMO EXECUTAR
python exemplos/36_pipeline_completo.py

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
import matplotlib.pyplot as plt
X,y=load_arrays(min_rows=100)
tr,va,te=split_indices(y)
idx,target=balance_indices(y[tr])
Xb,yb=X[tr][idx],y[tr][idx]
rng=np.random.default_rng(36)
aug=[augment_one(im,float(a),rng) for im,a in zip(Xb,yb)]
Xa=np.concatenate([Xb,np.asarray([a[0] for a in aug])])
ya=np.concatenate([yb,np.asarray([a[1] for a in aug],np.float32)])
print("Split:",len(tr),len(va),len(te),"| treino balanceado:",len(Xb),"| após augmentation:",len(Xa))
model=build_model()
history=model.fit(Xa,ya,validation_data=(X[va],y[va]),epochs=30,batch_size=32,
                  callbacks=make_callbacks(),verbose=2)
loss,mae=model.evaluate(X[te],y[te],verbose=0)
print(f"MAE de teste: {mae:.4f} unidade normalizada de steering")
model.save("modelo_udacity_final.keras")
fig,ax=plt.subplots(1,2,figsize=(10,3))
ax[0].plot(history.history["loss"],label="treino");ax[0].plot(history.history["val_loss"],label="validação");ax[0].set_title("MSE")
ax[1].plot(history.history["mae"],label="treino");ax[1].plot(history.history["val_mae"],label="validação");ax[1].set_title("MAE")
for a in ax:a.legend();a.set_xlabel("Época");a.grid(alpha=.2)
plt.tight_layout();plt.show()
pred=model.predict(X[te],verbose=0).reshape(-1);err=np.abs(pred-y[te]);worst=np.argsort(err)[-5:][::-1]
for j in worst:print(f"real={y[te[j]]:.3f} | previsto={pred[j]:.3f} | erro={err[j]:.3f}")
