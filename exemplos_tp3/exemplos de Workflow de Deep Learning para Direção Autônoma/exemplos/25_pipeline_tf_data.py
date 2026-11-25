"""
EXEMPLO 25 — CRIAR PIPELINE COM TF.DATA

OBJETIVO
Organizar imagens e rótulos em batches para alimentar a CNN.

COMO FUNCIONA
O Dataset do TensorFlow recebe os arrays, embaralha os exemplos, agrupa em batches e usa prefetch. A camada Rescaling do modelo fará a conversão dos pixels para 0–1.

IMPORTÂNCIA NA DIREÇÃO AUTÔNOMA
tf.data ajuda a manter a GPU alimentada e a organizar a entrada. Em bases maiores, leitura sob demanda evita carregar tudo de uma vez.

COMO EXECUTAR
python exemplos/25_pipeline_tf_data.py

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
import tensorflow as tf
X,y=load_arrays(min_rows=100,limit=500)
ds=tf.data.Dataset.from_tensor_slices((X,y))
ds=ds.shuffle(len(X),seed=25).batch(32).prefetch(tf.data.AUTOTUNE)
for xb,yb in ds.take(1):
    print("Batch de imagens:",xb.shape)
    print("Batch de steering:",yb.shape)
    print("Primeiros rótulos:",yb[:8].numpy())
