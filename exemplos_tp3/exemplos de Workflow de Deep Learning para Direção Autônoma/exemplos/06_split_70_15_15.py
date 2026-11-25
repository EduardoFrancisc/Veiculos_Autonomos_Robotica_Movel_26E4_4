"""
EXEMPLO 06 — SEPARAR TREINO, VALIDAÇÃO E TESTE

OBJETIVO
Aplicar split estratificado nas proporções 70/15/15.

COMO FUNCIONA
O steering é discretizado em bins temporários. O train_test_split cria primeiro 70% para treino e 30% temporários; depois divide os 30% igualmente entre validação e teste, mantendo os bins proporcionais.

IMPORTÂNCIA NA DIREÇÃO AUTÔNOMA
O treino ajusta os pesos, a validação acompanha o aprendizado e o teste fica reservado para a avaliação final. Em vídeos, prefira separar viagens ou episódios inteiros para reduzir vazamento temporal.

COMO EXECUTAR
python exemplos/06_split_70_15_15.py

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
X,y=load_arrays(min_rows=100)
train,val,test=split_indices(y)
print(f"Treino: {len(train)} ({len(train)/len(y):.1%})")
print(f"Validação: {len(val)} ({len(val)/len(y):.1%})")
print(f"Teste: {len(test)} ({len(test)/len(y):.1%})")
np.savez("split_indices.npz",train=train,val=val,test=test)
print("Índices salvos em split_indices.npz")
