"""
EXEMPLO 08 — BALANCEAR SOMENTE O CONJUNTO DE TREINO

OBJETIVO
Reduzir a predominância de bins frequentes sem alterar validação e teste.

COMO FUNCIONA
O código faz primeiro o split 70/15/15 e depois seleciona, no treino, a mesma quantidade de exemplos de cada bin, usando a faixa menos frequente como limite. A validação e o teste não são modificados.

IMPORTÂNCIA NA DIREÇÃO AUTÔNOMA
O balanceamento evita que a rede seja treinada quase exclusivamente em retas. O undersampling também descarta dados, por isso a quantidade escolhida deve ser registrada.

COMO EXECUTAR
python exemplos/08_balancear_treino.py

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
X,y=load_arrays(min_rows=100)
tr,va,te=split_indices(y)
idx,target=balance_indices(y[tr])
yb=y[tr][idx]
print("Treino original:",len(tr))
print("Treino balanceado:",len(idx),"| amostras por bin:",target)
print("Validação e teste preservados:",len(va),len(te))
np.savez("treino_balanceado_indices.npz",indices=tr[idx])
