"""
EXEMPLO 09 — COMPARAR HISTOGRAMA ANTES E DEPOIS

OBJETIVO
Visualizar o efeito do balanceamento aplicado apenas ao treino.

COMO FUNCIONA
O programa plota lado a lado a distribuição original do treino e a distribuição após undersampling. A comparação usa os mesmos bins para facilitar a leitura.

IMPORTÂNCIA NA DIREÇÃO AUTÔNOMA
É uma validação visual da etapa de balanceamento. Uma distribuição mais uniforme não garante, sozinha, maior qualidade: a diversidade visual dos exemplos também importa.

COMO EXECUTAR
python exemplos/09_histograma_balanceamento.py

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
import matplotlib.pyplot as plt
X,y=load_arrays(min_rows=100)
tr,va,te=split_indices(y)
idx,target=balance_indices(y[tr])
fig,ax=plt.subplots(1,2,figsize=(10,3),sharey=True)
ax[0].hist(y[tr],bins=18,range=(-1,1),edgecolor="black"); ax[0].set_title("Antes")
ax[1].hist(y[tr][idx],bins=18,range=(-1,1),edgecolor="black"); ax[1].set_title("Depois")
for a in ax: a.set_xlabel("Steering normalizado")
plt.tight_layout(); plt.show()
