"""
EXEMPLO 07 — VERIFICAR A DISTRIBUIÇÃO APÓS O SPLIT

OBJETIVO
Comparar histogramas de steering nos três subconjuntos.

COMO FUNCIONA
O programa executa o split estratificado e desenha três histogramas com os mesmos limites. Também imprime média, desvio padrão e proporção de cada conjunto.

IMPORTÂNCIA NA DIREÇÃO AUTÔNOMA
A proporção 70/15/15 não basta: é necessário confirmar que as faixas de direção estão representadas. Em gravações sequenciais, a divisão aleatória ainda pode deixar frames vizinhos em conjuntos diferentes.

COMO EXECUTAR
python exemplos/07_verificar_split.py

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
import matplotlib.pyplot as plt
X,y=load_arrays(min_rows=100)
tr,va,te=split_indices(y)
fig,ax=plt.subplots(1,3,figsize=(13,3),sharey=True)
for a,idx,name in zip(ax,[tr,va,te],["Treino 70%","Validação 15%","Teste 15%"]):
    a.hist(y[idx],bins=20,range=(-1,1),edgecolor="black")
    a.set_title(name); a.set_xlabel("Steering normalizado")
for name,idx in [("Treino",tr),("Validação",va),("Teste",te)]:
    print(name,len(idx),"média",round(float(y[idx].mean()),3),"desvio",round(float(y[idx].std()),3))
plt.tight_layout(); plt.show()
