"""
TP3 - EX1 - Item A: Pipeline de preparacao de dataset para direcao autonoma.

Baseado nos exemplos independentes de
"exemplos_tp3/VSCode_36_Exemplos/exemplos"
(06_split_70_15_15, 08_balancear_treino, 13 a 18 augmentation).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "udacity"
OUT = ROOT / "resultados" / "main"
OUT.mkdir(parents=True, exist_ok=True)


def read_records():
    csv_path = DATA / "driving_log.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset ausente: {csv_path}")
    with open(csv_path, newline="", encoding="utf-8") as f:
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
    # Remove faixa superior e parte inferior do capo; mantem regiao da pista.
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
        raise SystemExit(f"Somente {len(y)} imagens disponiveis.")
    return np.asarray(X, dtype=np.uint8), np.asarray(y, dtype=np.float32)


def split_indices(y, seed=42):
    from sklearn.model_selection import train_test_split
    edges = [-1, -.75, -.50, -.25, -.10, .10, .25, .50, .75, 1.00001]
    strata = np.digitize(y, edges[1:-1])
    idx = np.arange(len(y))
    train, temp = train_test_split(idx, test_size=0.30, random_state=seed,
                                  stratify=strata)
    val, test = train_test_split(temp, test_size=0.50, random_state=seed,
                                 stratify=strata[temp])
    return train, val, test


def balance_indices(y, seed=42):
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
    # Flip horizontal: inverte o sinal do steering.
    if rng.random() < 0.5:
        out = cv2.flip(out, 1)
        angle = -angle
    # Brilho aleatorio no canal V (HSV).
    hsv = cv2.cvtColor(out, cv2.COLOR_RGB2HSV)
    factor = rng.uniform(0.70, 1.30)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2].astype(np.float32) * factor, 0, 255).astype(np.uint8)
    out = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    # Sombra sintetica poligonal.
    if rng.random() < 0.5:
        h, w = out.shape[:2]
        mask = np.zeros((h, w), np.uint8)
        pts = np.array([[(int(w * .1), int(h * .25)), (int(w * .7), int(h * .2)),
                         (int(w * .95), h), (int(w * .35), h)]], np.int32)
        cv2.fillPoly(mask, pts, 255)
        out[mask > 0] = (out[mask > 0].astype(np.float32) * 0.60).astype(np.uint8)
    # Crop aleatorio da regiao superior, preservando a estrada inferior.
    h = out.shape[0]
    top = int(rng.uniform(0, 0.12) * h)
    out = cv2.resize(out[top:, :], (160, 96), interpolation=cv2.INTER_AREA)
    return out, angle


def plot_histograms(y_before, y_after, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(y_before, bins=30, color="steelblue", edgecolor="black")
    axes[0].set_title("Steering - antes do balanceamento")
    axes[0].set_xlabel("steering")
    axes[0].set_ylabel("contagem")
    axes[1].hist(y_after, bins=30, color="seagreen", edgecolor="black")
    axes[1].set_title("Steering - apos balanceamento (treino)")
    axes[1].set_xlabel("steering")
    axes[1].set_ylabel("contagem")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print("Histograma salvo:", path)


def plot_grid(X, y, path, n=24):
    rng = np.random.default_rng(42)
    fig, axes = plt.subplots(4, 6, figsize=(15, 8))
    indices = rng.choice(len(X), size=min(n, len(X)), replace=False)
    for ax, idx in zip(axes.flat, indices):
        out, new_angle = augment_one(X[idx], float(y[idx]), rng)
        ax.imshow(out)
        ax.set_title(f"{new_angle:.2f}", fontsize=8)
        ax.axis("off")
    plt.suptitle("Grid 4x6 - amostras aumentadas (Udacity)")
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close(fig)
    print("Grid salvo:", path)


def main():
    X, y = load_arrays(min_rows=100)
    print(f"Dataset carregado: {len(y)} amostras")

    train, val, test = split_indices(y)
    print(f"Treino: {len(train)} ({len(train)/len(y):.1%})")
    print(f"Validacao: {len(val)} ({len(val)/len(y):.1%})")
    print(f"Teste: {len(test)} ({len(test)/len(y):.1%})")

    # Balanceamento somente no treino.
    idx_bal, target = balance_indices(y[train])
    y_train_orig = y[train]
    y_train_bal = y[train][idx_bal]
    print(f"Treino original: {len(train)} | balanceado: {len(idx_bal)} "
          f"| amostras por bin: {target}")
    print(f"Validacao e teste preservados: {len(val)}, {len(test)}")

    np.savez(OUT / "split_indices.npz", train=train, val=val, test=test)
    np.savez(OUT / "treino_balanceado_indices.npz", indices=train[idx_bal])

    # Histogramas antes/depois do balanceamento.
    plot_histograms(y_train_orig, y_train_bal, OUT / "histograma_balanceamento.png")

    # Grid 4x6 com amostras aumentadas.
    plot_grid(X[train], y[train], OUT / "grid_4x6_augmentation.png", n=24)

    # Estatisticas resumidas.
    resumo = {
        "total": int(len(y)),
        "treino": int(len(train)),
        "validacao": int(len(val)),
        "teste": int(len(test)),
        "treino_balanceado": int(len(idx_bal)),
        "amostras_por_bin": int(target),
    }
    (OUT / "resumo_dataset.json").write_text(
        json.dumps(resumo, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Resumo:", resumo)
    print("TP3 EX1 Item A concluido em:", OUT)


if __name__ == "__main__":
    main()
    print("TP3 EX1 Item A concluido em:", OUT)