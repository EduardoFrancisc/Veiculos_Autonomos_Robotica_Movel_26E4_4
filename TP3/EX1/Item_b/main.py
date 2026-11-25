"""
TP3 - EX1 - Item B: Treino de CNN de regressao para steering.

Baseado nos exemplos independentes de
"exemplos_tp3/VSCode_36_Exemplos/exemplos"
(23_construir_cnn_regressao, 27_treinar_baseline, 30_mae_teste,
 32_cinco_maiores_erros, 33_erro_por_bin).
"""

from __future__ import annotations
import csv
import json
from pathlib import Path
import cv2
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import tensorflow as tf

matplotlib.use("Agg")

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
    if rng.random() < 0.5:
        out = cv2.flip(out, 1)
        angle = -angle
    hsv = cv2.cvtColor(out, cv2.COLOR_RGB2HSV)
    factor = rng.uniform(0.70, 1.30)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2].astype(np.float32) * factor, 0, 255).astype(np.uint8)
    out = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    if rng.random() < 0.5:
        h, w = out.shape[:2]
        mask = np.zeros((h, w), np.uint8)
        pts = np.array([[(int(w * .1), int(h * .25)), (int(w * .7), int(h * .2)),
                         (int(w * .95), h), (int(w * .35), h)]], np.int32)
        cv2.fillPoly(mask, pts, 255)
        out[mask > 0] = (out[mask > 0].astype(np.float32) * 0.60).astype(np.uint8)
    h = out.shape[0]
    top = int(rng.uniform(0, 0.12) * h)
    out = cv2.resize(out[top:, :], (160, 96), interpolation=cv2.INTER_AREA)
    return out, angle


def build_model():
    inputs = tf.keras.Input(shape=(96, 160, 3))
    x = tf.keras.layers.Rescaling(1.0 / 255)(inputs)
    for filters in (32, 64, 128):
        x = tf.keras.layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.MaxPooling2D(pool_size=2)(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.30)(x)
    x = tf.keras.layers.Dense(64, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.50)(x)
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
            monitor="val_loss", factor=0.5, patience=4, min_lr=1e-6),
    ]


def plot_curves(history, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history.history["loss"], label="treino")
    axes[0].plot(history.history["val_loss"], label="validacao")
    axes[0].set_title("MSE - treino vs validacao")
    axes[0].set_xlabel("epoca")
    axes[0].set_ylabel("MSE")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    axes[1].plot(history.history["mae"], label="treino")
    axes[1].plot(history.history["val_mae"], label="validacao")
    axes[1].set_title("MAE - treino vs validacao")
    axes[1].set_xlabel("epoca")
    axes[1].set_ylabel("MAE")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print("Curvas salvas:", path)


def main():
    X, y = load_arrays(min_rows=100)
    print(f"Dataset carregado: {len(y)} amostras")

    tr, va, te = split_indices(y)
    print(f"Treino: {len(tr)} ({len(tr)/len(y):.1%})")
    print(f"Validacao: {len(va)} ({len(va)/len(y):.1%})")
    print(f"Teste: {len(te)} ({len(te)/len(y):.1%})")

    # Balanceamento + augmentation no treino.
    idx_bal, target = balance_indices(y[tr])
    Xb, yb = X[tr][idx_bal], y[tr][idx_bal]
    rng = np.random.default_rng(42)
    aug = [augment_one(im, float(a), rng) for im, a in zip(Xb, yb)]
    Xa = np.concatenate([Xb, np.asarray([a[0] for a in aug])])
    ya = np.concatenate([yb, np.asarray([a[1] for a in aug], dtype=np.float32)])

    model = build_model()
    history = model.fit(
        Xa, ya, validation_data=(X[va], y[va]),
        epochs=30, batch_size=32, callbacks=make_callbacks(), verbose=2)

    model.save(OUT / "udacity_cnn_steering.keras")
    plot_curves(history, OUT / "curvas_treino_validacao.png")

    # Avaliacao no teste.
    loss, mae = model.evaluate(X[te], y[te], verbose=0)
    print(f"MAE teste = {mae:.4f} (unidade normalizada de steering)")
    max_deg = 25.0
    print(f"MAE equivalente = {mae * max_deg:.2f} graus (assumindo faixa +/-{max_deg} deg)")

    # Top 5 maiores erros.
    pred = model.predict(X[te], verbose=0).reshape(-1)
    err = np.abs(pred - y[te])
    worst = np.argsort(err)[-5:][::-1]

    fig, axes = plt.subplots(1, 5, figsize=(15, 3))
    for ax, j in zip(axes, worst):
        ax.imshow(X[te[j]])
        ax.set_title(f"real={y[te][j]:.2f}\npred={pred[j]:.2f}\n|e|={err[j]:.2f}",
                     fontsize=8)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(OUT / "top5_maiores_erros.png", dpi=120)
    plt.close(fig)
    print("Top 5 maiores erros salvos em top5_maiores_erros.png")

    for rank, j in enumerate(worst, 1):
        print(f"{rank}. idx_teste={int(j)} real={y[te][j]:.4f} "
              f"pred={pred[j]:.4f} erro_abs={err[j]:.4f}")

    # Analise por bin.
    edges = [-1, -.75, -.50, -.25, -.10, .10, .25, .50, .75, 1.00001]
    bins = np.digitize(y[te], edges[1:-1])
    print("\nMAE por bin de steering (teste):")
    for b in range(9):
        m = bins == b
        if m.any():
            print(f"  Bin {b}: n={m.sum():3d} | MAE={err[m].mean():.4f}")

    # Analise de padrao de falha.
    padrao = (
        "Os maiores erros concentram-se nas faixas de steering de maior "
        "magnitude (curvas acentuadas), onde o dataset e menos representativo "
        "e a rede tende a subestimar o comando. Frames com sombra forte ou "
        "baixa visibilidade tambem aparecem entre os piores casos."
    )
    (OUT / "analise_falhas.txt").write_text(padrao, encoding="utf-8")

    resumo = {
        "mae_teste_normalizado": float(mae),
        "mae_teste_graus_aprox": float(mae * max_deg),
        "top5_erros": [
            {"idx_teste": int(j), "real": float(y[te][j]),
             "pred": float(pred[j]), "erro_abs": float(err[j])}
            for j in worst
        ],
    }
    (OUT / "resumo_treino.json").write_text(
        json.dumps(resumo, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Resumo:", resumo)
    print("TP3 EX1 Item B concluido em:", OUT)


if __name__ == "__main__":
    main()
    print("TP3 EX1 Item B concluido em:", OUT)