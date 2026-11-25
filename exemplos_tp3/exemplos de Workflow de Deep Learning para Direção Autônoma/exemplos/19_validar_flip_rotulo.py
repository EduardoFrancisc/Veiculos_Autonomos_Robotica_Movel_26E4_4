"""
EXEMPLO 19 — VALIDAR MATEMATICAMENTE O FLIP E O RÓTULO

OBJETIVO
Testar se a transformação horizontal e a inversão do steering são coerentes.

COMO FUNCIONA
O programa força o flip em uma imagem, calcula o rótulo esperado como -steering e verifica os dois resultados com assert. Isso transforma uma regra conceitual em uma validação executável.

IMPORTÂNCIA NA DIREÇÃO AUTÔNOMA
Um augmentation só é correto se a imagem transformada e o rótulo transformado continuarem descrevendo a mesma situação de condução.

COMO EXECUTAR
python exemplos/19_validar_flip_rotulo.py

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
X,y=load_arrays(min_rows=20,limit=20)

# Este gerador controlado força flip, brilho neutro, sem sombra e sem crop adicional.
class FlipOnly:
    def __init__(self): self.random_values=iter([0.0, 1.0])
    def random(self): return next(self.random_values)
    def uniform(self, low, high): return 1.0 if low == .70 else 0.0

for i in range(min(8,len(y))):
    transformed,new_angle=augment_one(X[i],float(y[i]),FlipOnly())
    expected=-float(y[i])
    assert np.isclose(new_angle,expected), "O steering não foi invertido."
    assert transformed.shape==X[i].shape, "A imagem transformada tem dimensão inesperada."
    print(f"Frame {i}: steering {y[i]:.3f} -> {new_angle:.3f} | regra do flip OK")
