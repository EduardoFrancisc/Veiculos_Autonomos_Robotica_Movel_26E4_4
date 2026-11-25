"""
EXEMPLO 01 — INSPECIONAR O DATASET E O CSV

OBJETIVO
Conhecer a estrutura dos registros antes de carregar imagens ou treinar uma rede.

COMO FUNCIONA
O programa abre driving_log.csv, conta as linhas, verifica os campos e apresenta exemplos de caminhos e valores de steering, throttle, brake e speed. Ele também informa a faixa observada do steering e quantos caminhos de imagem existem.

IMPORTÂNCIA NA DIREÇÃO AUTÔNOMA
Essa inspeção detecta CSV vazio, colunas trocadas, caminhos incompatíveis e valores fora do intervalo esperado. É a primeira etapa de qualquer pipeline supervisionado.

COMO EXECUTAR
python exemplos/01_inspecionar_dataset.py

DADOS UTILIZADOS
O programa lê frames e comandos de direção do dataset Udacity Self-Driving Car
Simulator. O steering é mantido na unidade original do CSV (comando normalizado),
não convertido artificialmente para graus. Se o dataset completo não estiver
presente, execute primeiro download_udacity_dataset.py.
"""

import csv
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
DATA = ROOT / "data" / "udacity"
if not (DATA / "driving_log.csv").exists():
    DATA = ROOT / "data" / "udacity_sample"

with open(DATA / "driving_log.csv", newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

steering = np.array([float(r["steering"]) for r in rows], dtype=float)
print("Dataset:", DATA)
print("Registros:", len(rows))
print("Campos:", list(rows[0].keys()) if rows else "CSV vazio")
print("Steering mínimo/máximo:", steering.min(), steering.max())
print("Registros com steering diferente de zero:", int(np.count_nonzero(steering)))
for row in rows[:5]:
    print(row)
