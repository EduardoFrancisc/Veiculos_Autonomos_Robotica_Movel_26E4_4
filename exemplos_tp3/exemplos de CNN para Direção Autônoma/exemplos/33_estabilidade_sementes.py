"""
EXEMPLO 33 — COMPARAR SEEDS E REPRODUTIBILIDADE

OBJETIVO: Mostrar que a seed influencia inicialização e experimento.
COMO FUNCIONA: Mostrar que a seed influencia inicialização e experimento.
O programa utiliza somente as operações necessárias ao seu objetivo.
Nas práticas com CNN, TensorFlow lê imagens nas cinco pastas de categorias
e utiliza uma saída Softmax com cinco probabilidades.
APLICAÇÃO: aplicar o conceito à classificação de rodovia, interseção,
estacionamento, zona escolar e obra. Compare os resultados por classe e
lembre que o dataset demonstrativo NÃO valida generalização em vias reais.
EXECUÇÃO: python exemplos/33_estabilidade_sementes.py
DADOS: conjunto sintético demonstrativo integrado; não é um benchmark real.
"""
from pathlib import Path
import os
ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
DATA = Path(os.environ.get("TRAFFIC_DATA_DIR", ROOT / "data" / "traffic_scenes"))
OUT = ROOT / "resultados" / "33_estabilidade_sementes"
OUT.mkdir(parents=True, exist_ok=True)
CLASSES = ("highway", "intersection", "parking", "school_zone", "construction")

import numpy as np
for seed in (1,2,3):
    v=np.random.default_rng(seed).normal(size=5)
    print('Seed',seed,'pesos iniciais ilustrativos',np.round(v,3))
print('Para avaliação científica, use múltiplas sementes com o mesmo split.')
