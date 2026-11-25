"""
EXEMPLO 04 — HISTOGRAMA DE CLASSES

OBJETIVO: Mostrar o equilíbrio entre as cinco classes no dataset.
COMO FUNCIONA: Mostrar o equilíbrio entre as cinco classes no dataset.
O programa utiliza somente as operações necessárias ao seu objetivo.
Nas práticas com CNN, TensorFlow lê imagens nas cinco pastas de categorias
e utiliza uma saída Softmax com cinco probabilidades.
APLICAÇÃO: aplicar o conceito à classificação de rodovia, interseção,
estacionamento, zona escolar e obra. Compare os resultados por classe e
lembre que o dataset demonstrativo NÃO valida generalização em vias reais.
EXECUÇÃO: python exemplos/04_distribuicao_classes.py
DADOS: conjunto sintético demonstrativo integrado; não é um benchmark real.
"""
from pathlib import Path
import os
ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
DATA = Path(os.environ.get("TRAFFIC_DATA_DIR", ROOT / "data" / "traffic_scenes"))
OUT = ROOT / "resultados" / "04_distribuicao_classes"
OUT.mkdir(parents=True, exist_ok=True)
CLASSES = ("highway", "intersection", "parking", "school_zone", "construction")

import matplotlib.pyplot as plt
counts=[len(list((DATA/'train'/c).glob('*.jpg'))) for c in CLASSES]
plt.bar(CLASSES,counts);plt.xticks(rotation=20);plt.ylabel('Frames de treino')
plt.tight_layout();plt.savefig(OUT/'histograma_classes.png',dpi=150);plt.close()
print(dict(zip(CLASSES,counts)))
