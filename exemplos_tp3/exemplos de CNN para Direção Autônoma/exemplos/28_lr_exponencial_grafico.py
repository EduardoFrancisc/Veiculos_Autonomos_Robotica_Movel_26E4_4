"""
EXEMPLO 28 — VISUALIZAR DECAY EXPONENCIAL

OBJETIVO: Entender redução multiplicativa por época.
COMO FUNCIONA: Entender redução multiplicativa por época.
O programa utiliza somente as operações necessárias ao seu objetivo.
Nas práticas com CNN, TensorFlow lê imagens nas cinco pastas de categorias
e utiliza uma saída Softmax com cinco probabilidades.
APLICAÇÃO: aplicar o conceito à classificação de rodovia, interseção,
estacionamento, zona escolar e obra. Compare os resultados por classe e
lembre que o dataset demonstrativo NÃO valida generalização em vias reais.
EXECUÇÃO: python exemplos/28_lr_exponencial_grafico.py
DADOS: conjunto sintético demonstrativo integrado; não é um benchmark real.
"""
from pathlib import Path
import os
ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
DATA = Path(os.environ.get("TRAFFIC_DATA_DIR", ROOT / "data" / "traffic_scenes"))
OUT = ROOT / "resultados" / "28_lr_exponencial_grafico"
OUT.mkdir(parents=True, exist_ok=True)
CLASSES = ("highway", "intersection", "parking", "school_zone", "construction")

import numpy as np
import matplotlib.pyplot as plt
e=np.arange(30);lr=.001*(.90**e)
plt.plot(e+1,lr,marker='o');plt.xlabel('Época');plt.ylabel('Learning rate')
plt.grid(alpha=.25);plt.tight_layout();plt.savefig(OUT/'lr_exponencial.png');plt.close()
print('LR inicial:',lr[0],'LR época 30:',lr[-1])
