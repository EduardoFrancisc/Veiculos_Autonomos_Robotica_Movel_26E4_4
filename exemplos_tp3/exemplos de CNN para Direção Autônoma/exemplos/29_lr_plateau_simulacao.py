"""
EXEMPLO 29 — ENTENDER REDUCELRONPLATEAU

OBJETIVO: Simular a reação de LR à estagnação na validação.
COMO FUNCIONA: Simular a reação de LR à estagnação na validação.
O programa utiliza somente as operações necessárias ao seu objetivo.
Nas práticas com CNN, TensorFlow lê imagens nas cinco pastas de categorias
e utiliza uma saída Softmax com cinco probabilidades.
APLICAÇÃO: aplicar o conceito à classificação de rodovia, interseção,
estacionamento, zona escolar e obra. Compare os resultados por classe e
lembre que o dataset demonstrativo NÃO valida generalização em vias reais.
EXECUÇÃO: python exemplos/29_lr_plateau_simulacao.py
DADOS: conjunto sintético demonstrativo integrado; não é um benchmark real.
"""
from pathlib import Path
import os
ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
DATA = Path(os.environ.get("TRAFFIC_DATA_DIR", ROOT / "data" / "traffic_scenes"))
OUT = ROOT / "resultados" / "29_lr_plateau_simulacao"
OUT.mkdir(parents=True, exist_ok=True)
CLASSES = ("highway", "intersection", "parking", "school_zone", "construction")

import numpy as np
loss=[1.2,.95,.8,.79,.79,.80,.78,.78,.78,.79,.74,.74]
lr=.001;patience=3;wait=0;best=float('inf')
for epoch,v in enumerate(loss,1):
    if v<best-1e-4:best=v;wait=0
    else:
        wait+=1
        if wait>=patience:lr=max(1e-6,lr*.5);wait=0
    print(f'época={epoch:02d} val_loss={v:.3f} lr={lr:.6f}')
print('Simulação didática; no experimento completo é usado o callback real.')
