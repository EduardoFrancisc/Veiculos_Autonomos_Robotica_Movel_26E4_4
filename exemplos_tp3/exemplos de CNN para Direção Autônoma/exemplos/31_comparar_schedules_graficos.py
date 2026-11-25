"""
EXEMPLO 31 — COMPARAR TRÊS SCHEDULES DE LR

OBJETIVO: Sobrepor curvas conceituais com parâmetros documentados.
COMO FUNCIONA: Sobrepor curvas conceituais com parâmetros documentados.
O programa utiliza somente as operações necessárias ao seu objetivo.
Nas práticas com CNN, TensorFlow lê imagens nas cinco pastas de categorias
e utiliza uma saída Softmax com cinco probabilidades.
APLICAÇÃO: aplicar o conceito à classificação de rodovia, interseção,
estacionamento, zona escolar e obra. Compare os resultados por classe e
lembre que o dataset demonstrativo NÃO valida generalização em vias reais.
EXECUÇÃO: python exemplos/31_comparar_schedules_graficos.py
DADOS: conjunto sintético demonstrativo integrado; não é um benchmark real.
"""
from pathlib import Path
import os
ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
DATA = Path(os.environ.get("TRAFFIC_DATA_DIR", ROOT / "data" / "traffic_scenes"))
OUT = ROOT / "resultados" / "31_comparar_schedules_graficos"
OUT.mkdir(parents=True, exist_ok=True)
CLASSES = ("highway", "intersection", "parking", "school_zone", "construction")

import numpy as np
import matplotlib.pyplot as plt
n=30;ep=np.arange(n);exp_lr=.001*(.9**ep)
plateau=np.array([.001 if i<9 else (.0005 if i<18 else .00025) for i in ep])
cosine=[]
for i in ep:
    start,length,amp=(0,5,.001) if i<5 else ((5,10,.0008) if i<15 else (15,20,.00064))
    cosine.append(amp*.5*(1+np.cos(np.pi*(i-start)/length)))
for name,vals in [('exponencial',exp_lr),('plateau (ilustrativo)',plateau),('warm restarts',cosine)]:
    plt.plot(ep+1,vals,label=name)
plt.xlabel('Época');plt.ylabel('Learning rate');plt.legend();plt.tight_layout()
plt.savefig(OUT/'tres_schedules.png');plt.close()
print('Curvas didáticas; use o experimento completo para os LRs reais.')
