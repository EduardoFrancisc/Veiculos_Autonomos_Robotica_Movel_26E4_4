"""
EXEMPLO 01 — INSPECIONAR AMBIENTE PYTHON

OBJETIVO: Identificar dependências e versões antes da aula.
COMO FUNCIONA: Identificar dependências e versões antes da aula.
O programa utiliza somente as operações necessárias ao seu objetivo.
Nas práticas com CNN, TensorFlow lê imagens nas cinco pastas de categorias
e utiliza uma saída Softmax com cinco probabilidades.
APLICAÇÃO: aplicar o conceito à classificação de rodovia, interseção,
estacionamento, zona escolar e obra. Compare os resultados por classe e
lembre que o dataset demonstrativo NÃO valida generalização em vias reais.
EXECUÇÃO: python exemplos/01_inspecao_ambiente.py
DADOS: conjunto sintético demonstrativo integrado; não é um benchmark real.
"""
from pathlib import Path
import os
ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
DATA = Path(os.environ.get("TRAFFIC_DATA_DIR", ROOT / "data" / "traffic_scenes"))
OUT = ROOT / "resultados" / "01_inspecao_ambiente"
OUT.mkdir(parents=True, exist_ok=True)
CLASSES = ("highway", "intersection", "parking", "school_zone", "construction")

import sys,importlib.util
print('Python:',sys.version.split()[0])
for package in ('numpy','matplotlib','PIL','tensorflow','sklearn'):
    spec=importlib.util.find_spec(package)
    print(f'{package}:', 'instalado' if spec else 'ausente')
print('Dataset:',DATA,'existe?',DATA.exists())
