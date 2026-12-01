# -*- coding: utf-8 -*-
"""
Exemplo didático autocontido de LiDAR 2D / ICP / EKF-SLAM.
Este arquivo não importa common.py, slam_lab ou qualquer módulo local do pacote.
Dependências externas: NumPy e, conforme o exemplo, Matplotlib/SciPy.
"""
from pathlib import Path

# Se o script estiver em examples/, salva em results/ na raiz do pacote.
# Se for copiado para outra pasta, cria results/ ao lado do próprio script.
_THIS_DIR = Path(__file__).resolve().parent
ROOT = _THIS_DIR.parent if _THIS_DIR.name.lower() == "examples" else _THIS_DIR
OUT = ROOT / "results"
OUT.mkdir(parents=True, exist_ok=True)


# ===== EXECUÇÃO DO EXEMPLO =====
"""Exemplo 01 — Ambiente, bibliotecas e unidades."""
import numpy as np
import matplotlib
print("Python e bibliotecas essenciais do laboratório")
print("NumPy:", np.__version__)
print("Matplotlib:", matplotlib.__version__)
print("Pasta do projeto:", ROOT)
print("Unidades: distância em metros; ângulo em radianos; tempo em segundos.")
