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
"""Exemplo 05 — Ruído gaussiano de medição com sigma=0.05 m."""
import numpy as np
rng = np.random.default_rng(10)
ideal = np.full(360, 5.0)
noise = rng.normal(0.0, 0.05, size=360)
measured = ideal + noise
print("Sigma configurado: 0.05 m")
print("Desvio-padrão observado:", round(float(np.std(measured-ideal)), 4), "m")
