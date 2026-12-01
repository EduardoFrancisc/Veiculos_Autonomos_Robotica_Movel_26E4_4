#!/usr/bin/env python3
from __future__ import annotations

# Este script é autocontido: não importa módulos locais do pacote.
# Dependências externas e instalação estão documentadas no README.md.

from pathlib import Path
import math

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)


def wrap_angle(angle: float) -> float:
    """Normaliza um ângulo para [-pi, pi]."""
    return float(math.atan2(math.sin(angle), math.cos(angle)))


def percentile(values, q: float) -> float:
    """Percentil seguro para listas vazias."""
    import numpy as np
    if values is None or len(values) == 0:
        return float("nan")
    return float(np.percentile(np.asarray(values, dtype=float), q))

from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


def make_block_diagram(out_path=None):
    fig, ax = plt.subplots(figsize=(13, 5.5))
    ax.set_xlim(0, 13); ax.set_ylim(0, 6); ax.axis("off")
    boxes = [
        (0.3, 3.4, 2.1, 1.35, "CÂMERA RGB\nMetaDrive", "#DCEAF7"),
        (2.8, 3.4, 2.2, 1.35, "PERCEPÇÃO\nFaixas + YOLO + LK", "#DDF1E8"),
        (5.4, 3.4, 2.0, 1.35, "FUSÃO / ESTADO\nOffset, objetos, fluxo", "#FFF0D8"),
        (7.8, 3.4, 2.0, 1.35, "PLANEJAMENTO\nSpline + decisão", "#FCE3E3"),
        (10.2, 3.4, 2.3, 1.35, "EXECUÇÃO\nPID + ação", "#E9E2F7"),
    ]
    for x,y,w,h,title,color in boxes:
        patch = FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.12,rounding_size=0.12",
                               facecolor=color,edgecolor="#34495E",linewidth=1.4)
        ax.add_patch(patch); ax.text(x+w/2,y+h/2,title,ha="center",va="center",fontsize=10,weight="bold")
    for x1,x2 in [(2.4,2.8),(5.0,5.4),(7.4,7.8),(9.8,10.2)]:
        ax.add_patch(FancyArrowPatch((x1,4.07),(x2,4.07),arrowstyle="-|>",mutation_scale=15,linewidth=1.5,color="#34495E"))
    ax.add_patch(FancyArrowPatch((11.35,3.35),(1.35,3.35),connectionstyle="arc3,rad=-0.28",
                                 arrowstyle="-|>",mutation_scale=15,linewidth=1.3,color="#477B9C"))
    ax.text(6.3,1.55,"Ação [steering, throttle/brake] → nova observação → repetição do ciclo",
            ha="center",va="center",fontsize=11,color="#234")
    ax.text(6.3,0.75,"Medição de latência por módulo: captura | faixas | YOLO | fluxo óptico | spline | PID | step do simulador",
            ha="center",va="center",fontsize=9,color="#555")
    ax.set_title("Arquitetura modular de percepção, planejamento e execução",fontsize=16,pad=18)
    fig.tight_layout()
    out_path = Path(out_path) if out_path else RESULTS / "diagrama_blocos_pipeline.png"
    fig.savefig(out_path,dpi=180,bbox_inches="tight")
    plt.close(fig)
    return out_path


# ============================================================================
# CÓDIGO PRINCIPAL DO EXEMPLO
# ============================================================================

"""EXEMPLO 39/40 — Gera o diagrama de blocos do pipeline para o notebook/relatório.

Execução a partir da raiz do pacote:
    python examples/39_diagrama_blocos.py
"""

print("Diagrama salvo:",make_block_diagram())
