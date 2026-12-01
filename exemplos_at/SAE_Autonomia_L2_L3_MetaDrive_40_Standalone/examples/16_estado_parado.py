#!/usr/bin/env python3
from __future__ import annotations

# Este script é autocontido: não importa módulos locais do pacote.
# Dependências externas e instalação estão documentadas no README.md.

"""EXEMPLO 16/40 — Demonstra a permanência e a saída do estado PARADO.

Execução a partir da raiz do pacote:
    python examples/16_estado_parado.py
"""

def atualizar_parado(speed_mps, obstacle_cleared, stopped_steps, dt=0.2):
    if speed_mps < 0.5: stopped_steps += 1
    else: stopped_steps = 0
    can_resume=obstacle_cleared and stopped_steps >= int(2.0/dt)
    return stopped_steps, can_resume
steps=0
for k in range(15):
    steps,resume=atualizar_parado(0.0, obstacle_cleared=(k>=10), stopped_steps=steps)
    print(k,"PARADO", "retomar" if resume else "manter freio")
