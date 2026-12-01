#!/usr/bin/env python3
from __future__ import annotations

# Este script é autocontido: não importa módulos locais do pacote.
# Dependências externas e instalação estão documentadas no README.md.

"""EXEMPLO 15/40 — Demonstra critério de frenagem por distância e TTC.

Execução a partir da raiz do pacote:
    python examples/15_frenagem_emergencia.py
"""

def risco_frontal(distance_m, ego_speed, lead_speed):
    closing=ego_speed-lead_speed
    ttc=distance_m/closing if closing>0.1 else float("inf")
    emergency=(distance_m<8.0) or (ttc<1.1 and distance_m<22.0)
    return ttc, emergency
for case in [(30,25,20),(15,25,5),(6,10,0),(40,20,22)]:
    ttc, emergency=risco_frontal(*case)
    print(case,"TTC=",round(ttc,2),"FREAR_EMERGENCIA=",emergency)
