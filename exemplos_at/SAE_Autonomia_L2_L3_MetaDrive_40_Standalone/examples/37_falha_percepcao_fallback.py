#!/usr/bin/env python3
from __future__ import annotations

# Este script é autocontido: não importa módulos locais do pacote.
# Dependências externas e instalação estão documentadas no README.md.

"""EXEMPLO 37/40 — Demonstra degradação segura quando o detector perde a faixa.

Execução a partir da raiz do pacote:
    python examples/37_falha_percepcao_fallback.py
"""

def fallback_action(lane_valid, invalid_age, last_steer=0.0):
    if lane_valid: return last_steer, 0.25, "normal"
    if invalid_age <= 3: return last_steer, 0.0, "hold_short"
    return 0.0, -0.35, "degraded_brake"
for age in (0,1,2,3,4,5):
    print(age,fallback_action(False,age))
print("Fallback real exige requisitos de segurança e validação; este é um protótipo didático.")
