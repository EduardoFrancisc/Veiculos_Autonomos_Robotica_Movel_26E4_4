#!/usr/bin/env python3
from __future__ import annotations

# Este script é autocontido: não importa módulos locais do pacote.
# Dependências externas e instalação estão documentadas no README.md.

"""EXEMPLO 02/40 — Identifica DDT, ODD, fallback e MRM.

Execução a partir da raiz do pacote:
    python examples/02_ddt_odd.py
"""

ddt = ["controle lateral", "controle longitudinal", "detecção e resposta a objetos/eventos", "planejamento de manobras"]
odd = {"via": "rodovia dividida", "velocidade_max_mps": 30.0, "clima": "visibilidade adequada", "geografia": "trecho delimitado"}
print("Componentes da DDT:")
for item in ddt: print(" -", item)
print("ODD didático:", odd)
print("Fallback: resposta quando o sistema não pode continuar executando a DDT.")
print("MRM: manobra de risco mínimo; parar é apenas uma estratégia possível neste cenário simples.")
