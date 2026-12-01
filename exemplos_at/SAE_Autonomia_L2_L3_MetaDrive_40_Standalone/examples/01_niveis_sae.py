#!/usr/bin/env python3
from __future__ import annotations

# Este script é autocontido: não importa módulos locais do pacote.
# Dependências externas e instalação estão documentadas no README.md.

"""EXEMPLO 01/40 — Apresenta os níveis 0–5 e separa assistência de automação.

Execução a partir da raiz do pacote:
    python examples/01_niveis_sae.py
"""

levels = [
    (0, "Sem automação", "Humano executa toda a tarefa dinâmica de condução."),
    (1, "Assistência ao condutor", "Sistema ajuda na direção OU na velocidade."),
    (2, "Automação parcial", "Sistema ajuda na direção E velocidade; humano monitora tudo."),
    (3, "Automação condicional", "Sistema executa a tarefa no ODD; humano é fallback-ready."),
    (4, "Alta automação", "Sistema executa e faz fallback dentro do ODD."),
    (5, "Automação total", "Sistema executa em todas as condições que um humano poderia conduzir."),
]
for level, name, desc in levels:
    print(f"SAE L{level} — {name}: {desc}")
print("Atenção: mudança automática de faixa não determina, sozinha, o nível SAE.")
