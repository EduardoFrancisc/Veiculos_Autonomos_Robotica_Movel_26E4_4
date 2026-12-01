#!/usr/bin/env python3
from __future__ import annotations

# Este script é autocontido: não importa módulos locais do pacote.
# Dependências externas e instalação estão documentadas no README.md.

"""EXEMPLO 21/40 — Verifica importação e versão do MetaDrive.

Execução a partir da raiz do pacote:
    python examples/21_verificar_metadrive.py
"""

try:
    import metadrive
    from metadrive import MetaDriveEnv
    print("MetaDrive importado:",getattr(metadrive,"__version__","versão não exposta"))
    print("MetaDriveEnv:",MetaDriveEnv)
except Exception as exc:
    print("Falha de importação:",repr(exc))
    print("Use Python 3.11 para MetaDrive 0.4.3.")
