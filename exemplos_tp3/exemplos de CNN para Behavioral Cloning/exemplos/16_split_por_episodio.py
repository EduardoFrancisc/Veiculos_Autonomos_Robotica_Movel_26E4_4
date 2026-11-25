"""
EXEMPLO 16 — Separar treino e validação por episódio

OBJETIVO DIDÁTICO
Evitar vazamento temporal. Frames vizinhos do mesmo episódio são muito parecidos; separar episódios inteiros produz uma validação mais honesta do que sortear frames aleatoriamente.

COMO FUNCIONA
Este arquivo é autônomo: contém as importações e as funções necessárias para
realizar o experimento. Leia os comentários de cada etapa, execute o programa
e observe as imagens, tabelas ou arquivos produzidos.

COMO EXECUTAR
    python exemplos/16_split_por_episodio.py

REQUISITOS
Consulte requirements.txt e o README da pasta VSCode. Os exemplos que usam
MetaDrive precisam que o simulador esteja instalado e que seus assets tenham
sido baixados pelo comando `python -m metadrive.pull_asset`.

OBSERVAÇÃO
O ambiente é simulado. Os resultados são didáticos e não demonstram segurança
para condução de veículos reais.
"""

from pathlib import Path
Path("resultados").mkdir(parents=True, exist_ok=True)

import numpy as np

# Exemplo de 10 episódios com 200 frames cada.
episode_ids = np.repeat(np.arange(10), 200)
episodes = np.unique(episode_ids)
rng = np.random.default_rng(42)
rng.shuffle(episodes)
val_episodes = episodes[:2]
mask_val = np.isin(episode_ids, val_episodes)
print("Episódios de validação:", val_episodes)
print("Amostras treino:", int((~mask_val).sum()))
print("Amostras validação:", int(mask_val.sum()))
assert set(episode_ids[~mask_val]).isdisjoint(set(episode_ids[mask_val]))
