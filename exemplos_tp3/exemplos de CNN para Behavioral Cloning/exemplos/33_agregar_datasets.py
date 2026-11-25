"""
EXEMPLO 33 — Agregar demonstrações originais e correções

OBJETIVO DIDÁTICO
Combinar o conjunto original de retas com as correções consultadas nos estados de erro. A agregação amplia a distribuição de treino com situações que o próprio aluno passou a visitar.

COMO FUNCIONA
Este arquivo é autônomo: contém as importações e as funções necessárias para
realizar o experimento. Leia os comentários de cada etapa, execute o programa
e observe as imagens, tabelas ou arquivos produzidos.

COMO EXECUTAR
    python exemplos/33_agregar_datasets.py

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
from pathlib import Path

base = Path("resultados/demos_retas_2000.npz")
corr = Path("resultados/correcoes_dagger.npz")
if base.exists() and corr.exists():
    d0, d1 = np.load(base), np.load(corr)
    x = np.concatenate([d0["images"], d1["images"]], axis=0)
    y = np.concatenate([d0["actions"], d1["actions"]], axis=0)
    grupos0 = d0["episode_ids"]
    grupos1 = np.full(len(d1["images"]), int(grupos0.max()) + 1, dtype=np.int32)
    grupos = np.concatenate([grupos0, grupos1])
    quantidade_original = len(d0["images"])
    quantidade_correcoes = len(d1["images"])
    print("Agregando arquivos reais gerados nos exemplos anteriores.")
else:
    # Fallback artificial para demonstrar a operação de agregação isoladamente.
    rng = np.random.default_rng(33)
    x0 = rng.integers(0, 256, size=(80, 96, 160, 3), dtype=np.uint8)
    y0 = rng.uniform(-1, 1, size=(80, 2)).astype(np.float32)
    x1 = rng.integers(0, 256, size=(20, 96, 160, 3), dtype=np.uint8)
    y1 = rng.uniform(-1, 1, size=(20, 2)).astype(np.float32)
    x = np.concatenate([x0, x1], axis=0)
    y = np.concatenate([y0, y1], axis=0)
    grupos = np.concatenate([np.repeat(np.arange(4), 20), np.full(20, 4)])
    quantidade_original = len(x0)
    quantidade_correcoes = len(x1)
    print("Arquivos prévios ausentes: usando arrays artificiais para demonstrar a agregação.")
np.savez_compressed("resultados/dataset_agregado_dagger.npz",
                    images=x, actions=y, episode_ids=grupos)
print("Original:", quantidade_original, "| correções:", quantidade_correcoes,
      "| agregado:", len(x))
