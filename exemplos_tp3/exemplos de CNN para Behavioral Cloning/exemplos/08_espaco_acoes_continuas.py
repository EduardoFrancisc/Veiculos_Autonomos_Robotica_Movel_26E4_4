"""
EXEMPLO 08 — Espaço de ações contínuas

OBJETIVO DIDÁTICO
Interpretar o vetor de controle do MetaDrive. A primeira componente representa steering; a segunda é throttle/brake normalizado: valores positivos aceleram e negativos freiam.

COMO FUNCIONA
Este arquivo é autônomo: contém as importações e as funções necessárias para
realizar o experimento. Leia os comentários de cada etapa, execute o programa
e observe as imagens, tabelas ou arquivos produzidos.

COMO EXECUTAR
    python exemplos/08_espaco_acoes_continuas.py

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

from metadrive import MetaDriveEnv
import numpy as np

env = MetaDriveEnv({"map": "SSS", "start_seed": 0, "num_scenarios": 2000, "log_level": 50})
try:
    print("Espaço:", env.action_space)
    print("Limites inferiores:", env.action_space.low)
    print("Limites superiores:", env.action_space.high)
    for acao in ([0.0, 0.5], [-0.3, 0.4], [0.2, -0.5]):
        print("Ação enviada:", acao, "-> vetor:", np.asarray(acao))
finally:
    env.close()
