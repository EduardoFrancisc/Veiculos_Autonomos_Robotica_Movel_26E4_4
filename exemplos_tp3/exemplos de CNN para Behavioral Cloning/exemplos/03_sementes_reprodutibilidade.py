"""
EXEMPLO 03 — Sementes e reprodutibilidade

OBJETIVO DIDÁTICO
Mostrar como a semente controla a geração procedural de cenários e permite comparar políticas em condições equivalentes.

COMO FUNCIONA
Este arquivo é autônomo: contém as importações e as funções necessárias para
realizar o experimento. Leia os comentários de cada etapa, execute o programa
e observe as imagens, tabelas ou arquivos produzidos.

COMO EXECUTAR
    python exemplos/03_sementes_reprodutibilidade.py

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

env = MetaDriveEnv({"map": "SCS", "start_seed": 0, "num_scenarios": 2000, "log_level": 50})
try:
    for seed in [10, 10, 11]:
        obs, info = env.reset(seed=seed)
        print("seed solicitada:", seed,
              "| seed efetiva:", info.get("env_seed", "verifique info"),
              "| mapa:", env.current_map)
finally:
    env.close()
