"""
EXEMPLO 09 — Política aleatória

OBJETIVO DIDÁTICO
Estabelecer uma linha de base sem aprendizagem. A política sorteia ações válidas e permite observar por que uma sequência aleatória não representa condução competente.

COMO FUNCIONA
Este arquivo é autônomo: contém as importações e as funções necessárias para
realizar o experimento. Leia os comentários de cada etapa, execute o programa
e observe as imagens, tabelas ou arquivos produzidos.

COMO EXECUTAR
    python exemplos/09_politica_aleatoria.py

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
env = MetaDriveEnv({"map": "SCS", "horizon": 150, "start_seed": 0, "num_scenarios": 2000, "log_level": 50})
try:
    obs, info = env.reset(seed=9)
    passos = 0
    while True:
        acao = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(acao)
        passos += 1
        if terminated or truncated:
            break
    print("Passos executados:", passos)
    print("Chegou ao destino:", info.get("arrive_dest", False))
    print("Saiu da pista:", info.get("out_of_road", False))
finally:
    env.close()
