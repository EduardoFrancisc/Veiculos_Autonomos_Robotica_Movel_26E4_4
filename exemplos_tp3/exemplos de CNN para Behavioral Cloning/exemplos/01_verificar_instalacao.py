"""
EXEMPLO 01 — Verificar instalação do MetaDrive

OBJETIVO DIDÁTICO
Confirmar que a biblioteca está acessível, que o ambiente pode ser criado e que a API Gymnasium retorna observações, recompensas e flags de término.

COMO FUNCIONA
Este arquivo é autônomo: contém as importações e as funções necessárias para
realizar o experimento. Leia os comentários de cada etapa, execute o programa
e observe as imagens, tabelas ou arquivos produzidos.

COMO EXECUTAR
    python exemplos/01_verificar_instalacao.py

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

# Cria um ambiente simples, sem câmera, para validar primeiro a instalação.
env = MetaDriveEnv({"map": "SSS", "horizon": 100, "start_seed": 0, "num_scenarios": 2000, "log_level": 50})
try:
    observacao, info = env.reset(seed=7)
    print("Tipo de observação:", type(observacao))
    print("Espaço de ações:", env.action_space)
    for passo in range(10):
        acao = env.action_space.sample()
        observacao, recompensa, terminou, truncou, info = env.step(acao)
        print(passo, "recompensa=", round(float(recompensa), 3),
              "terminou=", terminou, "truncou=", truncou)
        if terminou or truncou:
            break
finally:
    env.close()
