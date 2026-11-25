"""
EXEMPLO 17 — Distribuição das ações do perito

OBJETIVO DIDÁTICO
Visualizar o histograma de steering e throttle/brake. Uma distribuição concentrada em ações próximas de zero pode indicar que o dataset contém poucas curvas ou pouca diversidade de manobras.

COMO FUNCIONA
Este arquivo é autônomo: contém as importações e as funções necessárias para
realizar o experimento. Leia os comentários de cada etapa, execute o programa
e observe as imagens, tabelas ou arquivos produzidos.

COMO EXECUTAR
    python exemplos/17_distribuicao_acoes.py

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
from metadrive import MetaDriveEnv
from metadrive.component.sensors.rgb_camera import RGBCamera

def criar_ambiente(mapa="SSSSSS", render=None, horizonte=400):
    """Cria um MetaDrive com câmera RGB e mapa procedural configurável."""
    if render is None:
        import os
        render = os.getenv("METADRIVE_RENDER", "0") == "1"
    config = {
        "use_render": render,
        "image_observation": True,
        "window_size": (160, 96),
        "norm_pixel": False,
        "stack_size": 1,
        "sensors": {"rgb_camera": (RGBCamera, 160, 96)},
        "vehicle_config": {"image_source": "rgb_camera"},
        "map": mapa,
        "traffic_density": 0.05,
        "horizon": horizonte,
        "num_scenarios": 2000,
        "start_seed": 0,
        "log_level": 50,
        "out_of_road_done": True,
        "crash_vehicle_done": False,
        "crash_object_done": False,
    }
    return MetaDriveEnv(config)

def extrair_frame(observacao):
    """Extrai o frame RGB mais recente e o converte para uint8."""
    imagem = np.asarray(observacao["image"])
    if imagem.ndim == 4:          # H x W x C x stack
        imagem = imagem[..., -1]  # último frame da pilha
    if imagem.ndim == 3 and imagem.shape[0] in (1, 3, 4) and imagem.shape[-1] not in (1, 3, 4):
        imagem = np.transpose(imagem, (1, 2, 0))
    if imagem.ndim == 2:
        imagem = np.repeat(imagem[..., None], 3, axis=-1)
    if imagem.shape[-1] == 1:
        imagem = np.repeat(imagem, 3, axis=-1)
    if imagem.dtype != np.uint8:
        if float(np.max(imagem)) <= 1.0:
            imagem = imagem * 255.0
        imagem = np.clip(imagem, 0, 255).astype(np.uint8)
    return imagem[..., :3]

def acao_perito(veiculo):
    """Consulta o PPO expert nativo do MetaDrive e limita a ação ao espaço válido."""
    from metadrive.examples import expert
    acao = np.asarray(expert(veiculo, deterministic=True), dtype=np.float32).reshape(-1)
    return np.clip(acao[:2], -1.0, 1.0)

import matplotlib.pyplot as plt

env = criar_ambiente(mapa="SCSCS")
acoes = []
try:
    obs, info = env.reset(seed=17)
    for _ in range(500):
        acao = acao_perito(env.agent)
        acoes.append(acao)
        obs, reward, terminated, truncated, info = env.step(acao)
        if terminated or truncated:
            obs, info = env.reset(seed=18)
finally:
    env.close()
acoes = np.asarray(acoes)
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].hist(acoes[:, 0], bins=25); axes[0].set_title("Steering")
axes[1].hist(acoes[:, 1], bins=25); axes[1].set_title("Throttle / brake")
for ax in axes: ax.set_xlabel("Ação normalizada"); ax.set_ylabel("Frequência")
fig.tight_layout(); fig.savefig("resultados/histograma_acoes.png", dpi=150)
print("Gráfico salvo em resultados/histograma_acoes.png")
