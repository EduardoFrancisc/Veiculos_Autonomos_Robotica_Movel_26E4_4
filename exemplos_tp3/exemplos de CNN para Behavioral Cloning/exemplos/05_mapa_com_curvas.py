"""
EXEMPLO 05 — Mapa com curvas

OBJETIVO DIDÁTICO
Comparar um mapa com blocos retos e circulares. A política treinada somente em retas será testada neste tipo de cenário para expor a mudança de distribuição.

COMO FUNCIONA
Este arquivo é autônomo: contém as importações e as funções necessárias para
realizar o experimento. Leia os comentários de cada etapa, execute o programa
e observe as imagens, tabelas ou arquivos produzidos.

COMO EXECUTAR
    python exemplos/05_mapa_com_curvas.py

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

env = criar_ambiente(mapa="SCSCS", render=False)
try:
    obs, info = env.reset(seed=4)
    for _ in range(150):
        obs, reward, terminated, truncated, info = env.step([0.0, 0.25])
        if terminated or truncated:
            break
    print("Mapa com curvas executado.")
    print("Tipos de bloco: S = reta; C = trecho circular/curvo.")
finally:
    env.close()
