"""Pré-verificação do MetaDrive para o pacote Behavioral Cloning.

Execute na pasta VSCode, com o ambiente virtual ativado:
    python verificar_ambiente.py

O teste verifica: importação, intervalo de cenários, câmera RGB, formato da
observação e um passo de simulação. Não treina a CNN.
"""
from __future__ import annotations

import numpy as np
from metadrive import MetaDriveEnv
from metadrive.component.sensors.rgb_camera import RGBCamera

CONFIG = {
    "use_render": False,
    "image_observation": True,
    "norm_pixel": False,
    "stack_size": 1,
    "sensors": {"rgb_camera": (RGBCamera, 160, 96)},
    "vehicle_config": {"image_source": "rgb_camera"},
    "map": "SSS",
    "start_seed": 0,
    "num_scenarios": 2000,
    "horizon": 20,
    "traffic_density": 0.0,
    "log_level": 50,
}

env = MetaDriveEnv(CONFIG)
try:
    obs, info = env.reset(seed=7)
    if not isinstance(obs, dict) or "image" not in obs:
        raise RuntimeError(
            "A observação não contém a chave 'image'. Verifique a configuração do sensor RGB."
        )
    imagem = np.asarray(obs["image"])
    print("MetaDrive importado e ambiente criado.")
    print("Semente 7 aceita no intervalo [0, 2000).")
    print("Chaves da observação:", list(obs.keys()))
    print("Formato da imagem:", imagem.shape, "| dtype:", imagem.dtype)
    if "state" in obs:
        print("Formato do estado:", np.asarray(obs["state"]).shape)
    obs, reward, terminated, truncated, info = env.step(np.asarray([0.0, 0.2], dtype=np.float32))
    print("Um step executado. Recompensa:", round(float(reward), 4))
    print("terminated:", terminated, "truncated:", truncated)
    print("PRÉ-VERIFICAÇÃO CONCLUÍDA.")
finally:
    env.close()
