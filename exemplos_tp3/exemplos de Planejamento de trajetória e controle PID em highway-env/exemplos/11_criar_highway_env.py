"""
EXEMPLO — Primeiro contato com highway-v0

OBJETIVO DIDÁTICO
Instanciar o ambiente highway-v0, observar o veículo e compreender o ciclo reset-step-
render.

COMO FUNCIONA
O script cria uma rodovia com quatro faixas, um veículo controlado e ações contínuas.
Após reset, envia comandos neutros por alguns passos, captura uma imagem RGB e imprime
informações do ambiente.

IMPORTÂNCIA NA DIREÇÃO AUTÔNOMA
highway-env permite testar controladores sem um veículo físico. A configuração explicita
a dinâmica de simulação, a frequência de decisão e o espaço de ações.

COMO EXECUTAR
python exemplos/11_criar_highway_env.py
"""

import gymnasium as gym
import highway_env
import numpy as np

try:
    gym.register_envs(highway_env)
except Exception:
    pass

def criar_ambiente(veiculos=0, duracao=60, render_mode=None):
    # highway-v0 nasce com ações discretas; ContinuousAction libera aceleração e direção.
    config = {
        "action": {
            "type": "ContinuousAction",
            "acceleration_range": [-5.0, 5.0],
            "steering_range": [-np.pi/3, np.pi/3],
            "longitudinal": True, "lateral": True, "clip": True
        },
        "lanes_count": 4, "vehicles_count": veiculos,
        "controlled_vehicles": 1, "initial_lane_id": 1,
        "duration": duracao, "ego_spacing": 3, "vehicles_density": 1.0,
        "simulation_frequency": 15, "policy_frequency": 5,
        "offroad_terminal": False
    }
    return gym.make("highway-v0", config=config, render_mode=render_mode)

import matplotlib.pyplot as plt

env = criar_ambiente(veiculos=0, render_mode="rgb_array")
obs, info = env.reset(seed=7)
print("Formato da observação:", np.shape(obs))
print("Espaço de ações:", env.action_space)
print("Veículo inicial:", env.unwrapped.vehicle.position, "velocidade:", env.unwrapped.vehicle.speed)

for _ in range(5):
    # [0, 0] significa aceleração neutra e direção neutra.
    obs, reward, terminated, truncated, info = env.step(np.array([0.0, 0.0], dtype=np.float32))

frame = env.render()
plt.figure(figsize=(10,3))
plt.imshow(frame); plt.axis("off"); plt.title("highway-v0: rodovia simulada")
plt.tight_layout(); plt.savefig("resultados_ex11_highway.png", dpi=150); plt.show()
env.close()
