"""
EXEMPLO — Espaço de ação contínuo

OBJETIVO DIDÁTICO
Inspecionar o espaço de ações e verificar a ordem dos controles enviados ao ambiente.

COMO FUNCIONA
Com ContinuousAction, o vetor tem dois valores normalizados: o primeiro representa
aceleração/frenagem e o segundo representa steering. O programa imprime limites e aplica
uma pequena aceleração sem direção.

IMPORTÂNCIA NA DIREÇÃO AUTÔNOMA
A ordem dos controles precisa ser respeitada. Inverter os valores pode fazer o PID de
velocidade comandar o volante e o PID lateral comandar a aceleração.

COMO EXECUTAR
python exemplos/12_espaco_acao_continuous.py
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

env = criar_ambiente(veiculos=0)
obs, info = env.reset(seed=12)
print("Action space:", env.action_space)
print("Formato:", env.action_space.shape)
print("Intervalo:", env.action_space.low, env.action_space.high)
print("Convenção: action[0] = aceleração; action[1] = steering")
for comando in ([0.25, 0.0], [0.0, 0.20], [0.0, 0.0]):
    obs, reward, term, trunc, info = env.step(np.asarray(comando, dtype=np.float32))
    print("Comando enviado:", comando, "| velocidade:", round(env.unwrapped.vehicle.speed,2))
env.close()
