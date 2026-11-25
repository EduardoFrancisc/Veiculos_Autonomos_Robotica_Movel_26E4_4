"""
EXEMPLO — Medir o desvio lateral em relação ao centro da faixa

OBJETIVO DIDÁTICO
Calcular o desvio lateral do veículo usando as coordenadas locais da faixa no highway-
env.

COMO FUNCIONA
O programa identifica a faixa inicial, obtém a coordenada longitudinal s e a coordenada
lateral retornadas por local_coordinates. O valor lateral representa a distância
assinada em relação ao centro da faixa.

IMPORTÂNCIA NA DIREÇÃO AUTÔNOMA
O erro lateral é a variável medida do PID de manutenção de faixa. O sinal indica de que
lado do centro o veículo está.

COMO EXECUTAR
python exemplos/13_obter_erro_lateral.py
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

def normalizar_angulo(a):
    return float(np.arctan2(np.sin(a), np.cos(a)))

def medir_desvio(env, indice_referencia):
    base = env.unwrapped
    carro = base.vehicle
    faixa = base.road.network.get_lane(indice_referencia)
    s, lateral = faixa.local_coordinates(carro.position)
    heading = normalizar_angulo(carro.heading - faixa.heading_at(s))
    return float(s), float(lateral), heading, faixa

env = criar_ambiente(veiculos=0)
obs, info = env.reset(seed=13)
base = env.unwrapped
indice = base.vehicle.lane_index
s, lateral, heading, faixa = medir_desvio(env, indice)
print("Índice da faixa:", indice)
print(f"Coordenada longitudinal s: {s:.3f} m")
print(f"Desvio lateral: {lateral:.3f} m")
print(f"Erro de heading: {np.rad2deg(heading):.3f} graus")
print("Largura da faixa:", faixa.width, "m")
env.close()
