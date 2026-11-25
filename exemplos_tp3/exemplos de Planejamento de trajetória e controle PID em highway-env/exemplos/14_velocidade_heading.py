"""
EXEMPLO — Velocidade e erro de orientação

OBJETIVO DIDÁTICO
Consultar velocidade longitudinal, orientação do veículo e orientação da faixa.

COMO FUNCIONA
O heading do veículo é comparado com o heading da faixa na mesma posição longitudinal. A
diferença é normalizada para o intervalo [-pi, pi], evitando saltos artificiais na
passagem por ±pi.

IMPORTÂNCIA NA DIREÇÃO AUTÔNOMA
O controlador lateral pode usar o desvio e o erro de orientação para antecipar
correções, enquanto o controlador longitudinal compara velocidade atual e desejada.

COMO EXECUTAR
python exemplos/14_velocidade_heading.py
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
obs, info = env.reset(seed=14)
base = env.unwrapped
carro = base.vehicle
s, lateral, heading, faixa = medir_desvio(env, carro.lane_index)
print(f"Velocidade: {carro.speed:.2f} m/s ({carro.speed*3.6:.1f} km/h)")
print(f"Heading do veículo: {np.rad2deg(carro.heading):.2f} graus")
print(f"Heading da faixa: {np.rad2deg(faixa.heading_at(s)):.2f} graus")
print(f"Erro de heading: {np.rad2deg(heading):.2f} graus")
env.close()
