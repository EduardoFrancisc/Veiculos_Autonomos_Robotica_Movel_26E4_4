"""
EXEMPLO — Perturbação inicial para testar o controlador

OBJETIVO DIDÁTICO
Deslocar o veículo em relação ao centro da faixa e alterar levemente sua orientação para
criar uma condição inicial de teste.

COMO FUNCIONA
A perturbação é aplicada no sistema de coordenadas da faixa: o carro é reposicionado
0,65 m lateralmente e recebe uma diferença angular de 2 graus. O programa compara as
medidas antes e depois.

IMPORTÂNCIA NA DIREÇÃO AUTÔNOMA
Sem perturbação, o veículo pode começar exatamente no centro e o gráfico do PID parecer
trivial. Uma perturbação controlada permite avaliar a capacidade de recuperação.

COMO EXECUTAR
python exemplos/15_perturbacao_controlada.py
"""

import gymnasium as gym
import highway_env
import numpy as np
import matplotlib.pyplot as plt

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

def perturbar_veiculo(env, deslocamento=0.65, angulo_graus=2.0):
    base = env.unwrapped
    carro = base.vehicle
    faixa = base.road.network.get_lane(carro.lane_index)
    s, _ = faixa.local_coordinates(carro.position)
    carro.position = faixa.position(s, deslocamento)
    carro.heading = faixa.heading_at(s) + np.deg2rad(angulo_graus)
    return carro.lane_index

env = criar_ambiente(veiculos=0, render_mode="rgb_array")
obs, info = env.reset(seed=15)
indice = env.unwrapped.vehicle.lane_index
antes = medir_desvio(env, indice)
perturbar_veiculo(env, deslocamento=.65, angulo_graus=2.0)
depois = medir_desvio(env, indice)
print(f"Antes: desvio={antes[1]:.3f} m; heading={np.rad2deg(antes[2]):.2f}°")
print(f"Depois: desvio={depois[1]:.3f} m; heading={np.rad2deg(depois[2]):.2f}°")
plt.figure(figsize=(9,3)); plt.imshow(env.render()); plt.axis("off")
plt.title("Estado inicial perturbado"); plt.tight_layout()
plt.savefig("resultados_ex15_perturbacao.png", dpi=150); plt.show()
env.close()
