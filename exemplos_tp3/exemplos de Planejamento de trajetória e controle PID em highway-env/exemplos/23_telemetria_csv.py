"""
EXEMPLO — Registrar telemetria em CSV

OBJETIVO DIDÁTICO
Salvar tempo, desvio lateral, velocidade, heading e comandos do controlador para análise
posterior.

COMO FUNCIONA
O controlador executa 200 passos e registra as variáveis em uma lista de dicionários. O
módulo csv grava cada amostra em um arquivo que pode ser aberto no Excel ou analisado
com pandas.

IMPORTÂNCIA NA DIREÇÃO AUTÔNOMA
Uma avaliação técnica deve ser reproduzível e rastreável. O CSV permite gerar gráficos,
comparar episódios e documentar a sintonia.

COMO EXECUTAR
python exemplos/23_telemetria_csv.py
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

def perturbar_veiculo(env, deslocamento=0.65, angulo_graus=2.0):
    base = env.unwrapped
    carro = base.vehicle
    faixa = base.road.network.get_lane(carro.lane_index)
    s, _ = faixa.local_coordinates(carro.position)
    carro.position = faixa.position(s, deslocamento)
    carro.heading = faixa.heading_at(s) + np.deg2rad(angulo_graus)
    return carro.lane_index

from simple_pid import PID

def rodar_pid(env, ganhos=(0.38, 0.004, 0.20), passos=200, seed=1,
              velocidade_alvo=22.0, perturbacao=True):
    obs, info = env.reset(seed=seed)
    base = env.unwrapped
    indice_ref = base.vehicle.lane_index
    if perturbacao:
        perturbar_veiculo(env)
    dt = 1.0 / base.config["policy_frequency"]
    pid_lateral = PID(*ganhos, setpoint=0, sample_time=None,
                      output_limits=(-0.8, 0.8))
    pid_velocidade = PID(.15, .015, .01, setpoint=velocidade_alvo,
                         sample_time=None, output_limits=(-1, 1))
    dados = {"tempo": [], "desvio": [], "velocidade": [], "heading": [],
             "steering": [], "aceleracao": [], "P": [], "I": [], "D": []}
    for k in range(passos):
        carro = base.vehicle
        s, lateral, heading, faixa = medir_desvio(env, indice_ref)
        steering = float(pid_lateral(lateral, dt=dt))
        aceleracao = float(pid_velocidade(carro.speed, dt=dt))
        # A ordem documentada de ContinuousAction é aceleração primeiro, direção depois.
        env.step(np.array([aceleracao, steering], dtype=np.float32))
        p, i, d = pid_lateral.components
        dados["tempo"].append((k+1)*dt)
        dados["desvio"].append(lateral)
        dados["velocidade"].append(float(carro.speed))
        dados["heading"].append(heading)
        dados["steering"].append(steering)
        dados["aceleracao"].append(aceleracao)
        dados["P"].append(p); dados["I"].append(i); dados["D"].append(d)
        if base.vehicle.crashed:
            break
    for chave in dados:
        dados[chave] = np.asarray(dados[chave])
    dados["colisao"] = bool(base.vehicle.crashed)
    dados["fora_pista"] = not bool(base.vehicle.on_road)
    return dados

import csv
from pathlib import Path

env=criar_ambiente(veiculos=0)
d=rodar_pid(env,ganhos=(.38,.004,.20),passos=200,seed=23)
env.close()
Path("resultados").mkdir(exist_ok=True)
arquivo="resultados/ex23_telemetria.csv"
with open(arquivo,"w",newline="",encoding="utf-8") as f:
    campos=["tempo","desvio","velocidade","heading","steering","aceleracao"]
    w=csv.DictWriter(f,fieldnames=campos); w.writeheader()
    for k in range(len(d["tempo"])):
        w.writerow({c:float(d[c][k]) for c in campos})
print("Telemetria salva:",arquivo,"| amostras:",len(d["tempo"]))
