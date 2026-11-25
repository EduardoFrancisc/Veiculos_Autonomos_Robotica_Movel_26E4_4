"""
EXEMPLO — Controle PID lateral e longitudinal integrado

OBJETIVO DIDÁTICO
Combinar dois controladores: um mantém o veículo no centro da faixa e outro regula sua
velocidade.

COMO FUNCIONA
O PID lateral usa o desvio em relação à faixa inicial; o PID longitudinal usa a
velocidade medida. Em cada passo, as saídas são reunidas no vetor [aceleração, steering]
e enviadas ao ambiente.

IMPORTÂNCIA NA DIREÇÃO AUTÔNOMA
Um veículo precisa controlar simultaneamente posição lateral e velocidade. A separação
em duas malhas permite sintonizar cada objetivo de forma independente.

COMO EXECUTAR
python exemplos/18_pid_completo_lane_keeping.py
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

import matplotlib.pyplot as plt

env=criar_ambiente(veiculos=0)
dados=rodar_pid(env,ganhos=(.38,.004,.20),passos=200,seed=18)
fig,ax=plt.subplots(2,1,figsize=(9,6),sharex=True)
ax[0].plot(dados["tempo"],dados["desvio"]); ax[0].axhline(0,color="black",linestyle="--")
ax[0].set_ylabel("Desvio (m)"); ax[0].grid(True)
ax[1].plot(dados["tempo"],dados["velocidade"]); ax[1].axhline(22,color="black",linestyle="--")
ax[1].set_ylabel("Velocidade (m/s)"); ax[1].set_xlabel("Tempo (s)"); ax[1].grid(True)
fig.suptitle("Lane keeping: PID lateral + PID longitudinal"); fig.tight_layout()
plt.savefig("resultados_ex18_pid_integrado.png",dpi=150); plt.show()
print("Passos:",dados["tempo"].size,"| colisão:",dados["colisao"])
env.close()
