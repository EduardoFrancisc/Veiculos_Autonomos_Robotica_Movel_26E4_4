"""
EXEMPLO — Visualizar P, I e D separadamente

OBJETIVO DIDÁTICO
Registrar as parcelas proporcional, integral e derivativa calculadas pelo simple-pid
durante a manutenção de faixa.

COMO FUNCIONA
A propriedade components do objeto PID retorna os termos P, I e D da última atualização.
O programa registra esses valores junto com o desvio e plota as três contribuições.

IMPORTÂNCIA NA DIREÇÃO AUTÔNOMA
A decomposição ajuda a explicar por que o controlador está aplicando determinado
steering e permite identificar integral excessiva ou derivada ruidosa.

COMO EXECUTAR
python exemplos/21_componentes_pid.py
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
import matplotlib.pyplot as plt

env=criar_ambiente(veiculos=0)
obs,info=env.reset(seed=21); base=env.unwrapped
indice=perturbar_veiculo(env); dt=1/base.config["policy_frequency"]
pid=PID(.38,.004,.20,setpoint=0,sample_time=None,output_limits=(-.8,.8))
t=[]; p=[]; i_term=[]; d_term=[]; erro=[]
for k in range(200):
    s,e,h,faixa=medir_desvio(env,indice)
    u=float(pid(e,dt=dt)); p0,i0,d0=pid.components
    env.step(np.array([0,u],dtype=np.float32))
    t.append((k+1)*dt); erro.append(e); p.append(p0); i_term.append(i0); d_term.append(d0)
    if base.vehicle.crashed: break
fig,ax=plt.subplots(2,1,figsize=(9,6),sharex=True)
ax[0].plot(t,erro); ax[0].set_ylabel("Erro (m)"); ax[0].grid(True)
ax[1].plot(t,p,label="P"); ax[1].plot(t,i_term,label="I"); ax[1].plot(t,d_term,label="D")
ax[1].set_ylabel("Contribuição"); ax[1].set_xlabel("Tempo (s)"); ax[1].legend(); ax[1].grid(True)
fig.suptitle("Componentes internas do PID"); fig.tight_layout()
plt.savefig("resultados_ex21_componentes.png",dpi=150); plt.show()
env.close()
