"""
EXEMPLO — Limites de saída e prevenção de wind-up no highway-env

OBJETIVO DIDÁTICO
Demonstrar como output_limits limita o steering calculado e evita que a integral cresça
sem controle.

COMO FUNCIONA
O PID lateral é configurado com limites de saída entre -0,5 e 0,5. O código registra a
saída e a componente integral durante uma perturbação inicial maior que a usada nos
exemplos anteriores.

IMPORTÂNCIA NA DIREÇÃO AUTÔNOMA
Atuadores físicos têm limites. Limitar a saída e o termo integral é uma proteção
importante para evitar comandos impossíveis e recuperação lenta.

COMO EXECUTAR
python exemplos/22_limites_pid_windup_highway.py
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

from simple_pid import PID
import matplotlib.pyplot as plt

env=criar_ambiente(veiculos=0); obs,info=env.reset(seed=22)
base=env.unwrapped; indice=base.vehicle.lane_index
faixa=base.road.network.get_lane(indice); s,_=faixa.local_coordinates(base.vehicle.position)
base.vehicle.position=faixa.position(s,1.4)
dt=1/base.config["policy_frequency"]
pid=PID(.7,.08,.25,setpoint=0,sample_time=None,output_limits=(-.5,.5))
t=[]; u_hist=[]; i_hist=[]; e_hist=[]
for k in range(200):
    s,e,h,faixa=medir_desvio(env,indice)
    u=float(pid(e,dt=dt)); _,i,_=pid.components
    env.step(np.array([0,u],dtype=np.float32))
    t.append((k+1)*dt); u_hist.append(u); i_hist.append(i); e_hist.append(e)
    if base.vehicle.crashed: break
fig,ax=plt.subplots(3,1,figsize=(9,7),sharex=True)
ax[0].plot(t,e_hist); ax[0].set_ylabel("Desvio (m)"); ax[0].grid(True)
ax[1].plot(t,u_hist); ax[1].set_ylabel("Steering"); ax[1].grid(True)
ax[2].plot(t,i_hist); ax[2].set_ylabel("Integral"); ax[2].set_xlabel("Tempo (s)"); ax[2].grid(True)
fig.suptitle("Limites do PID e integral"); fig.tight_layout()
plt.savefig("resultados_ex22_limites_windup.png",dpi=150); plt.show()
env.close()
