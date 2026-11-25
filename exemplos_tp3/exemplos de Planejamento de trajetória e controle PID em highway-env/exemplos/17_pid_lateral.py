"""
EXEMPLO — PID lateral para manutenção de faixa

OBJETIVO DIDÁTICO
Corrigir o desvio lateral em relação ao centro de uma faixa usando um controlador PID.

COMO FUNCIONA
O controlador recebe a coordenada lateral da faixa inicial como medida e usa setpoint
zero. A saída é limitada e enviada como segundo elemento da ação, que representa
steering. A perturbação inicial torna a resposta visível.

IMPORTÂNCIA NA DIREÇÃO AUTÔNOMA
O PID lateral constitui uma forma simples de Lane Keeping Assist. O sinal do desvio deve
ser coerente com a convenção de direção do simulador.

COMO EXECUTAR
python exemplos/17_pid_lateral.py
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

env = criar_ambiente(veiculos=0)
obs, info = env.reset(seed=17)
base = env.unwrapped
indice = perturbar_veiculo(env)
dt=1/base.config["policy_frequency"]
pid=PID(.38,.004,.20,setpoint=0,sample_time=None,output_limits=(-.8,.8))
t=[]; desvios=[]; steer=[]
for k in range(200):
    s,lateral,heading,faixa=medir_desvio(env,indice)
    u=float(pid(lateral,dt=dt))
    env.step(np.array([0.0,u],dtype=np.float32))
    t.append((k+1)*dt); desvios.append(lateral); steer.append(u)
    if base.vehicle.crashed: break
plt.figure(figsize=(9,4))
plt.plot(t,desvios,label="Desvio lateral")
plt.axhline(0,color="black",linestyle="--",label="Centro da faixa")
plt.xlabel("Tempo (s)"); plt.ylabel("Desvio (m)")
plt.title("Resposta do PID lateral"); plt.grid(True); plt.legend(); plt.tight_layout()
plt.savefig("resultados_ex17_pid_lateral.png",dpi=150); plt.show()
print("Desvio absoluto médio:",round(float(np.mean(np.abs(desvios))),4),"m")
env.close()
