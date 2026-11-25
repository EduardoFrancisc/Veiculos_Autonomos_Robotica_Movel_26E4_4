"""
EXEMPLO — PID longitudinal para controle de velocidade

OBJETIVO DIDÁTICO
Manter uma velocidade de referência usando o PID para comandar aceleração e frenagem.

COMO FUNCIONA
O setpoint do PID é 22 m/s. A entrada é a velocidade medida pelo veículo; a saída fica
limitada a [-1,1] e é enviada como primeiro componente da ação contínua. O gráfico
compara velocidade real e desejada.

IMPORTÂNCIA NA DIREÇÃO AUTÔNOMA
Separar o controle longitudinal do lateral facilita a análise e reproduz a arquitetura
em que diferentes malhas controlam diferentes variáveis do veículo.

COMO EXECUTAR
python exemplos/16_pid_velocidade.py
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

from simple_pid import PID
import matplotlib.pyplot as plt

env = criar_ambiente(veiculos=0)
obs, info = env.reset(seed=16)
base = env.unwrapped
dt = 1/base.config["policy_frequency"]
pid = PID(.15, .015, .01, setpoint=22.0, sample_time=None, output_limits=(-1,1))
tempos=[]; velocidades=[]; comandos=[]
for k in range(200):
    aceleracao = float(pid(base.vehicle.speed, dt=dt))
    env.step(np.array([aceleracao, 0.0], dtype=np.float32))
    tempos.append((k+1)*dt); velocidades.append(base.vehicle.speed); comandos.append(aceleracao)
    if base.vehicle.crashed: break
plt.figure(figsize=(9,4))
plt.plot(tempos, velocidades, label="Velocidade medida")
plt.axhline(22, color="black", linestyle="--", label="Setpoint 22 m/s")
plt.xlabel("Tempo (s)"); plt.ylabel("Velocidade (m/s)")
plt.title("Controle PID longitudinal"); plt.grid(True); plt.legend(); plt.tight_layout()
plt.savefig("resultados_ex16_pid_velocidade.png",dpi=150); plt.show()
print("Aceleração normalizada final:", round(comandos[-1],3))
env.close()
