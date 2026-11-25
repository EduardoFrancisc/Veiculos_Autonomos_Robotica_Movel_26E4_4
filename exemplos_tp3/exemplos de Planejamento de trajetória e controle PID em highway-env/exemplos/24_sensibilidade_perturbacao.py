"""
EXEMPLO — Sensibilidade a diferentes perturbações iniciais

OBJETIVO DIDÁTICO
Comparar a recuperação do mesmo controlador para três deslocamentos laterais iniciais.

COMO FUNCIONA
O experimento mantém os ganhos e a velocidade de referência, mas altera a posição
inicial do veículo em 0,3 m, 0,7 m e 1,1 m. As curvas mostram a capacidade de
recuperação em condições iniciais distintas.

IMPORTÂNCIA NA DIREÇÃO AUTÔNOMA
Testar perturbações diferentes evita concluir que um controlador é robusto com base em
apenas um cenário.

COMO EXECUTAR
python exemplos/24_sensibilidade_perturbacao.py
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

deslocamentos=[.3,.7,1.1]
plt.figure(figsize=(9,4))
for idx,deslocamento in enumerate(deslocamentos):
    env=criar_ambiente(veiculos=0); obs,info=env.reset(seed=24)
    base=env.unwrapped; indice=base.vehicle.lane_index
    faixa=base.road.network.get_lane(indice); s,_=faixa.local_coordinates(base.vehicle.position)
    base.vehicle.position=faixa.position(s,deslocamento)
    dt=1/base.config["policy_frequency"]
    pid=PID(.38,.004,.20,setpoint=0,sample_time=None,output_limits=(-.8,.8))
    t=[]; e_hist=[]
    for k in range(200):
        s,e,h,faixa=medir_desvio(env,indice)
        u=float(pid(e,dt=dt))
        env.step(np.array([0,u],dtype=np.float32))
        t.append((k+1)*dt); e_hist.append(e)
        if base.vehicle.crashed: break
    plt.plot(t,e_hist,label=f"Perturbação inicial {deslocamento} m")
    env.close()
plt.axhline(0,color="black",linestyle="--")
plt.xlabel("Tempo (s)"); plt.ylabel("Desvio lateral (m)")
plt.title("Robustez a diferentes condições iniciais")
plt.grid(True); plt.legend(); plt.tight_layout()
plt.savefig("resultados_ex24_perturbacoes.png",dpi=150); plt.show()
