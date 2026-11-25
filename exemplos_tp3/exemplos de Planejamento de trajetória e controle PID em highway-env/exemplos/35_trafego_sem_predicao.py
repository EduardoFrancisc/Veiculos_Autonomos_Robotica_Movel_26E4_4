"""
EXEMPLO — Mudança de faixa com tráfego sem predição dos agentes

OBJETIVO DIDÁTICO
Observar como um planejador geométrico simples pode falhar quando não considera a
trajetória futura dos outros veículos.

COMO FUNCIONA
O cenário contém três veículos de tráfego. O planejador gera a spline apenas a partir da
posição atual do ego e da faixa destino. O controlador segue a trajetória sem prever a
evolução dos outros agentes; colisões e desvios são registrados.

IMPORTÂNCIA NA DIREÇÃO AUTÔNOMA
Planejamento local puramente geométrico não resolve aceitação de lacunas, intenção de
outros motoristas nem conflitos futuros. Um sistema real precisa combinar planejamento e
predição.

COMO EXECUTAR
python exemplos/35_trafego_sem_predicao.py

CUIDADOS E LIMITAÇÕES
A ausência de predição é intencional para evidenciar a limitação. Não use esse
controlador em veículo real.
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

from scipy.interpolate import CubicSpline
from simple_pid import PID
import numpy as np

def planejar_spline(env, comprimento=70.0):
    """Gera spline cúbica em coordenadas globais entre a faixa atual e a vizinha."""
    base = env.unwrapped
    carro = base.vehicle
    origem, destino, numero = carro.lane_index
    alvo_numero = numero + 1 if numero < base.config["lanes_count"] - 1 else numero - 1
    indice_alvo = (origem, destino, alvo_numero)
    faixa_alvo = base.road.network.get_lane(indice_alvo)
    faixa_atual = base.road.network.get_lane(carro.lane_index)
    s0, _ = faixa_atual.local_coordinates(carro.position)
    x0, y0 = map(float, carro.position)
    x1, y1 = map(float, faixa_alvo.position(s0 + comprimento, 0.0))
    if x1 <= x0:
        raise ValueError("O ponto final da spline precisa estar à frente do veículo.")
    m0 = float(np.tan(carro.heading))
    m1 = float(np.tan(faixa_alvo.heading_at(s0 + comprimento)))
    spline = CubicSpline([x0, x1], [y0, y1], bc_type=((1, m0), (1, m1)))
    return {"x0":x0,"x1":x1,"y0":y0,"y1":y1,"curva":spline,
            "indice_alvo":indice_alvo,"faixa_alvo":faixa_alvo,"s0":float(s0)}

def seguir_spline(env, plano, lookahead=8.0, passos=120, velocidade_alvo=20.0):
    """Segue a spline com PIDs para erro lateral, heading e velocidade."""
    base = env.unwrapped
    dt = 1.0 / base.config["policy_frequency"]
    pid_lateral = PID(.10, 0.0, .12, setpoint=0, sample_time=None,
                      output_limits=(-.65,.65))
    pid_heading = PID(.90, 0.0, .08, setpoint=0, sample_time=None,
                      output_limits=(-.55,.55))
    pid_velocidade = PID(.12,.01,.005,setpoint=velocidade_alvo,
                         sample_time=None,output_limits=(-1,1))
    xs=[]; ys=[]; erros=[]; tempos=[]
    colisao=False; fora_pista_steps=0; estavel=0; concluiu=False
    for k in range(passos):
        carro=base.vehicle
        x,y=map(float,carro.position)
        x_ref=float(np.clip(x+lookahead,plano["x0"],plano["x1"]))
        y_ref=float(plano["curva"](x_ref))
        heading_ref=float(np.arctan(plano["curva"](x_ref,1)))
        erro_y=y-y_ref
        erro_h=float(np.arctan2(np.sin(carro.heading-heading_ref),
                                np.cos(carro.heading-heading_ref)))
        u_y=float(pid_lateral(erro_y,dt=dt))
        u_h=float(pid_heading(erro_h,dt=dt))
        steering=float(np.clip(u_y+u_h,-1,1))
        aceleracao=float(pid_velocidade(carro.speed,dt=dt))
        x_proj=float(np.clip(x,plano["x0"],plano["x1"]))
        xs.append(x); ys.append(y)
        erros.append(abs(y-float(plano["curva"](x_proj))))
        tempos.append((k+1)*dt)
        env.step(np.array([aceleracao,steering],dtype=np.float32))
        colisao=colisao or bool(base.vehicle.crashed)
        if not base.vehicle.on_road: fora_pista_steps+=1
        s_alvo,lat_alvo=plano["faixa_alvo"].local_coordinates(base.vehicle.position)
        e_alvo=float(np.arctan2(
            np.sin(base.vehicle.heading-plano["faixa_alvo"].heading_at(s_alvo)),
            np.cos(base.vehicle.heading-plano["faixa_alvo"].heading_at(s_alvo))))
        if abs(lat_alvo)<.30 and abs(e_alvo)<np.deg2rad(4):
            estavel+=1
        else:
            estavel=0
        if estavel>=3:
            concluiu=True
            break
        if base.vehicle.crashed:
            break
    return {"x":np.asarray(xs),"y":np.asarray(ys),"erro":np.asarray(erros),
            "tempo":np.asarray(tempos),"colisao":colisao,
            "fora_pista_steps":fora_pista_steps,"concluiu":concluiu,
            "duracao":len(tempos)*dt}

import matplotlib.pyplot as plt
env=criar_ambiente(veiculos=3,duracao=60,render_mode="rgb_array")
obs,info=env.reset(seed=350)
plano=planejar_spline(env,comprimento=70)
r=seguir_spline(env,plano,lookahead=8,passos=120)
frame=env.render()
fig,ax=plt.subplots(1,2,figsize=(11,4))
ax[0].imshow(frame); ax[0].axis("off"); ax[0].set_title("Rodovia com tráfego")
x_plan=np.linspace(plano["x0"],plano["x1"],250)
ax[1].plot(x_plan,plano["curva"](x_plan),"--",label="Spline planejada")
ax[1].plot(r["x"],r["y"],label="Execução")
ax[1].set_xlabel("x (m)"); ax[1].set_ylabel("y (m)")
ax[1].set_title("Trajetória"); ax[1].grid(True); ax[1].legend()
fig.tight_layout(); plt.savefig("resultados_ex35_trafego.png",dpi=150); plt.show()
print("Colisão:",r["colisao"],"| passos fora da pista:",r["fora_pista_steps"])
env.close()
