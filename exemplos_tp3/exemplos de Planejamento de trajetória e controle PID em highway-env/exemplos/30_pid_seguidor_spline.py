"""
EXEMPLO — Seguidor de trajetória com dois PIDs

OBJETIVO DIDÁTICO
Implementar o seguimento de uma spline usando um PID para erro lateral e outro para erro
de heading.

COMO FUNCIONA
O veículo segue uma curva planejada. A cada passo, o programa calcula um ponto de
referência à frente, avalia a spline e sua derivada, calcula os dois erros e soma as
correções dos controladores para obter steering.

IMPORTÂNCIA NA DIREÇÃO AUTÔNOMA
A combinação de erro lateral e angular é uma forma didática de controle de trajetória. O
lookahead permite antecipar a curva sem depender apenas da posição atual.

COMO EXECUTAR
python exemplos/30_pid_seguidor_spline.py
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
env=criar_ambiente(veiculos=0)
obs,info=env.reset(seed=30)
plano=planejar_spline(env,comprimento=70)
resultado=seguir_spline(env,plano,lookahead=8,passos=120)
x_plan=np.linspace(plano["x0"],plano["x1"],250)
plt.figure(figsize=(10,4))
plt.plot(x_plan,plano["curva"](x_plan),"--",label="Planejada",linewidth=2)
plt.plot(resultado["x"],resultado["y"],label="Executada")
plt.xlabel("x global (m)"); plt.ylabel("y global (m)")
plt.title("Seguimento de trajetória com PID")
plt.grid(True); plt.legend(); plt.tight_layout()
plt.savefig("resultados_ex30_seguidor.png",dpi=150); plt.show()
print("Manobra concluída:",resultado["concluiu"],"| colisão:",resultado["colisao"])
env.close()
