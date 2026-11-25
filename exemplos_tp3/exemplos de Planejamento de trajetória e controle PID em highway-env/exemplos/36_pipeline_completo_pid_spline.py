"""
EXEMPLO — Pipeline completo: sintonia PID e mudança de faixa

OBJETIVO DIDÁTICO
Executar o fluxo completo do exercício: comparar três sintonias, avaliar três episódios
de 200 passos com os melhores ganhos e realizar uma mudança de faixa com três veículos
no tráfego.

COMO FUNCIONA
O script mantém cenários reproduzíveis. Primeiro testa três conjuntos de ganhos em
episódios sem tráfego, seleciona o menor erro combinado e avalia a sintonia escolhida em
três novos episódios de 200 passos. Depois planeja uma spline para a faixa adjacente e
executa o seguidor com três veículos de tráfego, registrando duração, desvio máximo e
infrações.

IMPORTÂNCIA NA DIREÇÃO AUTÔNOMA
Este pipeline conecta controle longitudinal, controle lateral, sintonia experimental,
planejamento geométrico e avaliação em ambiente com tráfego. A seleção de ganhos é
baseada em métricas, não em escolha visual.

COMO EXECUTAR
python exemplos/36_pipeline_completo_pid_spline.py

CUIDADOS E LIMITAÇÕES
O cenário é de simulação e não inclui predição explícita dos veículos vizinhos,
avaliação de lacunas segura nem garantias de estabilidade. Os ganhos são didáticos e
precisam ser reavaliados em cada configuração.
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

import csv
from pathlib import Path
import matplotlib.pyplot as plt

# 1) Sintonia: três combinações documentadas, em condições iniciais comparáveis.
configuracoes={
    "Conservador":(.20,0.000,.08),
    "Intermediário":(.38,.004,.20),
    "Mais responsivo":(.58,.006,.27)
}
respostas={}; escores={}
for i,(nome,ganhos) in enumerate(configuracoes.items()):
    env=criar_ambiente(veiculos=0,duracao=60)
    d=rodar_pid(env,ganhos=ganhos,passos=200,seed=360)
    env.close()
    respostas[nome]=d
    mae=float(np.mean(np.abs(d["desvio"])))
    maximo=float(np.max(np.abs(d["desvio"])))
    dp=float(np.std(d["desvio"]))
    escores[nome]=mae+.15*dp+.05*maximo

melhor_nome=min(escores,key=escores.get)
melhores_ganhos=configuracoes[melhor_nome]
print("Melhor sintonia:",melhor_nome,melhores_ganhos)

plt.figure(figsize=(9,4))
for nome,d in respostas.items():
    plt.plot(d["tempo"],d["desvio"],label=nome)
plt.axhline(0,color="black",linestyle="--")
plt.xlabel("Tempo (s)"); plt.ylabel("Desvio lateral (m)")
plt.title("Sintonia PID: três configurações")
plt.grid(True); plt.legend(); plt.tight_layout()
plt.savefig("resultados_ex36_sintonias.png",dpi=150); plt.show()

# 2) Validação: três episódios de 200 passos com os melhores ganhos.
metricas=[]
for ep,seed in enumerate([361,362,363],start=1):
    env=criar_ambiente(veiculos=0,duracao=60)
    d=rodar_pid(env,ganhos=melhores_ganhos,passos=200,seed=seed)
    env.close()
    metricas.append({
        "episodio":ep,"passos":len(d["desvio"]),
        "desvio_medio_abs_m":float(np.mean(np.abs(d["desvio"]))),
        "desvio_max_abs_m":float(np.max(np.abs(d["desvio"]))),
        "desvio_padrao_m":float(np.std(d["desvio"])),
        "colisao":int(d["colisao"])
    })
print("Métricas dos episódios:")
for linha in metricas: print(linha)
Path("resultados").mkdir(exist_ok=True)
with open("resultados/ex36_metricas_pid.csv","w",newline="",encoding="utf-8") as f:
    w=csv.DictWriter(f,fieldnames=metricas[0].keys()); w.writeheader(); w.writerows(metricas)

# 3) Mudança de faixa: três veículos de tráfego e trajetória cúbica.
env=criar_ambiente(veiculos=3,duracao=60)
obs,info=env.reset(seed=364)
plano=planejar_spline(env,comprimento=70)
manobra=seguir_spline(env,plano,lookahead=8,passos=120)
infracoes=int(manobra["colisao"])+int(manobra["fora_pista_steps"]>0)
metricas_mudanca={
    "tempo_manobra_s":manobra["duracao"],
    "desvio_maximo_spline_m":float(np.max(manobra["erro"])) if len(manobra["erro"]) else float("nan"),
    "colisao":int(manobra["colisao"]),
    "passos_fora_pista":manobra["fora_pista_steps"],
    "infracoes":infracoes,
    "concluiu":int(manobra["concluiu"])
}
print("Métricas da mudança de faixa:",metricas_mudanca)
with open("resultados/ex36_metricas_mudanca.csv","w",newline="",encoding="utf-8") as f:
    w=csv.DictWriter(f,fieldnames=metricas_mudanca.keys()); w.writeheader(); w.writerow(metricas_mudanca)

x_plan=np.linspace(plano["x0"],plano["x1"],250)
plt.figure(figsize=(10,4))
plt.plot(x_plan,plano["curva"](x_plan),"--",label="Planejada")
plt.plot(manobra["x"],manobra["y"],label="Executada")
plt.xlabel("x global (m)"); plt.ylabel("y global (m)")
plt.title("Mudança de faixa: planejada versus executada")
plt.grid(True); plt.legend(); plt.tight_layout()
plt.savefig("resultados_ex36_trajetoria.png",dpi=150); plt.show()
env.close()
print("Arquivos CSV e gráficos salvos na pasta resultados/.")
