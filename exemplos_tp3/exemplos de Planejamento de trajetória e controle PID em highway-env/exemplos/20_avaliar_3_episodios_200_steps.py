"""
EXEMPLO — Avaliar três episódios de 200 passos

OBJETIVO DIDÁTICO
Executar três episódios com os ganhos selecionados e calcular desvio médio absoluto,
máximo absoluto e desvio padrão.

COMO FUNCIONA
O código reinicia o ambiente com sementes diferentes, aplica a mesma sintonia e armazena
a série de desvio lateral. Ao final, imprime uma tabela e grava um CSV com métricas por
episódio.

IMPORTÂNCIA NA DIREÇÃO AUTÔNOMA
Repetir episódios com sementes diferentes permite verificar se o controlador é
consistente e se o resultado depende de uma única condição inicial.

COMO EXECUTAR
python exemplos/20_avaliar_3_episodios_200_steps.py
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

configuracoes={
    "Conservador":(.20,0.000,.08),
    "Intermediário":(.38,.004,.20),
    "Mais responsivo":(.58,.006,.27)
}
escores={}
for nome,ganhos in configuracoes.items():
    env_teste=criar_ambiente(veiculos=0)
    d_teste=rodar_pid(env_teste,ganhos=ganhos,passos=200,seed=200)
    env_teste.close()
    mae=float(np.mean(np.abs(d_teste["desvio"])))
    maximo=float(np.max(np.abs(d_teste["desvio"])))
    dp=float(np.std(d_teste["desvio"]))
    escores[nome]=mae+.15*dp+.05*maximo
melhor_nome=min(escores,key=escores.get)
ganhos_escolhidos=configuracoes[melhor_nome]
print("Melhores ganhos selecionados:",melhor_nome,ganhos_escolhidos)

linhas=[]
for episodio,seed in enumerate([201,202,203],start=1):
    env=criar_ambiente(veiculos=0)
    d=rodar_pid(env,ganhos=ganhos_escolhidos,passos=200,seed=seed)
    env.close()
    linhas.append({
        "episodio":episodio,
        "passos":len(d["desvio"]),
        "desvio_medio_abs_m":float(np.mean(np.abs(d["desvio"]))),
        "desvio_max_abs_m":float(np.max(np.abs(d["desvio"]))),
        "desvio_padrao_m":float(np.std(d["desvio"])),
        "colisao":d["colisao"]
    })
print("Episódio | passos | médio abs. | máximo abs. | desvio padrão")
for r in linhas:
    print(r["episodio"],r["passos"],f'{r["desvio_medio_abs_m"]:.4f}',
          f'{r["desvio_max_abs_m"]:.4f}',f'{r["desvio_padrao_m"]:.4f}')
Path("resultados").mkdir(exist_ok=True)
with open("resultados/ex20_metricas_episodios.csv","w",newline="",encoding="utf-8") as f:
    w=csv.DictWriter(f,fieldnames=linhas[0].keys()); w.writeheader(); w.writerows(linhas)
print("CSV salvo em resultados/ex20_metricas_episodios.csv")
