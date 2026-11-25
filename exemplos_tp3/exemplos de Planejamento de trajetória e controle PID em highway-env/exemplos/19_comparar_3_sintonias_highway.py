"""
EXEMPLO — Comparar três sintonias no highway-v0

OBJETIVO DIDÁTICO
Executar três conjuntos documentados de Kp, Ki e Kd, mantendo cenário e perturbação
iguais, e comparar a resposta lateral.

COMO FUNCIONA
Cada conjunto é testado em um episódio de 200 passos. O script sobrepõe as curvas de
desvio e calcula erro absoluto médio, máximo e desvio padrão. O menor escore combinado é
indicado como candidato para a etapa de validação.

IMPORTÂNCIA NA DIREÇÃO AUTÔNOMA
A sintonia não deve ser escolhida apenas pela aparência da curva. Métricas e condições
de teste iguais tornam a comparação mais objetiva.

COMO EXECUTAR
python exemplos/19_comparar_3_sintonias_highway.py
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

configuracoes={
    "Conservador":(.20,0.000,.08),
    "Intermediário":(.38,.004,.20),
    "Mais responsivo":(.58,.006,.27)
}
resultados={}
for i,(nome,ganhos) in enumerate(configuracoes.items(),start=1):
    env=criar_ambiente(veiculos=0)
    d=rodar_pid(env,ganhos=ganhos,passos=200,seed=190)
    resultados[nome]=d
    env.close()

plt.figure(figsize=(10,5))
for nome,d in resultados.items():
    plt.plot(d["tempo"],d["desvio"],label=nome)
plt.axhline(0,color="black",linestyle="--")
plt.xlabel("Tempo (s)"); plt.ylabel("Desvio lateral (m)")
plt.title("Resposta lateral para três conjuntos de ganhos")
plt.grid(True); plt.legend(); plt.tight_layout()
plt.savefig("resultados_ex19_tres_sintonias.png",dpi=150); plt.show()

print("Configuração | MAE (m) | máximo abs. (m) | desvio padrão (m)")
escores={}
for nome,d in resultados.items():
    mae=float(np.mean(np.abs(d["desvio"])))
    maximo=float(np.max(np.abs(d["desvio"])))
    dp=float(np.std(d["desvio"]))
    escores[nome]=mae+.15*dp+.05*maximo
    print(f"{nome:18s} | {mae:.4f} | {maximo:.4f} | {dp:.4f}")
print("Melhor candidato pelo escore:",min(escores,key=escores.get))
