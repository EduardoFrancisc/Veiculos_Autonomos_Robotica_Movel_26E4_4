"""
TP3 - EX4 - Item A: PID de manutencao de faixa no highway-v0.

Baseado nos exemplos de
"exemplos_tp3/exemplos de Planejamento de trajetoria e controle PID em highway-env"
(18, 19, 20 e 22).
"""

import csv
import json
from pathlib import Path

import gymnasium as gym
import highway_env
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    gym.register_envs(highway_env)
except Exception:
    pass

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "resultados" / "main"
OUT.mkdir(parents=True, exist_ok=True)


def criar_ambiente(veiculos=0, duracao=60, render_mode=None):
    config = {
        "action": {
            "type": "ContinuousAction",
            "acceleration_range": [-5.0, 5.0],
            "steering_range": [-np.pi / 3, np.pi / 3],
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
    # PID lateral: erro = desvio lateral (setpoint 0).
    pid_lateral = PID(*ganhos, setpoint=0, sample_time=None,
                      output_limits=(-0.8, 0.8))
    # PID longitudinal: erro = velocidade - alvo.
    pid_velocidade = PID(0.15, 0.015, 0.01, setpoint=velocidade_alvo,
                         sample_time=None, output_limits=(-1, 1))
    dados = {"tempo": [], "desvio": [], "velocidade": [], "heading": [],
             "steering": [], "aceleracao": [], "P": [], "I": [], "D": []}
    for k in range(passos):
        carro = base.vehicle
        s, lateral, heading, faixa = medir_desvio(env, indice_ref)
        steering = float(pid_lateral(lateral, dt=dt))
        aceleracao = float(pid_velocidade(carro.speed, dt=dt))
        env.step(np.array([aceleracao, steering], dtype=np.float32))
        p, i, d = pid_lateral.components
        dados["tempo"].append((k + 1) * dt)
        dados["desvio"].append(lateral)
        dados["velocidade"].append(float(carro.speed))
        dados["heading"].append(heading)
        dados["steering"].append(steering)
        dados["aceleracao"].append(aceleracao)
        dados["P"].append(p)
        dados["I"].append(i)
        dados["D"].append(d)
        if base.vehicle.crashed:
            break
    for chave in dados:
        dados[chave] = np.asarray(dados[chave])
    dados["colisao"] = bool(base.vehicle.crashed)
    dados["fora_pista"] = not bool(base.vehicle.on_road)
    return dados


def main():
    # 2. Tres conjuntos de ganhos documentados.
    configuracoes = {
        "Conservador": (0.20, 0.000, 0.08),
        "Intermediario": (0.38, 0.004, 0.20),
        "Mais_responsivo": (0.58, 0.006, 0.27),
    }

    resultados = {}
    escores = {}
    for nome, ganhos in configuracoes.items():
        env = criar_ambiente(veiculos=0)
        d = rodar_pid(env, ganhos=ganhos, passos=200, seed=190)
        resultados[nome] = d
        env.close()
        mae = float(np.mean(np.abs(d["desvio"])))
        maximo = float(np.max(np.abs(d["desvio"])))
        dp = float(np.std(d["desvio"]))
        escores[nome] = mae + 0.15 * dp + 0.05 * maximo
        print(f"{nome:18s} | MAE={mae:.4f} | max={maximo:.4f} | std={dp:.4f}")

    # 3. Resposta do controlador para cada configuracao.
    plt.figure(figsize=(10, 5))
    for nome, d in resultados.items():
        plt.plot(d["tempo"], d["desvio"], label=nome)
    plt.axhline(0, color="black", linestyle="--")
    plt.xlabel("Tempo (s)")
    plt.ylabel("Desvio lateral (m)")
    plt.title("Resposta do controlador PID - desvio lateral vs. tempo")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / "resposta_pid_tres_sintonias.png", dpi=150)
    plt.close()
    print("Grafico salvo:", OUT / "resposta_pid_tres_sintonias.png")

    melhor_nome = min(escores, key=escores.get)
    ganhos_escolhidos = configuracoes[melhor_nome]
    print("Melhores ganhos selecionados:", melhor_nome, ganhos_escolhidos)

    # 4. Tres episodios de 200 steps com os melhores ganhos.
    linhas = []
    for episodio, seed in enumerate([201, 202, 203], start=1):
        env = criar_ambiente(veiculos=0)
        d = rodar_pid(env, ganhos=ganhos_escolhidos, passos=200, seed=seed)
        env.close()
        linhas.append({
            "episodio": episodio,
            "passos": len(d["desvio"]),
            "desvio_medio_abs_m": float(np.mean(np.abs(d["desvio"]))),
            "desvio_max_abs_m": float(np.max(np.abs(d["desvio"]))),
            "desvio_padrao_m": float(np.std(d["desvio"])),
            "colisao": bool(d["colisao"]),
        })

    print("\nEpisodio | passos | medio abs. | max abs. | desvio padrao")
    for r in linhas:
        print(f"{r['episodio']:8d} | {r['passos']:6d} | "
              f"{r['desvio_medio_abs_m']:.4f} | {r['desvio_max_abs_m']:.4f} | "
              f"{r['desvio_padrao_m']:.4f}")

    with (OUT / "metricas_3_episodios.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=linhas[0].keys())
        w.writeheader()
        w.writerows(linhas)
    print("CSV salvo:", OUT / "metricas_3_episodios.csv")

    # 5. Comentario sobre wind-up integral (prevencao).
    comentario = (
        "Wind-up integral: quando o atuador satura e o erro permanece, o termo "
        "integral acumula valor excessivo, causando overshoot e recuperacao lenta. "
        "Prevencao: limitar a saida (output_limits), usar anti-windup (clamping "
        "ou back-calculation), limitar o termo integral e reduzir Ki."
    )
    (OUT / "comentario_windup.txt").write_text(comentario, encoding="utf-8")

    resumo = {
        "melhor_sintonia": melhor_nome,
        "ganhos": list(ganhos_escolhidos),
        "episodios": linhas,
    }
    (OUT / "resumo_pid.json").write_text(
        json.dumps(resumo, indent=2, ensure_ascii=False), encoding="utf-8")
    print("TP3 EX4 Item A concluido em:", OUT)


if __name__ == "__main__":
    main()
    print("TP3 EX4 Item A concluido em:", OUT)