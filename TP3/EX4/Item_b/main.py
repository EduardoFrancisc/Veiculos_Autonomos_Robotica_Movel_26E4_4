"""
TP3 - EX4 - Item B: Planejamento de mudanca de faixa por spline e seguimento.

Baseado nos exemplos de
"exemplos_tp3/exemplos de Planejamento de trajetoria e controle PID em highway-env"
(28, 31 e 32).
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


def criar_ambiente(veiculos=3, duracao=60, render_mode=None):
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


from scipy.interpolate import CubicSpline
from simple_pid import PID


def planejar_spline(env, comprimento=70.0):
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
        raise ValueError("Ponto final da spline deve estar a frente do veiculo.")
    m0 = float(np.tan(carro.heading))
    m1 = float(np.tan(faixa_alvo.heading_at(s0 + comprimento)))
    spline = CubicSpline([x0, x1], [y0, y1], bc_type=((1, m0), (1, m1)))
    return {"x0": x0, "x1": x1, "y0": y0, "y1": y1, "curva": spline,
            "indice_alvo": indice_alvo, "faixa_alvo": faixa_alvo, "s0": float(s0)}


def seguir_spline(env, plano, lookahead=8.0, passos=120, velocidade_alvo=20.0):
    base = env.unwrapped
    dt = 1.0 / base.config["policy_frequency"]
    pid_lateral = PID(0.10, 0.0, 0.12, setpoint=0, sample_time=None,
                      output_limits=(-0.65, 0.65))
    pid_heading = PID(0.90, 0.0, 0.08, setpoint=0, sample_time=None,
                      output_limits=(-0.55, 0.55))
    pid_velocidade = PID(0.12, 0.01, 0.005, setpoint=velocidade_alvo,
                         sample_time=None, output_limits=(-1, 1))
    xs, ys, erros, tempos = [], [], [], []
    colisao = False
    fora_pista_steps = 0
    estavel = 0
    concluiu = False
    for k in range(passos):
        carro = base.vehicle
        x, y = map(float, carro.position)
        x_ref = float(np.clip(x + lookahead, plano["x0"], plano["x1"]))
        y_ref = float(plano["curva"](x_ref))
        heading_ref = float(np.arctan(plano["curva"](x_ref, 1)))
        erro_y = y - y_ref
        erro_h = float(np.arctan2(np.sin(carro.heading - heading_ref),
                                  np.cos(carro.heading - heading_ref)))
        u_y = float(pid_lateral(erro_y, dt=dt))
        u_h = float(pid_heading(erro_h, dt=dt))
        steering = float(np.clip(u_y + u_h, -1, 1))
        aceleracao = float(pid_velocidade(carro.speed, dt=dt))
        x_proj = float(np.clip(x, plano["x0"], plano["x1"]))
        xs.append(x)
        ys.append(y)
        erros.append(abs(y - float(plano["curva"](x_proj))))
        tempos.append((k + 1) * dt)
        env.step(np.array([aceleracao, steering], dtype=np.float32))
        colisao = colisao or bool(base.vehicle.crashed)
        if not base.vehicle.on_road:
            fora_pista_steps += 1
        s_alvo, lat_alvo = plano["faixa_alvo"].local_coordinates(base.vehicle.position)
        e_alvo = float(np.arctan2(
            np.sin(base.vehicle.heading - plano["faixa_alvo"].heading_at(s_alvo)),
            np.cos(base.vehicle.heading - plano["faixa_alvo"].heading_at(s_alvo))))
        if abs(lat_alvo) < 0.30 and abs(e_alvo) < np.deg2rad(4):
            estavel += 1
        else:
            estavel = 0
        if estavel >= 3:
            concluiu = True
            break
        if base.vehicle.crashed:
            break
    return {"x": np.asarray(xs), "y": np.asarray(ys), "erro": np.asarray(erros),
            "tempo": np.asarray(tempos), "colisao": colisao,
            "fora_pista_steps": fora_pista_steps, "concluiu": concluiu,
            "duracao": len(tempos) * (1.0 / base.config["policy_frequency"])}


def main():
    env = criar_ambiente(veiculos=3, duracao=60)
    obs, info = env.reset(seed=32)
    plano = planejar_spline(env, comprimento=70)
    resultado = seguir_spline(env, plano, lookahead=8, passos=120)

    infracoes = int(resultado["colisao"]) + int(resultado["fora_pista_steps"] > 0)
    metricas = {
        "tempo_manobra_s": float(resultado["duracao"]),
        "desvio_maximo_m": float(np.max(resultado["erro"])) if len(resultado["erro"]) else float("nan"),
        "colisao": int(resultado["colisao"]),
        "passos_fora_pista": int(resultado["fora_pista_steps"]),
        "infracoes": int(infracoes),
        "concluiu": int(resultado["concluiu"]),
    }
    for chave, valor in metricas.items():
        print(f"{chave}: {valor}")

    # Grafico 2D: planejada vs executada.
    x_plan = np.linspace(plano["x0"], plano["x1"], 300)
    plt.figure(figsize=(10, 5))
    plt.plot(x_plan, plano["curva"](x_plan), "--", linewidth=2, label="Trajetoria planejada")
    plt.plot(resultado["x"], resultado["y"], linewidth=2, label="Trajetoria executada")
    plt.scatter([plano["x0"], plano["x1"]], [plano["y0"], plano["y1"]], s=35, label="Extremos")
    plt.xlabel("Posicao longitudinal x (m)")
    plt.ylabel("Posicao lateral y (m)")
    plt.title("Comparacao 2D: trajetoria planejada vs. executada")
    plt.axis("equal")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / "trajetoria_planejada_vs_executada.png", dpi=150)
    plt.close()
    print("Grafico salvo:", OUT / "trajetoria_planejada_vs_executada.png")

    with (OUT / "metricas_mudanca_faixa.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=metricas.keys())
        w.writeheader()
        w.writerow(metricas)

    # Discussao de limitacoes do planejamento local.
    discussao = (
        "O planejamento local por spline nao prevê movimentos de outros agentes. "
        "Em trafego denso, um veiculo pode interceptar a trajetoria planejada, "
        "causando colisao ou saida de pista. A ausencia de predicao temporal "
        "limita a seguranca e exige replanejamento frequente e sensores robustos."
    )
    (OUT / "discussao_planejamento_local.txt").write_text(discussao, encoding="utf-8")

    resumo = {"metricas": metricas, "faixa_alvo": list(plano["indice_alvo"])}
    (OUT / "resumo_item_b.json").write_text(
        json.dumps(resumo, indent=2, ensure_ascii=False), encoding="utf-8")
    print("TP3 EX4 Item B concluido em:", OUT)

    env.close()


if __name__ == "__main__":
    main()
    print("TP3 EX4 Item B concluido em:", OUT)