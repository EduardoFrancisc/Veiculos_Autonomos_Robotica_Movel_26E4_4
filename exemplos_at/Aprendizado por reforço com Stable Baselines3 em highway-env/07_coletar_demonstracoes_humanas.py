from pathlib import Path
import json, time
import numpy as np
import gymnasium as gym
import highway_env
from stable_baselines3.common.monitor import Monitor

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
LOGS = ROOT / "logs"
RESULTS = ROOT / "results"
for folder in (MODELS, LOGS, RESULTS):
    folder.mkdir(parents=True, exist_ok=True)

def make_env(render_mode=None, traffic_vehicles=30, density=1.0, monitor=False):
    """Cria highway-v0 com observação cinemática de cinco veículos e cinco ações discretas."""
    config = {
        "observation": {
            "type": "Kinematics",
            "vehicles_count": 5,
            "features": ["presence", "x", "y", "vx", "vy"],
            "absolute": False,
            "normalize": True
        },
        "action": {"type": "DiscreteMetaAction"},
        "vehicles_count": traffic_vehicles,
        "vehicles_density": density,
        "duration": 40,
        "simulation_frequency": 15,
        "policy_frequency": 1,
        "collision_reward": -1.0,
        "high_speed_reward": 0.4,
        "right_lane_reward": 0.1,
        "lane_change_reward": 0.0,
        "reward_speed_range": [20, 30]
    }
    env = gym.make("highway-v0", config=config, render_mode=render_mode)
    return Monitor(env) if monitor else env

def save_json(path, data):
    """Salva metadados em JSON, convertendo tipos NumPy simples."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=lambda x: x.item() if hasattr(x, "item") else str(x)), encoding="utf-8")

ACTION_NAMES = {
    0: "LANE_LEFT",
    1: "IDLE",
    2: "LANE_RIGHT",
    3: "FASTER",
    4: "SLOWER"
}

import pygame

def main():
    """Registra decisões do aluno usando setas do teclado no simulador."""
    env = make_env(render_mode="human")
    obs, info = env.reset(seed=42)
    observations, actions = [], []
    running = True
    max_samples = 4000
    print("Setas: esquerda=mudar faixa à esquerda; direita=mudar à direita;")
    print("cima=acelerar; baixo=reduzir; sem tecla=manter. ESC encerra e salva.")
    while running and len(actions) < max_samples:
        env.render()
        action = 1
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                running = False
        keys = pygame.key.get_pressed()
        if keys[pygame.K_LEFT]:
            action = 0
        elif keys[pygame.K_RIGHT]:
            action = 2
        elif keys[pygame.K_UP]:
            action = 3
        elif keys[pygame.K_DOWN]:
            action = 4
        observations.append(np.asarray(obs, dtype=np.float32).copy())
        actions.append(action)
        obs, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            obs, info = env.reset()
        if len(actions) % 100 == 0:
            print("Amostras registradas:", len(actions))
    env.close()
    if not actions:
        print("Nenhuma amostra foi registrada.")
        return
    np.savez_compressed(RESULTS / "demonstrations_human.npz",
                        observations=np.asarray(observations, dtype=np.float32),
                        actions=np.asarray(actions, dtype=np.int64))
    print("Dataset humano salvo em:", RESULTS / "demonstrations_human.npz")
    print("Shape:", np.asarray(observations).shape, "Ações:", np.asarray(actions).shape)
    print("Essas são demonstrações humanas no simulador, não dados coletados em via pública.")

if __name__ == "__main__":
    main()
