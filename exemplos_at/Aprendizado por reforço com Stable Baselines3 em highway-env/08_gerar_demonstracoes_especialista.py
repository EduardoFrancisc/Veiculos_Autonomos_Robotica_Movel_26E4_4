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

def expert_action(obs):
    """Especialista heurístico simples: reduz diante de veículo próximo e acelera se a via estiver livre."""
    vehicles = np.asarray(obs, dtype=np.float32)
    others = vehicles[1:]
    present = others[others[:, 0] > 0.5]
    ahead_same_lane = present[(present[:, 1] > 0.0) & (np.abs(present[:, 2]) < 0.035)]
    if len(ahead_same_lane) and float(np.min(ahead_same_lane[:, 1])) < 0.22:
        return 4  # SLOWER
    ego_speed_normalized = float(vehicles[0, 3])
    if ego_speed_normalized < 0.80:
        return 3  # FASTER
    return 1  # IDLE

def main():
    env = make_env()
    observations, actions = [], []
    obs, info = env.reset(seed=42)
    episodes, done = 30, False
    finished = 0
    while finished < episodes:
        action = expert_action(obs)
        observations.append(np.asarray(obs, dtype=np.float32).copy())
        actions.append(action)
        obs, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            finished += 1
            obs, info = env.reset(seed=42 + finished)
    env.close()
    np.savez_compressed(RESULTS / "demonstrations_expert.npz",
                        observations=np.asarray(observations, dtype=np.float32),
                        actions=np.asarray(actions, dtype=np.int64))
    print("Dataset heurístico salvo. Amostras:", len(actions))
    print("ATENÇÃO: é um fallback sintético gerado por regras, não substitui demonstrações humanas do aluno.")

if __name__ == "__main__":
    main()
