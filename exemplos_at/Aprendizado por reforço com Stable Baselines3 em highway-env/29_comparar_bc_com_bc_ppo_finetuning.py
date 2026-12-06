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

def evaluate_policy_metrics(policy_fn, episodes=20, density=1.0, seed=1000, render_mode=None):
    """Avalia uma função obs -> ação e mede retorno, velocidade e colisões por episódio."""
    env = make_env(render_mode=render_mode, density=density)
    episode_rewards, episode_speeds, collision_flags, lengths = [], [], [], []
    for ep in range(episodes):
        obs, info = env.reset(seed=seed + ep)
        done, total_reward, speeds, collided, steps = False, 0.0, [], False, 0
        while not done:
            action = int(policy_fn(obs))
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += float(reward)
            steps += 1
            vehicle = getattr(env.unwrapped, "vehicle", None)
            if vehicle is not None:
                speeds.append(float(getattr(vehicle, "speed", 0.0)) * 3.6)
                collided = collided or bool(getattr(vehicle, "crashed", False))
            collided = collided or bool(info.get("crashed", False))
            done = bool(terminated or truncated)
        episode_rewards.append(total_reward)
        episode_speeds.append(float(np.mean(speeds)) if speeds else 0.0)
        collision_flags.append(bool(collided))
        lengths.append(steps)
    env.close()
    return {
        "episodes": int(episodes),
        "mean_reward": float(np.mean(episode_rewards)),
        "std_reward": float(np.std(episode_rewards)),
        "mean_speed_kmh": float(np.mean(episode_speeds)),
        "collision_rate_pct": float(100.0 * np.mean(collision_flags)),
        "mean_episode_steps": float(np.mean(lengths)),
        "episode_rewards": [float(x) for x in episode_rewards],
        "collision_flags": [bool(x) for x in collision_flags]
    }

import torch
from torch import nn

class BCPolicy(nn.Module):
    """MLP de Behavioral Cloning: 25 entradas, duas camadas ocultas e cinco logits de ação."""
    def __init__(self, input_dim=25, hidden=64, action_dim=5):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.fc3 = nn.Linear(hidden, action_dim)
        self.activation = nn.ReLU()

    def forward(self, x):
        x = self.activation(self.fc1(x))
        x = self.activation(self.fc2(x))
        return self.fc3(x)

def load_bc(checkpoint_path=None, device="cpu"):
    """Carrega o checkpoint BC salvo pelo exemplo 10."""
    path = Path(checkpoint_path) if checkpoint_path else MODELS / "bc_highway.pt"
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint BC não encontrado: {path}. Execute primeiro o exemplo 10.")
    checkpoint = torch.load(path, map_location=device)
    model = BCPolicy(checkpoint["input_dim"], checkpoint["hidden"], checkpoint["action_dim"]).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint

def bc_action(model, obs, device="cpu"):
    """Transforma a observação em tensor e seleciona a ação de maior logit."""
    x = torch.as_tensor(np.asarray(obs, dtype=np.float32).reshape(1, -1), device=device)
    with torch.no_grad():
        return int(model(x).argmax(dim=1).item())

from stable_baselines3 import PPO
import matplotlib.pyplot as plt

def main():
    bc,_=load_bc()
    before=evaluate_policy_metrics(lambda obs:bc_action(bc,obs),episodes=20,seed=9000)
    path=MODELS/"ppo_bc_finetuned.zip"
    if not path.exists(): raise FileNotFoundError("Execute primeiro o exemplo 28.")
    tuned=PPO.load(path)
    after=evaluate_policy_metrics(lambda obs:int(tuned.predict(obs,deterministic=True)[0]),episodes=20,seed=9000)
    print("BC:",{k:v for k,v in before.items() if k not in ("episode_rewards","collision_flags")})
    print("BC→PPO:",{k:v for k,v in after.items() if k not in ("episode_rewards","collision_flags")})
    labels=["BC","BC→PPO"]
    rewards=[before["mean_reward"],after["mean_reward"]]
    collisions=[before["collision_rate_pct"],after["collision_rate_pct"]]
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    axes[0].bar(labels,rewards);axes[0].set_title("Recompensa média")
    axes[1].bar(labels,collisions);axes[1].set_title("Episódios com colisão (%)")
    fig.tight_layout();fig.savefig(RESULTS/"bc_vs_bc_ppo.png",dpi=160);plt.show()
    save_json(RESULTS/"bc_vs_bc_ppo_metrics.json",{"BC":before,"BC_PPO":after})
    print("A melhora não é garantida: deve ser demonstrada pelos resultados medidos.")

if __name__=="__main__":
    main()
