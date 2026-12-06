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

import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from torch import nn

def train(entropy,name):
    env=make_env(monitor=True); ev=make_env(monitor=True)
    cb=EvalCallback(ev,log_path=str(LOGS/name),eval_freq=5000,n_eval_episodes=5,verbose=0)
    model=PPO("MlpPolicy",env,ent_coef=entropy,n_steps=1024,batch_size=64,
              policy_kwargs={"net_arch":{"pi":[64,64],"vf":[64,64]},"activation_fn":nn.ReLU},
              seed=42,verbose=0)
    model.learn(20000,callback=cb)
    env.close(); ev.close()
    data=np.load(LOGS/name/"evaluations.npz")
    return data["timesteps"],data["results"].mean(axis=1)

def main():
    t0,r0=train(0.0,"ppo_entropy_0")
    t1,r1=train(0.02,"ppo_entropy_002")
    plt.plot(t0,r0,label="ent_coef=0.00"); plt.plot(t1,r1,label="ent_coef=0.02")
    plt.xlabel("Timesteps"); plt.ylabel("Recompensa média"); plt.title("Entropia e exploração no PPO")
    plt.legend(); plt.grid(alpha=.3); plt.tight_layout()
    plt.savefig(RESULTS/"ppo_entropy_comparison.png",dpi=160); plt.show()

if __name__=="__main__":
    main()
