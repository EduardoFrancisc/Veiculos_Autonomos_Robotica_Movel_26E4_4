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

from torch import nn
from stable_baselines3 import PPO, DQN
from stable_baselines3.common.callbacks import EvalCallback

def train_ppo(total_steps=100_000, tag="PPO", eval_freq=5_000):
    env = make_env(monitor=True)
    eval_env = make_env(monitor=True)
    eval_env.reset(seed=2027)
    callback = EvalCallback(
        eval_env,
        best_model_save_path=str(LOGS / tag / "best"),
        log_path=str(LOGS / tag),
        eval_freq=eval_freq,
        n_eval_episodes=5,
        deterministic=True,
        render=False,
        verbose=1
    )
    model = PPO(
        "MlpPolicy", env,
        learning_rate=3e-4,
        n_steps=1024,
        batch_size=64,
        gamma=0.99,
        gae_lambda=0.95,
        ent_coef=0.01,
        policy_kwargs={"net_arch": {"pi": [64, 64], "vf": [64, 64]}, "activation_fn": nn.ReLU},
        seed=42,
        verbose=1,
        tensorboard_log=str(LOGS / "tensorboard")
    )
    start = time.perf_counter()
    model.learn(total_timesteps=total_steps, callback=callback, tb_log_name=tag)
    elapsed = time.perf_counter() - start
    model.save(MODELS / f"{tag.lower()}_highway_final")
    save_json(RESULTS / f"{tag.lower()}_training_metadata.json", {
        "algorithm": "PPO", "timesteps": total_steps, "training_seconds": elapsed,
        "seed": 42, "observation": "Kinematics(5,5)", "actions": 5
    })
    env.close(); eval_env.close()
    return model, elapsed

def train_dqn(total_steps=100_000, tag="DQN", eval_freq=5_000):
    env = make_env(monitor=True)
    eval_env = make_env(monitor=True)
    eval_env.reset(seed=2028)
    callback = EvalCallback(
        eval_env,
        best_model_save_path=str(LOGS / tag / "best"),
        log_path=str(LOGS / tag),
        eval_freq=eval_freq,
        n_eval_episodes=5,
        deterministic=True,
        render=False,
        verbose=1
    )
    model = DQN(
        "MlpPolicy", env,
        learning_rate=1e-4,
        buffer_size=50_000,
        learning_starts=1_000,
        batch_size=64,
        gamma=0.99,
        train_freq=4,
        gradient_steps=1,
        target_update_interval=1_000,
        exploration_fraction=0.30,
        exploration_final_eps=0.05,
        policy_kwargs={"net_arch": [64, 64]},
        seed=42,
        verbose=1,
        tensorboard_log=str(LOGS / "tensorboard")
    )
    start = time.perf_counter()
    model.learn(total_timesteps=total_steps, callback=callback, tb_log_name=tag)
    elapsed = time.perf_counter() - start
    model.save(MODELS / f"{tag.lower()}_highway_final")
    save_json(RESULTS / f"{tag.lower()}_training_metadata.json", {
        "algorithm": "DQN", "timesteps": total_steps, "training_seconds": elapsed,
        "seed": 42, "observation": "Kinematics(5,5)", "actions": 5
    })
    env.close(); eval_env.close()
    return model, elapsed

def main():
    model,elapsed=train_dqn(100_000,tag="DQN",eval_freq=5_000)
    print("DQN concluído em",round(elapsed/60,2),"minutos.")
    print("Melhor checkpoint:",LOGS/"DQN"/"best"/"best_model.zip")
    print("Curva de avaliação:",LOGS/"DQN"/"evaluations.npz")

if __name__=="__main__":
    main()
