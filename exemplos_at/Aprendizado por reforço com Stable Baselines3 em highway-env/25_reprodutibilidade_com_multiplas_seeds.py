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

from stable_baselines3 import PPO
from torch import nn

def main():
    rows=[]
    for seed in (11,22,33):
        env=make_env(monitor=True)
        model=PPO("MlpPolicy",env,n_steps=1024,batch_size=64,
                  policy_kwargs={"net_arch":{"pi":[64,64],"vf":[64,64]},"activation_fn":nn.ReLU},
                  seed=seed,verbose=0)
        start=time.perf_counter(); model.learn(10000); elapsed=time.perf_counter()-start
        m=evaluate_policy_metrics(lambda obs:int(model.predict(obs,deterministic=True)[0]),episodes=5,seed=seed+100)
        rows.append({"seed":seed,"reward":m["mean_reward"],"collision_rate_pct":m["collision_rate_pct"],"training_seconds":elapsed})
        env.close()
    for row in rows: print(row)
    save_json(RESULTS/"seed_robustness.json",rows)
    print("Uma única seed não caracteriza robustez; compare média e dispersão entre execuções.")

if __name__=="__main__":
    main()
