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

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback

def run_variant(name,high_speed,collision,steps=15000):
    env=make_env(monitor=True)
    eval_env=make_env(monitor=True)
    # A configuração de recompensa altera os incentivos, não a física do ambiente.
    env.unwrapped.config["high_speed_reward"]=high_speed
    env.unwrapped.config["collision_reward"]=collision
    eval_env.unwrapped.config["high_speed_reward"]=high_speed
    eval_env.unwrapped.config["collision_reward"]=collision
    cb=EvalCallback(eval_env,log_path=str(LOGS/name),best_model_save_path=str(LOGS/name/"best"),
                    eval_freq=5000,n_eval_episodes=5,verbose=0)
    model=PPO("MlpPolicy",env,policy_kwargs={"net_arch":{"pi":[64,64],"vf":[64,64]}},
              seed=42,verbose=0)
    start=time.perf_counter(); model.learn(steps,callback=cb); elapsed=time.perf_counter()-start
    model.save(MODELS/f"{name.lower()}_ppo")
    env.close(); eval_env.close()
    return elapsed

def main():
    for name,hs,cr in [("reward_balanced",0.4,-1.0),("reward_speed_emphasis",0.8,-1.0)]:
        elapsed=run_variant(name,hs,cr)
        print(name,"tempo",round(elapsed,1),"s")
    print("Compare retorno, velocidade e colisões: aumentar velocidade sem ponderar segurança pode piorar o risco.")

if __name__=="__main__":
    main()
