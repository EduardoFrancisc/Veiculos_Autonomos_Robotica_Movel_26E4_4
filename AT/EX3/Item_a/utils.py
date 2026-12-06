from __future__ import annotations
from pathlib import Path
from stable_baselines3.common.monitor import Monitor
from torch import nn
from stable_baselines3.common.callbacks import CallbackList, BaseCallback, EvalCallback
from stable_baselines3 import PPO, DQN
import json
import time
import numpy as np
import gymnasium as gym
import highway_env
import matplotlib
import matplotlib.pyplot as plt


try:
    gym.register_envs(highway_env)
except Exception:
    pass

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
LOGS = ROOT / "logs"
RESULTS = ROOT / "resultados" / "main"
for _folder in (MODELS, LOGS, RESULTS):
    _folder.mkdir(parents=True, exist_ok=True)

ACTION_NAMES = {
    0: "LANE_LEFT",
    1: "IDLE",
    2: "LANE_RIGHT",
    3: "FASTER",
    4: "SLOWER",
}


def make_env(render_mode=None, traffic_vehicles=30, density=1.0, monitor=False):
    """highway-v0 com observacao cinematica de 5 veiculos e 5 acoes discretas."""
    config = {
        "observation": {
            "type": "Kinematics",
            "vehicles_count": 5,
            "features": ["presence", "x", "y", "vx", "vy"],
            "absolute": False,
            "normalize": True,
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
        "reward_speed_range": [20, 30],
    }
    env = gym.make("highway-v0", config=config, render_mode=render_mode)
    return Monitor(env) if monitor else env

def save_json(path, data):
    """Salva metadados em JSON convertendo tipos NumPy simples."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False,
                   default=lambda x: x.item() if hasattr(x, "item") else str(x)),
        encoding="utf-8",
    )

class ProgressCallback:
    """Callback SB3 que imprime progresso (steps, % e ETA) durante o treino.

    Instanciado por `_progress_callback`; nao executa nada sozinho.
    """

    def __init__(self, total_steps, tag, every=1_000):
        

        class _Callback(BaseCallback):
            def __init__(self):
                super().__init__()
                self.start = None

            def _on_training_start(self):
                self.start = time.perf_counter()

            def _on_step(self):
                done = int(self.num_timesteps)
                if done % every == 0 or done >= total_steps:
                    elapsed = time.perf_counter() - self.start
                    frac = min(1.0, done / max(total_steps, 1))
                    eta = (elapsed / frac - elapsed) if frac > 0 else 0.0
                    print(f"[{tag}] {done}/{total_steps} steps ({frac:.0%}) | "
                          f"{elapsed:.0f}s decorridos | ETA ~{eta:.0f}s "
                          f"(~{eta / 60:.1f} min)", flush=True)
                return True

        self.callback = _Callback()

def _progress_callback(total_steps, tag, every=1_000):
    return ProgressCallback(total_steps, tag, every).callback

def _eval_callback(eval_env, tag, eval_freq):
    return EvalCallback(
        eval_env,
        best_model_save_path=str(LOGS / tag / "best"),
        log_path=str(LOGS / tag),
        eval_freq=eval_freq,
        n_eval_episodes=5,
        deterministic=True,
        render=False,
        verbose=1,
    )

def train_ppo(total_steps=100_000, tag="PPO", eval_freq=5_000, device="auto"):
    env = make_env(monitor=True)
    eval_env = make_env(monitor=True)
    eval_env.reset(seed=2027)
    callback = CallbackList([_eval_callback(eval_env, tag, eval_freq),
                             _progress_callback(total_steps, tag)])
    model = PPO(
        "MlpPolicy", env,
        learning_rate=3e-4, n_steps=1024, batch_size=64, gamma=0.99,
        gae_lambda=0.95, ent_coef=0.01,
        policy_kwargs={"net_arch": {"pi": [64, 64], "vf": [64, 64]},
                       "activation_fn": nn.ReLU},
        seed=42, verbose=1, device=device,
        tensorboard_log=str(LOGS / "tensorboard"),
    )
    start = time.perf_counter()
    model.learn(total_timesteps=total_steps, callback=callback, tb_log_name=tag)
    elapsed = time.perf_counter() - start
    model.save(MODELS / f"{tag.lower()}_highway_final")
    save_json(RESULTS / f"{tag.lower()}_training_metadata.json", {
        "algorithm": "PPO", "timesteps": total_steps,
        "training_seconds": elapsed, "seed": 42,
        "observation": "Kinematics(5,5)", "actions": 5,
        "device": str(model.device),
    })
    env.close()
    eval_env.close()
    return model, elapsed

def train_dqn(total_steps=100_000, tag="DQN", eval_freq=5_000, device="auto"):
    env = make_env(monitor=True)
    eval_env = make_env(monitor=True)
    eval_env.reset(seed=2028)
    callback = CallbackList([_eval_callback(eval_env, tag, eval_freq),
                             _progress_callback(total_steps, tag)])
    model = DQN(
        "MlpPolicy", env,
        learning_rate=1e-4, buffer_size=50_000, learning_starts=1_000,
        batch_size=64, gamma=0.99, train_freq=4, gradient_steps=1,
        target_update_interval=1_000, exploration_fraction=0.30,
        exploration_final_eps=0.05,
        policy_kwargs={"net_arch": [64, 64]},
        seed=42, verbose=1, device=device,
        tensorboard_log=str(LOGS / "tensorboard"),
    )
    start = time.perf_counter()
    model.learn(total_timesteps=total_steps, callback=callback, tb_log_name=tag)
    elapsed = time.perf_counter() - start
    model.save(MODELS / f"{tag.lower()}_highway_final")
    save_json(RESULTS / f"{tag.lower()}_training_metadata.json", {
        "algorithm": "DQN", "timesteps": total_steps,
        "training_seconds": elapsed, "seed": 42,
        "observation": "Kinematics(5,5)", "actions": 5,
        "device": str(model.device),
    })
    env.close()
    eval_env.close()
    return model, elapsed

def load_curve(name):
    """Le a curva de avaliacao gravada pelo EvalCallback."""
    path = LOGS / name / "evaluations.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path} nao existe. Treine {name} primeiro.")
    data = np.load(path)
    return data["timesteps"], data["results"].mean(axis=1)

def plot_reward_curves(out_path):
    
    matplotlib.use("Agg")
    t_ppo, r_ppo = load_curve("PPO")
    t_dqn, r_dqn = load_curve("DQN")
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(t_ppo, r_ppo, label="PPO", linewidth=2)
    ax.plot(t_dqn, r_dqn, label="DQN", linewidth=2)
    ax.set_xlabel("Timesteps de treinamento")
    ax.set_ylabel("Recompensa media na avaliacao")
    ax.set_title("highway-v0 - PPO versus DQN (recompensa media por episodio)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path

def evaluate_policy_metrics(policy_fn, episodes=20, density=1.0, seed=1000,
                            render_mode=None):
    """Avalia uma politica obs -> acao e mede retorno, velocidade e colisoes."""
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
        "collision_flags": [bool(x) for x in collision_flags],
    }

def sb3_policy(model):
    return lambda obs: int(model.predict(obs, deterministic=True)[0])

def avaliar_modelos(episodes=20, seed=4000):
    """Avalia os melhores checkpoints (ou finais) de PPO e DQN em N episodios."""

    results = {}
    for name, cls in (("PPO", PPO), ("DQN", DQN)):
        best = LOGS / name / "best" / "best_model.zip"
        final = MODELS / f"{name.lower()}_highway_final.zip"
        path = best if best.exists() else final
        if not path.exists():
            print("Modelo ausente:", path)
            continue
        model = cls.load(path)
        results[name] = evaluate_policy_metrics(sb3_policy(model),
                                               episodes=episodes, seed=seed)
        print(f"\n{name}")
        for k, v in results[name].items():
            if k not in ("episode_rewards", "collision_flags"):
                print(k, ":", v)
    save_json(RESULTS / "rl_evaluation_20_episodes.json", results)
    return results

def convergencia(fracao=0.9):
    """Epoca (timestep) em que cada curva atinge `fracao` do melhor valor."""
    out = {}
    for name in ("PPO", "DQN"):
        try:
            t, r = load_curve(name)
        except FileNotFoundError:
            continue
        alvo = fracao * float(np.max(r))
        idx = int(np.argmax(r >= alvo))
        out[name] = {"timestep": int(t[idx]), "reward": float(r[idx])}
    return out