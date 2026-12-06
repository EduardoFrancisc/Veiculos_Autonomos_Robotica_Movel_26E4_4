from pathlib import Path
from stable_baselines3.common.monitor import Monitor
from torch import nn
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CallbackList, EvalCallback
import json, time
import numpy as np
import gymnasium as gym
import highway_env
import torch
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


# ---- Blocos 11 (parte BC) ----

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

# ---- Fine-tuning (ex. 28) ----
def transfer_actor_weights(bc_model, ppo_model):
    """Copia as duas camadas ocultas e a camada de logits do BC para o ator PPO."""
    actor_linears=[m for m in ppo_model.policy.mlp_extractor.policy_net if isinstance(m,nn.Linear)]
    if len(actor_linears)!=2:
        raise RuntimeError(f"Esperadas 2 camadas ocultas no ator PPO; encontradas {len(actor_linears)}.")
    with torch.no_grad():
        for dst,src in zip(actor_linears,[bc_model.fc1,bc_model.fc2]):
            if dst.weight.shape != src.weight.shape:
                raise RuntimeError("Arquiteturas incompatíveis: dimensões das camadas ocultas diferem.")
            dst.weight.copy_(src.weight); dst.bias.copy_(src.bias)
        if ppo_model.policy.action_net.weight.shape != bc_model.fc3.weight.shape:
            raise RuntimeError("Dimensão de saída BC/PPO incompatível.")
        ppo_model.policy.action_net.weight.copy_(bc_model.fc3.weight)
        ppo_model.policy.action_net.bias.copy_(bc_model.fc3.bias)


# ---- Fine-tuning BC->PPO, avaliacao RL e metricas (ex.s 20, 28 e 29) ----
ITEM_A = ROOT.parent / "Item_a"


class ProgressCallback:
    """Callback SB3 que imprime progresso (steps, % e ETA) durante o treino."""

    def __init__(self, total_steps, tag, every=1_000):
        from stable_baselines3.common.callbacks import BaseCallback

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

def sb3_policy(model):
    return lambda obs: int(model.predict(obs, deterministic=True)[0])

def metadata_time(name, results_dir=None):
    """Tempo de treino gravado no JSON de metadados (ou None)."""
    folder = Path(results_dir) if results_dir else RESULTS
    for filename in (f"{name.lower()}_training_metadata.json",
                     f"{name.lower()}_metadata.json"):
        path = folder / filename
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8")).get("training_seconds")
    return None

def best_rl_path(tag="PPO"):
    """Melhor checkpoint do Item A: logs/<tag>/best, senao models/<tag>_highway_final."""
    best = ITEM_A / "logs" / tag / "best" / "best_model.zip"
    if best.exists():
        return best
    final = ITEM_A / "models" / f"{tag.lower()}_highway_final.zip"
    return final if final.exists() else best

def train_finetune_bc_ppo(bc_model, total_steps=50_000, tag="BC_PPO",
                          eval_freq=5_000, device="cpu"):
    """Fine-tuning BC->PPO (ex. 28): transfere o ator BC e treina 50k steps."""


    env = make_env(monitor=True)
    eval_env = make_env(monitor=True)
    callback = CallbackList([
        EvalCallback(eval_env, best_model_save_path=str(LOGS / tag / "best"),
                     log_path=str(LOGS / tag), eval_freq=eval_freq,
                     n_eval_episodes=5, deterministic=True, render=False, verbose=1),
        ProgressCallback(total_steps, tag).callback,
    ])
    ppo = PPO("MlpPolicy", env, learning_rate=3e-4, n_steps=1024, batch_size=64,
              gamma=0.99,
              policy_kwargs={"net_arch": {"pi": [64, 64], "vf": [64, 64]},
                             "activation_fn": nn.ReLU},
              seed=42, verbose=1, device=device,
              tensorboard_log=str(LOGS / "tensorboard"))
    transfer_actor_weights(bc_model, ppo)
    print("Pesos do ator BC transferidos para o ator PPO; critico inicializado separadamente.")
    start = time.perf_counter()
    ppo.learn(total_timesteps=total_steps, callback=callback, tb_log_name=tag)
    elapsed = time.perf_counter() - start
    ppo.save(MODELS / "ppo_bc_finetuned")
    save_json(RESULTS / "bc_ppo_finetuning_metadata.json",
              {"additional_timesteps": total_steps, "training_seconds": elapsed,
               "initialization": "BC actor weights",
               "critic": "random initialization then PPO training",
               "device": str(ppo.device)})
    env.close()
    eval_env.close()
    print(f"Fine-tuning concluido em {elapsed / 60:.2f} minutos.")
    return ppo, elapsed

def load_curve(tag):
    """Le timesteps e recompensa media do EvalCallback de `tag`."""
    path = LOGS / tag / "evaluations.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path} nao existe. Treine primeiro.")
    data = np.load(path)
    return data["timesteps"], data["results"].mean(axis=1)

def plot_finetune_curve(out_path):
    """Curva de recompensa do fine-tuning BC->PPO."""
    matplotlib.use("Agg")

    t, r = load_curve("BC_PPO")
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(t, r, label="BC->PPO (fine-tuning)", linewidth=2)
    ax.set_xlabel("Timesteps de treinamento")
    ax.set_ylabel("Recompensa media na avaliacao")
    ax.set_title("Fine-tuning BC->PPO - curva de recompensa (50k steps)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path

def plot_bc_vs_tuned(before, after, out_path):
    """Barras BC vs. BC->PPO: recompensa e colisoes (estilo ex. 29)."""
    matplotlib.use("Agg")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    labels = ["BC", "BC->PPO"]
    axes[0].bar(labels, [before["mean_reward"], after["mean_reward"]])
    axes[0].set_title("Recompensa media")
    axes[1].bar(labels, [before["collision_rate_pct"], after["collision_rate_pct"]])
    axes[1].set_title("Episodios com colisao (%)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def _fmt_tempo(valor):
    """Formata tempo de treino em segundos (com horas quando > 1 h)."""
    try:
        s = float(valor)
    except (TypeError, ValueError):
        return "NA"
    if s >= 3600:
        return f"{s:.0f} s ({s / 3600:.1f} h)"
    return f"{s:.2f} s" if s < 60 else f"{s:.0f} s"


def plot_comparative_table(rows, out_path):
    """Tabela comparativa BC vs. RL renderizada com matplotlib (plt.table)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import textwrap

    colunas = ["Modelo", "Recompensa\nmedia", "Taxa de\ncolisoes (%)",
               "Velocidade\nmedia (km/h)", "Tempo de\ntreinamento",
               "Complexidade de\nimplementacao"]
    dados = []
    for r in rows:
        dados.append([
            str(r["modelo"]),
            f"{float(r['recompensa_media']):.4f}",
            f"{float(r['taxa_colisao_pct']):.2f}",
            f"{float(r['velocidade_media_kmh']):.3f}",
            _fmt_tempo(r.get("tempo_treinamento_s")),
            "\n".join(textwrap.wrap(str(r["complexidade"]), width=26)),
        ])

    fig, ax = plt.subplots(figsize=(14, 3.4 + 0.7 * len(dados)))
    ax.axis("off")
    ax.set_title("Tabela comparativa - BC vs. RL (PPO) no highway-v0",
                 fontsize=13, pad=14)
    tabela = ax.table(cellText=dados, colLabels=colunas, loc="center",
                      cellLoc="center",
                      colWidths=[0.10, 0.13, 0.13, 0.15, 0.17, 0.32])
    tabela.auto_set_font_size(False)
    tabela.set_fontsize(9.5)
    tabela.scale(1.0, 1.8)
    for (i, j), cell in tabela.get_celld().items():
        if i == 0:
            cell.set_facecolor("#2A9D8F")
            cell.set_text_props(color="white", weight="bold")
        elif i % 2 == 0:
            cell.set_facecolor("#E8F4F3")
        else:
            cell.set_facecolor("white")
        cell.set_edgecolor("#BFBFBF")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path

