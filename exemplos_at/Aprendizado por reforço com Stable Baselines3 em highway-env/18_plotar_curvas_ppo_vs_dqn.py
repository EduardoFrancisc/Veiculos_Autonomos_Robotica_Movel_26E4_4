from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
LOGS=ROOT/"logs"; RESULTS=ROOT/"results"

def load_curve(name):
    path=LOGS/name/"evaluations.npz"
    if not path.exists(): raise FileNotFoundError(f"{path} não existe. Execute os exemplos 16 e 17.")
    data=np.load(path)
    return data["timesteps"],data["results"].mean(axis=1)

def main():
    t1,r1=load_curve("PPO"); t2,r2=load_curve("DQN")
    fig,ax=plt.subplots(figsize=(10,5))
    ax.plot(t1,r1,label="PPO",linewidth=2)
    ax.plot(t2,r2,label="DQN",linewidth=2)
    ax.set_xlabel("Timesteps de treinamento"); ax.set_ylabel("Recompensa média na avaliação")
    ax.set_title("highway-v0 — PPO versus DQN"); ax.grid(alpha=.3); ax.legend()
    fig.tight_layout(); fig.savefig(RESULTS/"ppo_vs_dqn_reward.png",dpi=160); plt.show()
    print("Figura salva em results/ppo_vs_dqn_reward.png")

if __name__=="__main__":
    main()
