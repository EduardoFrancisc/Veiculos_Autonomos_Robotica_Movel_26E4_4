"""
Avaliacao dos modelos ja treinados (PPO e DQN) no highway-v0.

Carrega os checkpoints salvos, plota as curvas de recompensa, avalia em 20
episodios e estima a convergencia. Nao treina novamente.
"""

from pathlib import Path

import utils

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "resultados" / "main"
OUT.mkdir(parents=True, exist_ok=True)


def main():
    print("Grafico salvo:", utils.plot_reward_curves(OUT / "ppo_vs_dqn_reward.png"))
    utils.avaliar_modelos(episodes=20, seed=4000)
    conv = utils.convergencia()
    print("Convergencia (90% do melhor):", conv)
    if "PPO" in conv and "DQN" in conv:
        mais_rapido = "PPO" if conv["PPO"]["timestep"] <= conv["DQN"]["timestep"] else "DQN"
        print(f"Converge mais rapido: {mais_rapido}")
    print("Avaliacao concluida em:", OUT)


if __name__ == "__main__":
    main()
