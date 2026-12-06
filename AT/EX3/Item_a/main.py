from pathlib import Path
import utils

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "resultados" / "main"
OUT.mkdir(parents=True, exist_ok=True)

def main():
    # 1. Ambiente: observacao cinematica (5 veiculos) e 5 acoes discretas.
    env = utils.make_env()
    obs, info = env.reset(seed=42)
    print("Observacao:", obs.shape, obs.dtype, "| acoes:", env.action_space.n)
    env.close()

    # 2. Curvas de recompensa sobrepostas (a partir dos logs do EvalCallback).
    print("Grafico salvo:", utils.plot_reward_curves(OUT / "ppo_vs_dqn_reward.png"))

    # 3. Avaliacao em 20 episodios dos modelos ja treinados.
    utils.avaliar_modelos(episodes=20, seed=4000)

    # 4. Conclusao sobre convergencia.
    conv = utils.convergencia()
    print("Convergencia (90% do melhor):", conv)
    if "PPO" in conv and "DQN" in conv:
        mais_rapido = "PPO" if conv["PPO"]["timestep"] <= conv["DQN"]["timestep"] else "DQN"
        print(f"Converge mais rapido: {mais_rapido}")
    print("AT EX3 Item A concluido em:", OUT)


if __name__ == "__main__":
    main()
    print("AT EX3 Item A concluido em:", OUT)
