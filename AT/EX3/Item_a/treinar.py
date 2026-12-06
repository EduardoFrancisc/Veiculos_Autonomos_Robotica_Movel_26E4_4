import argparse
import utils

def main():
    parser = argparse.ArgumentParser(description="Treina PPO e DQN na CPU.")
    parser.add_argument("--steps", type=int, default=100_000)
    parser.add_argument("--eval-freq", type=int, default=5_000)
    args = parser.parse_args()

    device = "cpu"
    print("Treinando em CPU (sem CUDA; placa AMD).")

    _, t_ppo = utils.train_ppo(args.steps, tag="PPO", eval_freq=args.eval_freq,
                              device=device)
    print(f"PPO concluido em {t_ppo / 60:.2f} minutos.")
    _, t_dqn = utils.train_dqn(args.steps, tag="DQN", eval_freq=args.eval_freq,
                              device=device)
    print(f"DQN concluido em {t_dqn / 60:.2f} minutos.")
    print("Modelos salvos em:", utils.MODELS)


if __name__ == "__main__":
    main()
