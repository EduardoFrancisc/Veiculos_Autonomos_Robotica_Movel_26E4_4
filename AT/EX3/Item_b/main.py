from pathlib import Path
from stable_baselines3 import PPO
import argparse
import csv
import utils

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "resultados" / "main"
OUT.mkdir(parents=True, exist_ok=True)
SEED_EVAL = 5000


def _linha(name, m, seconds, complexity):
    return {
        "modelo": name,
        "recompensa_media": round(m["mean_reward"], 4),
        "taxa_colisao_pct": round(m["collision_rate_pct"], 2),
        "velocidade_media_kmh": round(m["mean_speed_kmh"], 3),
        "tempo_treinamento_s": (round(seconds, 2) if seconds is not None else "NA"),
        "complexidade": complexity,
    }


def salvar_tabela(linhas, path):
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0].keys()))
        w.writeheader()
        w.writerows(linhas)
    print("\nTabela comparativa:")
    for r in linhas:
        print(r)


def _resumo_curto(m):
    return {k: v for k, v in m.items()
            if k not in ("episode_rewards", "collision_flags")}


def main():
    parser = argparse.ArgumentParser(description="BC vs RL (PPO) + fine-tuning BC->PPO.")
    parser.add_argument("--finetune-steps", type=int, default=50_000)
    parser.add_argument("--retrain-finetune", action="store_true",
                        help="Forca novo fine-tuning mesmo se ja existir modelo.")
    args = parser.parse_args()

    # ---------- 1. Avaliacao BC e melhor RL (mesmas metricas/seed) ----------
    bc_model, checkpoint = utils.load_bc()
    print("Dataset de origem do BC:", checkpoint.get("dataset"))
    m_bc = utils.evaluate_policy_metrics(
        lambda obs: utils.bc_action(bc_model, obs), episodes=20, seed=SEED_EVAL)
    print("BC:", _resumo_curto(m_bc))

    path_ppo = utils.best_rl_path("PPO")
    if not path_ppo.exists():
        raise FileNotFoundError(f"Melhor RL (PPO) nao encontrado: {path_ppo}")
    ppo = PPO.load(path_ppo)
    m_rl = utils.evaluate_policy_metrics(utils.sb3_policy(ppo),
                                         episodes=20, seed=SEED_EVAL)
    print("PPO (melhor RL do Item A):", _resumo_curto(m_rl))

    # ---------- 2. Tabela comparativa ----------
    complexidade = {
        "BC": "Baixa a moderada (supervisao e dataset)",
        "PPO": "Alta (interacao e otimizacao de politica)",
        "BC_PPO": "Alta (BC + 50k steps de RL)",
    }
    tempo_bc = utils.metadata_time("bc")
    tempo_ppo = utils.metadata_time("ppo", results_dir=utils.ITEM_A / "resultados" / "main")
    linhas = [
        _linha("BC", m_bc, tempo_bc, complexidade["BC"]),
        _linha("PPO", m_rl, tempo_ppo, complexidade["PPO"]),
    ]
    salvar_tabela(linhas, OUT / "comparacao_BC_RL.csv")

    # ---------- 3. Fine-tuning BC->PPO (50k steps) ----------
    tuned_path = utils.MODELS / "ppo_bc_finetuned.zip"
    if tuned_path.exists() and not args.retrain_finetune:
        print("Fine-tuning ja existe; reutilizando (use --retrain-finetune para refazer).")
        tuned = PPO.load(tuned_path)
    else:
        tuned, _ = utils.train_finetune_bc_ppo(
            bc_model, total_steps=args.finetune_steps, tag="BC_PPO",
            eval_freq=5_000, device="cpu")
    m_tuned = utils.evaluate_policy_metrics(utils.sb3_policy(tuned),
                                            episodes=20, seed=9000)
    m_bc9000 = utils.evaluate_policy_metrics(
        lambda obs: utils.bc_action(bc_model, obs), episodes=20, seed=9000)
    print("BC (seed 9000):", _resumo_curto(m_bc9000))
    print("BC->PPO (seed 9000):", _resumo_curto(m_tuned))
    melhorou = m_tuned["mean_reward"] > m_bc9000["mean_reward"]
    print("Fine-tuning melhorou a recompensa sobre o BC?", melhorou)

    # Curva do fine-tuning + comparacao antes/depois.
    print("Curva salva:", utils.plot_finetune_curve(OUT / "curva_finetuning_bc_ppo.png"))
    print("Barras salvas:", utils.plot_bc_vs_tuned(m_bc9000, m_tuned, OUT / "bc_vs_bc_ppo.png"))

    linhas.append(_linha("BC_PPO", m_tuned,
                         utils.metadata_time("bc_ppo_finetuning"),
                         complexidade["BC_PPO"]))
    salvar_tabela(linhas, OUT / "comparacao_BC_RL.csv")
    print("Tabela (matplotlib) salva:", utils.plot_comparative_table(
        linhas, OUT / "tabela_comparativa_bc_rl.png"))
    utils.save_json(OUT / "bc_vs_bc_ppo_metrics.json",
                    {"BC": m_bc9000, "BC_PPO": m_tuned,
                     "PPO_item_a": _resumo_curto(m_rl)})

    # ---------- 4. Discussao de cenarios ----------
    discussao = """# Discussao: quando preferir BC, RL ou BC->RL?

## Behavioral Cloning (BC)
Preferivel quando ha um especialista confiavel e demonstrável (humano/perito),
quando explorar online e perigoso/caro, ou como warm start rapido e barato.
Limites: sofre de covariate shift (erros acumulam fora da distribuicao),
imita inclusive vieses do especialista e nao otimiza a recompensa de seguranca
diretamente. No TP3 Q3, o BC de regressao no MetaDrive ilustra esse papel.

## RL (PPO/DQN)
Preferivel quando existe simulador fiel e barato, recompensa bem especificada
e necessidade de superar o especialista explorando contraexemplos. Limites:
custo de interacao, instabilidade/sensibilidade a hiperparametros e risco de
otimizar a recompensa errada (reward hacking) sem restricoes de seguranca.

## Hibrido BC->PPO (fine-tuning, este item)
Combina o arranque guiado do BC (bom ponto inicial, menos exploracao aleatoria)
com o refinamento por recompensa do RL. E a escolha pratica em sistemas
autonomos reais: pre-treina com dados humanos/frota, refina em simulador/
track fechado com restricoes, e valida com metricas de seguranca antes de
qualquer iteracao em via publica. A melhora aqui e empirica: deve ser
demonstrada pelas metricas, nao pressuposta.
"""
    (OUT / "discussao_cenarios.md").write_text(discussao, encoding="utf-8")
    print(discussao)
    print("AT EX3 Item B concluido em:", OUT)


if __name__ == "__main__":
    main()
    print("AT EX3 Item B concluido em:", OUT)
