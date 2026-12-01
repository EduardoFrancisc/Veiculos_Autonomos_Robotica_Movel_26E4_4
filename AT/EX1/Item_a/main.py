from dataclasses import asdict
from itertools import groupby
from pathlib import Path
import numpy as np
import utils
import csv
import json

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "resultados" / "main"
OUT.mkdir(parents=True, exist_ok=True)


def run_500(mode: str, total_steps: int = 500, seed: int = 7):
    combined_rows = []
    combined_transitions = []
    global_step = 0
    episode = 0
    while global_step < total_steps:
        env = utils.make_highway_env(vehicles=0, duration=300, seed=seed + episode)
        try:
            env.reset(seed=seed + episode)
            lead = utils.inject_deterministic_lead(env, mode=mode)
            controller = utils.HighwayFSMController(env, mode=mode, driver_available=True)
            episode_start = global_step
            print(f"[{mode}] episódio {episode + 1} iniciado no passo {episode_start}")
            while global_step < total_steps:
                utils.update_reference_lead(lead, mode, global_step - episode_start, controller.dt)
                action, row = controller.compute_action(global_step)
                _, _, terminated, truncated, _ = env.step(action)
                row.collision = bool(env.unwrapped.vehicle.crashed)
                global_step += 1
                if terminated or truncated:
                    break
            combined_rows.extend(dict(asdict(r), episode=episode + 1) for r in controller.records)
            combined_transitions.extend(dict(asdict(t), episode=episode + 1)
                                        for t in controller.transitions)
            print(f"[{mode}] episódio {episode + 1}: passos={len(controller.records)} "
                  f"transições={len(controller.transitions)} colisão={row.collision} "
                  f"total={global_step}/{total_steps}")
        finally:
            env.close()
        episode += 1
    if combined_rows:
        with (OUT / f"fsm_steps_{mode}_500.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(combined_rows[0].keys()))
            writer.writeheader()
            writer.writerows(combined_rows)
    with (OUT / f"fsm_transitions_{mode}_500.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["step", "time_s", "previous", "current", "reason", "episode"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(combined_transitions)

    print(f"[{mode}] total steps={len(combined_rows)} transicoes={len(combined_transitions)}")
    return combined_rows, combined_transitions



def run_render_feed(mode: str, steps: int = 120, seed: int = 7):
    """Grava o início do mesmo cenário e usa a frequência real de decisão."""
    import imageio.v2 as imageio

    env = utils.make_highway_env(vehicles=0, duration=140, render_mode="rgb_array", seed=seed)
    frames = []
    try:
        env.reset(seed=seed)
        lead = utils.inject_deterministic_lead(env, mode=mode)
        controller = utils.HighwayFSMController(env, mode=mode, driver_available=True)
        for step in range(steps):
            utils.update_reference_lead(lead, mode, step, controller.dt)
            action, _ = controller.compute_action(step)
            _, _, terminated, truncated, _ = env.step(action)
            frames.append(np.asarray(env.render()).copy())
            if terminated or truncated:
                break
        if frames:
            out_path = OUT / f"highway_fsm_{mode}_feed.mp4"
            imageio.mimsave(out_path, frames, fps=1 / controller.dt)
            print(f"Feed {mode} salvo com {len(frames)} quadros: {out_path}")
    finally:
        env.close()


def state_intervals(rows):
    """Cada registro ocupa um passo no intervalo semiaberto [início, fim)."""
    for (episode, state), group in groupby(rows, key=lambda row: (row["episode"], row["state"])):
        first = last = next(group)
        for last in group:
            pass
        yield episode, state, first["step"], last["step"] + 1


def plot_state_gantt(rows_by_mode, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    palette = {
        "SEGUIR_FAIXA": "#2A9D8F",
        "ULTRAPASSAR": "#E9C46A",
        "FREAR_EMERGENCIA": "#E76F51",
        "PARADO": "#6C757D",
    }

    fig, ax = plt.subplots(figsize=(12, 3.2))
    for y, rows in enumerate(rows_by_mode.values()):
        previous_episode = None
        for episode, state, start, end in state_intervals(rows):
            ax.broken_barh([(start, end - start)], (y - 0.25, 0.5),
                           facecolors=palette[state])
            if previous_episode is not None and episode != previous_episode:
                ax.vlines(start, y - 0.32, y + 0.32, color="#1F2937", linewidth=1)
            previous_episode = episode

    ax.set_xlim(0, max(len(rows) for rows in rows_by_mode.values()))
    ax.set_ylim(-0.5, len(rows_by_mode) - 0.5)
    ax.invert_yaxis()
    ax.set_yticks(range(len(rows_by_mode)), labels=list(rows_by_mode))
    ax.set_xlabel("Passo da simulação")
    ax.set_title("Diagrama de Gantt dos estados da FSM")
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=0.2)
    ax.legend(handles=[Patch(facecolor=color, label=state)
                       for state, color in palette.items()],
              loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=4, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    print("=== Execução L2 (500 passos) ===")
    rows_l2, trans_l2 = run_500("L2")

    print("\n=== Execução L3 (500 passos) ===")
    rows_l3, trans_l3 = run_500("L3")

    gantt_path = OUT / "fsm_gantt_estados_500.png"
    plot_state_gantt({"L2": rows_l2, "L3": rows_l3}, gantt_path)
    print("Gantt unico salvo:", gantt_path)

    resumo = {
        "L2": {"steps": len(rows_l2), "transicoes": len(trans_l2)},
        "L3": {"steps": len(rows_l3), "transicoes": len(trans_l3)},
    }
    (OUT / "resumo_fsm_500.json").write_text(
        json.dumps(resumo, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Resumo:", resumo)
    for mode in ("L2", "L3"):
        run_render_feed(mode)
    print("AT EX1 Item A concluido em:", OUT)


# ============================================================================
# Diferenca critica L2 vs L3 (legal e seguranca):
# L2: o condutor monitora continuamente o ambiente e e responsavel pela DDT;
#     o sistema apenas assiste (LKA+ACC). A falha humana permanece central.
#
# L3: o sistema executa a DDT dentro do ODD e o condutor atua como fallback
#     apos alerta/condicao prevista. A responsabilidade e a validacao mudam:
#     o sistema deve garantir seguranca no ODD e a interface de takeover e
#     auditavel. Mudanca automatica de faixa isolada NAO transforma L2 em L3.
# ============================================================================

if __name__ == "__main__":
    main()
