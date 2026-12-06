from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

def main():
    candidates = [RESULTS / "demonstrations_human.npz", RESULTS / "demonstrations_expert.npz"]
    path = next((p for p in candidates if p.exists()), None)
    if path is None:
        raise FileNotFoundError("Execute o exemplo 07 (demonstração humana) ou 08 (fallback heurístico).")
    data = np.load(path)
    obs, actions = data["observations"], data["actions"]
    print("Arquivo:", path.name)
    print("Observations:", obs.shape, "Actions:", actions.shape)
    print("Faixa dos valores:", float(obs.min()), float(obs.max()))
    labels, counts = np.unique(actions, return_counts=True)
    for label, count in zip(labels, counts):
        print(f"Ação {label}: {count} amostras ({100*count/len(actions):.1f}%)")
    print("A distribuição revela possíveis desequilíbrios entre as classes.")

if __name__ == "__main__":
    main()
