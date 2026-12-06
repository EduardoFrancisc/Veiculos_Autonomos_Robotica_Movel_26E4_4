from pathlib import Path
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
import time
import numpy as np
import torch
import utils

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
RESULTS = ROOT / "resultados" / "main"
MODELS.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)


def expert_action(obs):
    vehicles = np.asarray(obs, dtype=np.float32)
    others = vehicles[1:]
    present = others[others[:, 0] > 0.5]
    ahead = present[(present[:, 1] > 0.0) & (np.abs(present[:, 2]) < 0.035)]
    if len(ahead) and float(np.min(ahead[:, 1])) < 0.22:
        return 4
    if float(vehicles[0, 3]) < 0.80:
        return 3
    return 1


class BCPolicy(nn.Module):
    def __init__(self, input_dim=25, hidden=64, action_dim=5):
        super().__init__()
        self.fc1, self.fc2, self.fc3 = nn.Linear(input_dim, hidden), nn.Linear(hidden, hidden), nn.Linear(hidden, action_dim)
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.fc3(self.relu(self.fc2(self.relu(self.fc1(x)))))


def main():
    env = utils.make_env()
    observations, actions = [], []
    obs, info = env.reset(seed=42)
    finished = 0
    episodes = 30
    while finished < episodes:
        action = expert_action(obs)
        observations.append(np.asarray(obs, dtype=np.float32).copy())
        actions.append(action)
        obs, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            finished += 1
            obs, info = env.reset(seed=42 + finished)
    env.close()
    np.savez_compressed(RESULTS / "demonstrations_expert.npz",
                        observations=np.asarray(observations, dtype=np.float32),
                        actions=np.asarray(actions, dtype=np.int64))
    print("Dataset heuristico:", len(actions), "amostras")

    X = np.asarray(observations, dtype=np.float32).reshape(len(actions), -1)
    y = np.asarray(actions, dtype=np.int64)
    rng = np.random.default_rng(42)
    order = rng.permutation(len(y))
    split = max(1, int(0.8 * len(y)))
    tr, va = order[:split], order[split:]
    train = DataLoader(TensorDataset(torch.tensor(X[tr]), torch.tensor(y[tr])), batch_size=128, shuffle=True)
    model = BCPolicy(X.shape[1], 64, 5)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    start = time.perf_counter()
    for epoch in range(30):
        model.train()
        losses = []
        for xb, yb in train:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))
        model.eval()
        with torch.no_grad():
            pred = model(torch.tensor(X[va])).argmax(1).numpy() if len(va) else np.array([])
            val_acc = float(np.mean(pred == y[va])) if len(va) else float("nan")
        print(f"Epoca {epoch+1:02d}/30 | loss={np.mean(losses):.4f} | val_acc={val_acc:.3f}")
    elapsed = time.perf_counter() - start
    torch.save({"state_dict": model.state_dict(), "input_dim": X.shape[1], "hidden": 64, "action_dim": 5,
                "action_names": ["LANE_LEFT", "IDLE", "LANE_RIGHT", "FASTER", "SLOWER"],
                "observation_features": ["presence", "x", "y", "vx", "vy"],
                "observation_vehicles": 5, "activation": "ReLU", "dataset": "demonstrations_expert.npz"},
               MODELS / "bc_highway.pt")
    utils.save_json(RESULTS / "bc_training_metadata.json",
                    {"training_seconds": elapsed, "samples": len(y), "epochs": 30})
    print("BC salvo em", MODELS / "bc_highway.pt", "| tempo:", round(elapsed, 2), "s")


if __name__ == "__main__":
    main()
