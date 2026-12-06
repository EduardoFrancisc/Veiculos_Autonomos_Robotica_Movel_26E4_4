from pathlib import Path
import json, time
import numpy as np
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader

ROOT = Path(__file__).resolve().parents[1]
RESULTS, MODELS = ROOT/"results", ROOT/"models"
MODELS.mkdir(exist_ok=True)
class BCPolicy(nn.Module):
    """Rede compatível com a parte de ator da MLP usada no PPO deste laboratório."""
    def __init__(self, input_dim=25, hidden=64, action_dim=5):
        super().__init__()
        self.fc1, self.fc2, self.fc3 = nn.Linear(input_dim,hidden), nn.Linear(hidden,hidden), nn.Linear(hidden,action_dim)
        self.relu = nn.ReLU()
    def forward(self,x):
        return self.fc3(self.relu(self.fc2(self.relu(self.fc1(x)))))

def main():
    path = RESULTS/"demonstrations_human.npz"
    if not path.exists():
        path = RESULTS/"demonstrations_expert.npz"
        print("Dataset humano não encontrado; usando fallback heurístico.")
    if not path.exists():
        raise FileNotFoundError("Execute primeiro o exemplo 07 ou 08.")
    data=np.load(path)
    X=data["observations"].astype(np.float32).reshape(len(data["actions"]),-1)
    y=data["actions"].astype(np.int64)
    rng=np.random.default_rng(42); order=rng.permutation(len(y))
    split=max(1,int(0.8*len(y))); tr,va=order[:split],order[split:]
    train=DataLoader(TensorDataset(torch.tensor(X[tr]),torch.tensor(y[tr])),batch_size=128,shuffle=True)
    model=BCPolicy(X.shape[1],64,5)
    optimizer=torch.optim.Adam(model.parameters(),lr=1e-3)
    criterion=nn.CrossEntropyLoss()
    start=time.perf_counter()
    for epoch in range(30):
        model.train(); losses=[]
        for xb,yb in train:
            optimizer.zero_grad(); logits=model(xb); loss=criterion(logits,yb)
            loss.backward(); optimizer.step(); losses.append(float(loss.item()))
        model.eval()
        with torch.no_grad():
            if len(va):
                pred=model(torch.tensor(X[va])).argmax(1).numpy()
                val_acc=float(np.mean(pred==y[va]))
            else: val_acc=float("nan")
        print(f"Época {epoch+1:02d}/30 | loss={np.mean(losses):.4f} | val_acc={val_acc:.3f}")
    elapsed=time.perf_counter()-start
    torch.save({"state_dict":model.state_dict(),"input_dim":X.shape[1],"hidden":64,"action_dim":5,
                "action_names":["LANE_LEFT","IDLE","LANE_RIGHT","FASTER","SLOWER"],
                "observation_features":["presence","x","y","vx","vy"],"observation_vehicles":5,
                "activation":"ReLU","dataset":path.name},MODELS/"bc_highway.pt")
    (RESULTS/"bc_training_metadata.json").write_text(json.dumps({"training_seconds":elapsed,"samples":len(y),"epochs":30},indent=2),encoding="utf-8")
    print("BC salvo em models/bc_highway.pt | tempo:",round(elapsed,2),"s")

if __name__=="__main__":
    main()
