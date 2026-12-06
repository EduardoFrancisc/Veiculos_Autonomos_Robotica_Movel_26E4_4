from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
LOGS=ROOT/"logs"

def stable_convergence(path,window=3,tolerance=0.05):
    """Primeiro ponto em que a média móvel permanece a até 5% do melhor valor por 3 avaliações."""
    data=np.load(path); steps=data["timesteps"]; rewards=data["results"].mean(axis=1)
    smooth=np.convolve(rewards,np.ones(window)/window,mode="valid") if len(rewards)>=window else rewards
    best=float(np.max(smooth))
    threshold=best-tolerance*max(abs(best),1e-8)
    for i in range(0,len(smooth)-window+1):
        if np.all(smooth[i:i+window]>=threshold):
            return int(steps[min(i+window-1,len(steps)-1)]),best
    return None,best

def main():
    for name in ("PPO","DQN"):
        path=LOGS/name/"evaluations.npz"
        if not path.exists(): print(name,"sem avaliações"); continue
        step,best=stable_convergence(path)
        print(name,"melhor média móvel:",round(best,3),"| convergência estável:",step if step else "não atingida")
    print("Critério operacional didático, não definição universal de convergência.")

if __name__=="__main__":
    main()
