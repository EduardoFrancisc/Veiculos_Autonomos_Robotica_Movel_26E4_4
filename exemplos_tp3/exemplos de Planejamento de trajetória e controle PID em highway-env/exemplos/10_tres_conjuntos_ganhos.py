"""
EXEMPLO — Comparação inicial de três conjuntos de ganhos

OBJETIVO DIDÁTICO
Comparar três combinações de Kp, Ki e Kd em uma mesma planta e selecionar uma
configuração por métricas objetivas.

COMO FUNCIONA
Cada conjunto de ganhos controla a mesma planta, partindo do mesmo erro inicial. O
programa calcula erro absoluto médio, máximo e desvio padrão, permitindo comparar
rapidez, overshoot e estabilidade.

IMPORTÂNCIA NA DIREÇÃO AUTÔNOMA
A sintonia deve ser documentada e comparável: muda-se um conjunto de ganhos por vez,
mantendo cenário, perturbação e duração iguais.

COMO EXECUTAR
python exemplos/10_tres_conjuntos_ganhos.py
"""

import numpy as np
import matplotlib.pyplot as plt

dt=.05; t=np.arange(0,10,dt)
configuracoes={"Conservador":(.35,.00,.10),"Equilibrado":(.75,.04,.22),"Agressivo":(1.25,.08,.32)}
resultados=[]
plt.figure(figsize=(9,4))
for nome,(kp,ki,kd) in configuracoes.items():
    y=np.zeros_like(t); integral=0; anterior=-1
    for k in range(1,len(t)):
        erro=-y[k-1]; integral+=erro*dt
        derivada=(erro-anterior)/dt
        u=np.clip(kp*erro+ki*integral+kd*derivada,-1,1)
        y[k]=y[k-1]+dt*(1.6*u-.5*y[k-1])
        anterior=erro
    resultados.append((nome,np.mean(np.abs(y)),np.max(np.abs(y)),np.std(y)))
    plt.plot(t,y,label=nome)
plt.xlabel("Tempo (s)"); plt.ylabel("Erro")
plt.title("Três sintonias de PID"); plt.grid(True); plt.legend(); plt.tight_layout()
plt.savefig("resultados_ex10.png",dpi=150); plt.show()
print("Configuração | MAE | máximo | desvio padrão")
for linha in resultados: print(linha)
