"""
EXEMPLO — PID discreto implementado manualmente

OBJETIVO DIDÁTICO
Implementar a equação discreta do PID sem biblioteca, identificando os termos
proporcional, integral e derivativo.

COMO FUNCIONA
A cada passo, o programa calcula erro, acumula erro multiplicado por dt e estima a
derivada pela diferença entre amostras. A soma ponderada pelos ganhos gera o comando
aplicado à planta.

IMPORTÂNCIA NA DIREÇÃO AUTÔNOMA
Entender a implementação manual ajuda a interpretar o funcionamento de bibliotecas como
simple-pid e a diagnosticar problemas de amostragem.

COMO EXECUTAR
python exemplos/05_pid_discreto_manual.py
"""

import numpy as np
import matplotlib.pyplot as plt

dt=0.05
t=np.arange(0,10,dt)
kp,ki,kd=1.4,0.18,0.35
y=np.zeros_like(t); integral=0.0; erro_anterior=1.0
comando=np.zeros_like(t)
for k in range(1,len(t)):
    erro=-y[k-1]
    integral += erro*dt
    derivada=(erro-erro_anterior)/dt
    comando[k]=kp*erro+ki*integral+kd*derivada
    y[k]=y[k-1]+dt*(comando[k]-0.25*y[k-1])
    erro_anterior=erro

fig,ax=plt.subplots(2,1,figsize=(9,6),sharex=True)
ax[0].plot(t,y); ax[0].set_ylabel("Erro (m)"); ax[0].grid(True)
ax[1].plot(t,comando); ax[1].set_ylabel("Comando"); ax[1].set_xlabel("Tempo (s)"); ax[1].grid(True)
fig.suptitle("PID discreto implementado manualmente"); fig.tight_layout()
plt.savefig("resultados_ex05.png",dpi=150); plt.show()
