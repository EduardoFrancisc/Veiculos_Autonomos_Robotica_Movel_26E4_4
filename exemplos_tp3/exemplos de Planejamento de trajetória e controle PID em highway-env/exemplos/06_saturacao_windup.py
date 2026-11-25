"""
EXEMPLO — Saturação e integral windup

OBJETIVO DIDÁTICO
Visualizar o wind-up: o integrador continua acumulando erro quando o atuador já atingiu
seu limite.

COMO FUNCIONA
O controlador pede comandos maiores do que o atuador consegue fornecer. O sinal aplicado
é limitado, mas, sem proteção, a integral continua crescendo. Quando a referência muda,
o excesso acumulado demora a desaparecer.

IMPORTÂNCIA NA DIREÇÃO AUTÔNOMA
Em um veículo, steering e aceleração têm limites físicos. A integral sem proteção pode
manter o comando saturado e provocar recuperação lenta e overshoot.

COMO EXECUTAR
python exemplos/06_saturacao_windup.py
"""

import numpy as np
import matplotlib.pyplot as plt

dt=.05; t=np.arange(0,14,dt)
erro=np.where(t<6,2.0,-0.5)
integral_sem=np.zeros_like(t); integral_lim=np.zeros_like(t)
saida_sem=np.zeros_like(t); saida_lim=np.zeros_like(t)
for k in range(1,len(t)):
    integral_sem[k]=integral_sem[k-1]+erro[k]*dt
    integral_lim[k]=np.clip(integral_lim[k-1]+erro[k]*dt,-1.0,1.0)
    saida_sem[k]=np.clip(1.2*erro[k]+0.8*integral_sem[k],-1,1)
    saida_lim[k]=np.clip(1.2*erro[k]+0.8*integral_lim[k],-1,1)

fig,ax=plt.subplots(2,1,figsize=(9,6),sharex=True)
ax[0].plot(t,integral_sem,label="Integral sem limite")
ax[0].plot(t,integral_lim,label="Integral limitada")
ax[0].set_ylabel("Integral"); ax[0].legend(); ax[0].grid(True)
ax[1].plot(t,saida_sem,label="Saída saturada")
ax[1].plot(t,saida_lim,label="Com anti-windup")
ax[1].set_ylabel("Comando"); ax[1].set_xlabel("Tempo (s)"); ax[1].legend(); ax[1].grid(True)
fig.suptitle("Efeito do integral windup"); fig.tight_layout()
plt.savefig("resultados_ex06.png",dpi=150); plt.show()
