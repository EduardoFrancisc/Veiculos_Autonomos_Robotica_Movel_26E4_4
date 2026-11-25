"""
EXEMPLO — Anti-windup por integração condicional

OBJETIVO DIDÁTICO
Comparar a integração contínua com a integração condicional, que interrompe a acumulação
quando a saída satura na direção errada.

COMO FUNCIONA
O código calcula o comando P+I, limita a saída a [-1,1] e só atualiza a integral quando
o comando não está saturado ou quando o erro ajuda a sair da saturação.

IMPORTÂNCIA NA DIREÇÃO AUTÔNOMA
É uma estratégia simples para evitar que o integrador acumule valores que o atuador não
pode executar.

COMO EXECUTAR
python exemplos/07_anti_windup_comparacao.py
"""

import numpy as np
import matplotlib.pyplot as plt

dt=.05; t=np.arange(0,14,dt)
erro=np.where(t<6,2.0,-0.5)
integral_naive=np.zeros_like(t); integral_cond=np.zeros_like(t)
u_naive=np.zeros_like(t); u_cond=np.zeros_like(t)
for k in range(1,len(t)):
    integral_naive[k]=integral_naive[k-1]+erro[k]*dt
    u_naive[k]=np.clip(1.2*erro[k]+0.8*integral_naive[k],-1,1)
    tentativa=integral_cond[k-1]+erro[k]*dt
    bruto=1.2*erro[k]+0.8*tentativa
    saturado=np.clip(bruto,-1,1)
    if bruto==saturado or (bruto>1 and erro[k]<0) or (bruto<-1 and erro[k]>0):
        integral_cond[k]=tentativa
    else:
        integral_cond[k]=integral_cond[k-1]
    u_cond[k]=np.clip(1.2*erro[k]+0.8*integral_cond[k],-1,1)

plt.figure(figsize=(9,4))
plt.plot(t,u_naive,label="Integração sem proteção")
plt.plot(t,u_cond,label="Integração condicional")
plt.xlabel("Tempo (s)"); plt.ylabel("Comando limitado")
plt.title("Comparação de estratégias anti-windup")
plt.grid(True); plt.legend(); plt.tight_layout()
plt.savefig("resultados_ex07.png",dpi=150); plt.show()
