"""
EXEMPLO — Tempo de amostragem e atualização do PID

OBJETIVO DIDÁTICO
Investigar a influência do intervalo dt e da frequência de atualização sobre a resposta
de um controlador digital.

COMO FUNCIONA
Duas simulações usam o mesmo ganho, mas intervalos de amostragem diferentes. O dt é
passado explicitamente à chamada do PID, fazendo a integração e a derivada respeitarem o
passo da simulação.

IMPORTÂNCIA NA DIREÇÃO AUTÔNOMA
Em highway-env, a política é atualizada em frequência definida na configuração. O
controlador deve usar dt coerente com essa frequência.

COMO EXECUTAR
python exemplos/09_pid_dt_amostragem.py
"""

import numpy as np
import matplotlib.pyplot as plt
from simple_pid import PID

def simular(dt):
    t=np.arange(0,8,dt)
    pid=PID(.9,.12,.06,setpoint=1,sample_time=None,output_limits=(-1,1))
    y=np.zeros_like(t)
    for k in range(1,len(t)):
        u=pid(y[k-1],dt=dt)
        y[k]=y[k-1]+dt*(1.8*u-.6*y[k-1])
    return t,y

plt.figure(figsize=(9,4))
for dt in [.02,.10,.20]:
    t,y=simular(dt); plt.plot(t,y,label=f"dt={dt:.2f}s")
plt.axhline(1,color="black",linestyle="--")
plt.xlabel("Tempo (s)"); plt.ylabel("Saída")
plt.title("Efeito do período de amostragem")
plt.grid(True); plt.legend(); plt.tight_layout()
plt.savefig("resultados_ex09.png",dpi=150); plt.show()
