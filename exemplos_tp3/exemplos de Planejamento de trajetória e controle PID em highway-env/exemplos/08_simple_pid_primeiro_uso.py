"""
EXEMPLO — Primeiro uso da biblioteca simple-pid

OBJETIVO DIDÁTICO
Criar um controlador com a biblioteca simple-pid e aplicá-lo a uma planta didática de
primeira ordem.

COMO FUNCIONA
O objeto PID recebe Kp, Ki, Kd, setpoint, tempo de amostragem e limites de saída. A cada
iteração recebe a variável medida e devolve o comando de controle.

IMPORTÂNCIA NA DIREÇÃO AUTÔNOMA
A biblioteca simplifica a implementação, mas os conceitos de sinal de erro, saturação,
tempo de amostragem e sintonia continuam sob responsabilidade do projetista.

COMO EXECUTAR
python exemplos/08_simple_pid_primeiro_uso.py
"""

import numpy as np
import matplotlib.pyplot as plt
from simple_pid import PID

dt=.05; t=np.arange(0,10,dt)
pid=PID(1.2,.15,.08,setpoint=1.0,sample_time=None,output_limits=(-1,1))
y=np.zeros_like(t); u=np.zeros_like(t)
for k in range(1,len(t)):
    u[k]=pid(y[k-1],dt=dt)
    y[k]=y[k-1]+dt*(2.0*u[k]-0.8*y[k-1])

plt.figure(figsize=(9,4))
plt.plot(t,y,label="Saída da planta")
plt.axhline(1,color="black",linestyle="--",label="Setpoint")
plt.xlabel("Tempo (s)"); plt.ylabel("Variável controlada")
plt.title("Exemplo de uso do simple-pid")
plt.grid(True); plt.legend(); plt.tight_layout()
plt.savefig("resultados_ex08.png",dpi=150); plt.show()
