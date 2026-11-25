"""
EXEMPLO — Ação proporcional-integral (PI)

OBJETIVO DIDÁTICO
Demonstrar como a integral acumula erros passados e pode eliminar erro estacionário
causado por uma perturbação persistente.

COMO FUNCIONA
O modelo inclui uma força lateral constante que desloca o veículo. O termo P responde ao
erro presente; o termo I acumula o erro ao longo do tempo. São comparadas respostas P e
PI.

IMPORTÂNCIA NA DIREÇÃO AUTÔNOMA
A integral pode compensar pequenos vieses persistentes, como desalinhamento ou
assimetria do sistema, mas precisa de limites para não acumular excessivamente.

COMO EXECUTAR
python exemplos/03_controlador_pi.py
"""

import numpy as np
import matplotlib.pyplot as plt

dt = 0.05
t = np.arange(0, 15, dt)
disturbio = 0.18
respostas = {}
for nome, ki in [("P: Ki=0", 0.0), ("PI: Ki=0.35", 0.35)]:
    y = np.zeros_like(t); integral = 0.0
    for k in range(1, len(t)):
        erro = -y[k-1]
        integral += erro*dt
        u = 1.0*erro + ki*integral
        y[k] = y[k-1] + dt*(disturbio + u - 0.15*y[k-1])
    respostas[nome] = y

plt.figure(figsize=(9,4))
for nome,y in respostas.items(): plt.plot(t,y,label=nome)
plt.axhline(0,color="black",linewidth=.8)
plt.xlabel("Tempo (s)"); plt.ylabel("Desvio lateral (m)")
plt.title("A integral reduz erro persistente")
plt.grid(True); plt.legend(); plt.tight_layout()
plt.savefig("resultados_ex03.png",dpi=150); plt.show()
