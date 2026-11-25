"""
EXEMPLO — Ação proporcional-derivativa (PD)

OBJETIVO DIDÁTICO
Mostrar como a derivada reage à velocidade de variação do erro e pode amortecer
oscilações.

COMO FUNCIONA
A planta recebe uma perturbação inicial. O controlador P reage ao erro atual; o D
considera a diferença entre o erro atual e o anterior dividida pelo intervalo de tempo.
O gráfico compara P e PD.

IMPORTÂNCIA NA DIREÇÃO AUTÔNOMA
A derivada ajuda a antecipar a tendência do desvio e reduzir overshoot, mas amplifica
ruído de medição.

COMO EXECUTAR
python exemplos/04_controlador_pd.py
"""

import numpy as np
import matplotlib.pyplot as plt

dt = 0.02
t = np.arange(0, 8, dt)
curvas = {}
for nome,kd in [("P",0.0),("PD",0.65)]:
    y=np.zeros_like(t); v=0.0; erro_anterior=1.0
    for k in range(1,len(t)):
        erro=-y[k-1]
        derivada=(erro-erro_anterior)/dt
        u=1.5*erro+kd*derivada
        v += dt*(u-0.45*v)
        y[k]=y[k-1]+dt*v
        erro_anterior=erro
    curvas[nome]=y

plt.figure(figsize=(9,4))
for nome,y in curvas.items(): plt.plot(t,y,label=nome)
plt.xlabel("Tempo (s)"); plt.ylabel("Desvio (m)")
plt.title("Comparação entre P e PD")
plt.grid(True); plt.legend(); plt.tight_layout()
plt.savefig("resultados_ex04.png",dpi=150); plt.show()
