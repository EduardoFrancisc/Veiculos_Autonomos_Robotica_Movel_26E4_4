"""
EXEMPLO — Ação proporcional (P)

OBJETIVO DIDÁTICO
Visualizar como a ação proporcional gera uma correção diretamente proporcional ao erro
atual.

COMO FUNCIONA
O programa cria um modelo lateral simples. Em cada instante, calcula o erro entre
posição desejada e posição atual e multiplica esse erro por Kp. O gráfico mostra como
diferentes ganhos mudam a velocidade da correção.

IMPORTÂNCIA NA DIREÇÃO AUTÔNOMA
Um Kp maior corrige mais rapidamente, mas pode produzir oscilações ou saturação quando é
excessivo.

COMO EXECUTAR
python exemplos/02_controlador_p.py
"""

import numpy as np
import matplotlib.pyplot as plt

dt = 0.05
t = np.arange(0, 8, dt)
ganhos = [0.3, 0.8, 1.6]
plt.figure(figsize=(9,4))
for kp in ganhos:
    y = np.zeros_like(t); y[0] = 1.0
    for k in range(1, len(t)):
        u = -kp * y[k-1]
        y[k] = y[k-1] + dt * (u - 0.12*y[k-1])
    plt.plot(t, y, label=f"Kp={kp}")
plt.axhline(0, color="black", linewidth=.8)
plt.xlabel("Tempo (s)"); plt.ylabel("Erro lateral (m)")
plt.title("Efeito do ganho proporcional")
plt.grid(True); plt.legend(); plt.tight_layout()
plt.savefig("resultados_ex02.png", dpi=150); plt.show()
