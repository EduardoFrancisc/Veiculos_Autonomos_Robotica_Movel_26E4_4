"""
EXEMPLO — Malha aberta versus malha fechada

OBJETIVO DIDÁTICO
Comparar uma planta simples sem realimentação e com realimentação proporcional,
observando a diferença entre aplicar um comando fixo e corrigir o erro medido.

COMO FUNCIONA
O modelo representa um veículo simplificado cuja posição lateral muda conforme o comando
de direção. A simulação aplica uma perturbação e compara a resposta sem correção com a
resposta que mede o erro e ajusta o comando.

IMPORTÂNCIA NA DIREÇÃO AUTÔNOMA
A manutenção de faixa depende de realimentação: o sistema mede onde está o veículo,
compara com o centro desejado e corrige a direção.

COMO EXECUTAR
python exemplos/01_malha_aberta_fechada.py
"""

import numpy as np
import matplotlib.pyplot as plt

dt = 0.05
tempo = np.arange(0, 12, dt)
erro_aberto = np.zeros_like(tempo)
erro_fechado = np.zeros_like(tempo)
kp = 1.2

for k in range(1, len(tempo)):
    perturbacao = 0.25 if 3.0 <= tempo[k] <= 5.0 else 0.0
    erro_aberto[k] = erro_aberto[k-1] + dt * perturbacao
    comando = -kp * erro_fechado[k-1]
    erro_fechado[k] = erro_fechado[k-1] + dt * (perturbacao + comando)

plt.figure(figsize=(9,4))
plt.plot(tempo, erro_aberto, label="Malha aberta")
plt.plot(tempo, erro_fechado, label="Malha fechada (P)")
plt.axhline(0, color="black", linewidth=.8)
plt.xlabel("Tempo (s)"); plt.ylabel("Desvio lateral (m)")
plt.title("Malha aberta versus malha fechada")
plt.grid(True); plt.legend(); plt.tight_layout()
plt.savefig("resultados_ex01.png", dpi=150); plt.show()
