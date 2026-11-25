"""
EXEMPLO — Spline com condições de tangência

OBJETIVO DIDÁTICO
Investigar como as derivadas nas extremidades controlam a orientação inicial e final da
trajetória.

COMO FUNCIONA
A spline recebe derivadas de primeira ordem nas duas extremidades. Essas inclinações
podem ser interpretadas como tangentes relacionadas ao heading do veículo no início e ao
heading desejado na faixa de destino.

IMPORTÂNCIA NA DIREÇÃO AUTÔNOMA
Impor tangentes coerentes evita mudanças bruscas de orientação no início ou no fim da
manobra, melhorando a suavidade do seguimento.

COMO EXECUTAR
python exemplos/26_spline_tangentes_heading.py
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline

x_pontos=[0.0,70.0]; y_pontos=[0.0,4.0]
incl_inicio=np.tan(np.deg2rad(4.0)); incl_fim=0.0
spline=CubicSpline(x_pontos,y_pontos,bc_type=((1,incl_inicio),(1,incl_fim)))
x=np.linspace(0,70,300); y=spline(x)
heading=np.rad2deg(np.arctan(spline(x,1)))
fig,ax=plt.subplots(2,1,figsize=(9,6),sharex=True)
ax[0].plot(x,y); ax[0].set_ylabel("y (m)"); ax[0].set_title("Trajetória"); ax[0].grid(True)
ax[1].plot(x,heading); ax[1].set_ylabel("Heading (graus)")
ax[1].set_xlabel("x (m)"); ax[1].grid(True)
fig.suptitle("Efeito das condições de tangência"); fig.tight_layout()
plt.savefig("resultados_ex26_tangentes.png",dpi=150); plt.show()
