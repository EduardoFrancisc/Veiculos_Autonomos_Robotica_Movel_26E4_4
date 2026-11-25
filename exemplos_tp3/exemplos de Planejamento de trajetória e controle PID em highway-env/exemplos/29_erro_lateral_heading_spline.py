"""
EXEMPLO — Calcular erro lateral e erro de heading da spline

OBJETIVO DIDÁTICO
Calcular, em diferentes pontos da trajetória, o erro lateral e a diferença entre heading
do veículo e heading planejado.

COMO FUNCIONA
A derivada da spline fornece a inclinação local. O heading de referência é
arctan(dy/dx). O erro lateral é a diferença entre a posição do veículo e a posição
planejada; o erro angular é normalizado para evitar descontinuidades.

IMPORTÂNCIA NA DIREÇÃO AUTÔNOMA
O controlador seguidor precisa considerar posição e orientação. Um veículo pode estar
próximo da linha planejada, mas apontar para uma direção inadequada.

COMO EXECUTAR
python exemplos/29_erro_lateral_heading_spline.py
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline

spline=CubicSpline([0,70],[0,4],bc_type=((1,0.03),(1,0.0)))
x=np.linspace(0,70,150); y_ref=spline(x)
heading_ref=np.arctan(spline(x,1))
y_veiculo=y_ref+0.35*np.sin(x/12)
heading_veiculo=heading_ref+np.deg2rad(3)*np.cos(x/15)
erro_lateral=y_veiculo-y_ref
erro_heading=np.rad2deg(heading_veiculo-heading_ref)
fig,ax=plt.subplots(2,1,figsize=(9,6),sharex=True)
ax[0].plot(x,erro_lateral); ax[0].set_ylabel("Erro lateral (m)"); ax[0].grid(True)
ax[1].plot(x,erro_heading); ax[1].set_ylabel("Erro heading (graus)")
ax[1].set_xlabel("x (m)"); ax[1].grid(True)
fig.suptitle("Erros para seguimento de trajetória"); fig.tight_layout()
plt.savefig("resultados_ex29_erros_spline.png",dpi=150); plt.show()
