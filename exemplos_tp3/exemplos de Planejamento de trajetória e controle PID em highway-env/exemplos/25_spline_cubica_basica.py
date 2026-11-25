"""
EXEMPLO — Interpolação por spline cúbica

OBJETIVO DIDÁTICO
Construir uma curva cúbica suave entre dois pontos e visualizar a diferença em relação à
interpolação linear.

COMO FUNCIONA
A função CubicSpline recebe pontos de referência em ordem crescente e produz uma função
interpoladora. O código avalia a curva em muitos pontos e plota a trajetória resultante.

IMPORTÂNCIA NA DIREÇÃO AUTÔNOMA
Uma mudança de faixa deve ser gradual. A spline fornece uma trajetória contínua que pode
ser usada como referência para o controlador.

COMO EXECUTAR
python exemplos/25_spline_cubica_basica.py
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline

x_pontos=np.array([0.0,60.0])
y_pontos=np.array([0.0,4.0])
trajetoria=CubicSpline(x_pontos,y_pontos,bc_type=((1,0.0),(1,0.0)))
x=np.linspace(0,60,250); y=trajetoria(x)
plt.figure(figsize=(9,4))
plt.plot(x,y,label="Spline cúbica")
plt.plot(x_pontos,y_pontos,"o",label="Pontos de controle")
plt.plot(x,np.interp(x,x_pontos,y_pontos),"--",label="Interpolação linear")
plt.xlabel("Distância longitudinal x (m)"); plt.ylabel("Posição lateral y (m)")
plt.title("Mudança de faixa por spline cúbica")
plt.grid(True); plt.legend(); plt.tight_layout()
plt.savefig("resultados_ex25_spline_basica.png",dpi=150); plt.show()
