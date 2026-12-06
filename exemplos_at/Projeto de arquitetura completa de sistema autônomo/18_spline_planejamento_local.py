"""Exemplo 18 — Spline cúbica para referência suave de mudança lateral."""
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline

x=np.array([0,10,25,40],dtype=float)
y=np.array([0,0,.9,1.0],dtype=float)
curve=CubicSpline(x,y,bc_type=((1,0),(1,0)))
samples=np.linspace(0,40,200)
plt.figure(figsize=(8,4))
plt.plot(samples,curve(samples),label="referência lateral")
plt.scatter(x,y,label="pontos de controle")
plt.xlabel("distância longitudinal (m)");plt.ylabel("deslocamento lateral (larguras de faixa)")
plt.grid(True);plt.legend();plt.tight_layout();plt.savefig("spline_mudanca_faixa.png",dpi=150)
