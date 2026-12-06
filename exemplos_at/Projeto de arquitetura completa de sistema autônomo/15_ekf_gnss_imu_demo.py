"""Exemplo 15 — EKF simplificado para fundir posição GNSS e aceleração IMU."""
import numpy as np

dt=.1
x=np.array([[0.0],[0.0],[0.0],[0.0]])  # x,y,vx,vy
P=np.eye(4)*1.0
F=np.array([[1,0,dt,0],[0,1,0,dt],[0,0,1,0],[0,0,0,1]])
H=np.array([[1,0,0,0],[0,1,0,0]])
Q=np.eye(4)*.02
R=np.eye(2)*.5
for k in range(10):
    ax,ay=.2,0.0
    B=np.array([[.5*dt*dt,0],[0,.5*dt*dt],[dt,0],[0,dt]])
    x=F@x+B@np.array([[ax],[ay]])
    P=F@P@F.T+Q
    z=np.array([[k*.12+np.random.normal(0,.2)],[np.random.normal(0,.2)]])
    innovation=z-H@x
    S=H@P@H.T+R
    K=P@H.T@np.linalg.inv(S)
    x=x+K@innovation
    P=(np.eye(4)-K@H)@P
    print(k,"pose estimada",x[:2,0].round(2))
