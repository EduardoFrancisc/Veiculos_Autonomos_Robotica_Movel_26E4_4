"""Exemplo 11 — Filtro de Kalman 2D para suavizar centroide rastreado."""
import cv2
import numpy as np

kf=cv2.KalmanFilter(4,2)
kf.transitionMatrix=np.array([[1,0,1,0],[0,1,0,1],[0,0,1,0],[0,0,0,1]],np.float32)
kf.measurementMatrix=np.array([[1,0,0,0],[0,1,0,0]],np.float32)
kf.processNoiseCov=np.eye(4,dtype=np.float32)*1e-2
kf.measurementNoiseCov=np.eye(2,dtype=np.float32)*2e-1
kf.errorCovPost=np.eye(4,dtype=np.float32)
measurements=[(100,80),(104,82),(108,85),(111,88),(118,91)]
for z in measurements:
    prediction=kf.predict()
    measured=np.array([[np.float32(z[0])],[np.float32(z[1])]])
    estimate=kf.correct(measured)
    print("medida=",z,"predição=",prediction[:2,0].round(2),"estimativa=",estimate[:2,0].round(2))
