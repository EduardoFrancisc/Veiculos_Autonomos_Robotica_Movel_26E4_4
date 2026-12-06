"""Exemplo 03 — Transformação BEV baseada no TP1; recalibrar pontos para a câmera."""
import cv2
import numpy as np

frame = cv2.imread("frame_camera.png")
if frame is None:
    raise SystemExit("Coloque um frame chamado frame_camera.png nesta pasta.")
h, w = frame.shape[:2]
src = np.float32([[.44*w,.63*h],[.56*w,.63*h],[.88*w,.94*h],[.16*w,.94*h]])
dst = np.float32([[.22*w,0],[.78*w,0],[.78*w,h],[.22*w,h]])
M = cv2.getPerspectiveTransform(src, dst)
bev = cv2.warpPerspective(frame, M, (w,h))
cv2.imwrite("bev_tp1.png", bev)
print("Matriz de homografia:\n", M)
