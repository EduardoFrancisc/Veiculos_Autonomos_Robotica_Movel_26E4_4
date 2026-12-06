"""Exemplo 04 — Máscara híbrida HLS/Sobel X do detector TP1."""
import cv2
import numpy as np

frame = cv2.imread("frame_camera.png")
if frame is None:
    raise SystemExit("Coloque frame_camera.png nesta pasta.")
hls = cv2.cvtColor(frame, cv2.COLOR_BGR2HLS)
l_channel, s_channel = hls[:,:,1], hls[:,:,2]
gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
norm = np.uint8(255*np.abs(sobel_x)/(np.max(np.abs(sobel_x))+1e-9))
mask_s = s_channel >= 80
mask_white = l_channel >= 165
mask_sobel = norm >= 25
combined = np.zeros_like(gray)
combined[(mask_s & (l_channel > 60)) | mask_white | (mask_sobel & (l_channel > 80))] = 255
cv2.imwrite("mask_hls_sobel.png", combined)
print("Pixels selecionados:", int(np.count_nonzero(combined)))
