"""Exemplo 08 — Carregar e aquecer YOLOv8n antes da medição."""
import cv2
import numpy as np
import torch
from ultralytics import YOLO

device = 0 if torch.cuda.is_available() else "cpu"
model = YOLO("yolov8n.pt")
dummy = np.zeros((360,640,3),dtype=np.uint8)
model.predict(dummy, imgsz=416, device=device, verbose=False)
print("YOLOv8n carregado e aquecido.")
print("Dispositivo:", "CUDA" if device == 0 else "CPU")
print("Classes disponíveis:", model.names)
