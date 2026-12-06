"""Exemplo 09 — Detectar pessoas, bicicletas, carros, motos, ônibus e caminhões."""
import cv2
import torch
from ultralytics import YOLO

frame=cv2.imread("frame_camera.png")
if frame is None: raise SystemExit("Forneça frame_camera.png.")
model=YOLO("yolov8n.pt")
device=0 if torch.cuda.is_available() else "cpu"
ids=[0,1,2,3,5,7]
result=model.predict(frame,classes=ids,conf=.25,imgsz=416,device=device,verbose=False)[0]
annotated=result.plot()
cv2.imwrite("yolo_trafego.png",annotated)
for box in result.boxes:
    cls=int(box.cls[0]); conf=float(box.conf[0]); xyxy=box.xyxy[0].tolist()
    print(model.names[cls],f"conf={conf:.2f}",[round(v,1) for v in xyxy])
