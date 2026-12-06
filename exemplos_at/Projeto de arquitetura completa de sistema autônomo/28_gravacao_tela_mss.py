"""Exemplo 28 — Gravar a tela do desktop em MP4 usando MSS e OpenCV."""
import cv2
import numpy as np
from mss import mss

fps=20
with mss() as sct:
    monitor=sct.monitors[1]
    size=(monitor["width"],monitor["height"])
    writer=cv2.VideoWriter("gravacao_tela.mp4",cv2.VideoWriter_fourcc(*"mp4v"),fps,size)
    try:
        for _ in range(200):
            frame=np.array(sct.grab(monitor))
            bgr=cv2.cvtColor(frame,cv2.COLOR_BGRA2BGR)
            writer.write(bgr)
            cv2.waitKey(1)
    finally:
        writer.release()
print("Gravação concluída. Mantenha a janela do simulador visível durante a captura.")
