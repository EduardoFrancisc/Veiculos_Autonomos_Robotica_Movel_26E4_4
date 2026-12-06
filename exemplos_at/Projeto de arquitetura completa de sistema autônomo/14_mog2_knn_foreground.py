"""Exemplo 14 — Comparar MOG2 e KNN para foreground em câmera fixa."""
import cv2

cap=cv2.VideoCapture(0)
mog=cv2.createBackgroundSubtractorMOG2(history=300,varThreshold=25,detectShadows=True)
knn=cv2.createBackgroundSubtractorKNN(history=300,dist2Threshold=400,detectShadows=True)
while True:
    ok,frame=cap.read()
    if not ok: break
    m1=mog.apply(frame); m2=knn.apply(frame)
    cv2.imshow("MOG2",m1); cv2.imshow("KNN",m2)
    if cv2.waitKey(1)&0xFF==27: break
cap.release();cv2.destroyAllWindows()
print("MOG2/KNN são mais apropriados a câmeras fixas; a câmera embarcada também se move.")
