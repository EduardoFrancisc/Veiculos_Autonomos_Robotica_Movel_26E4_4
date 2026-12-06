"""Exemplo 12 — Fluxo óptico Lucas–Kanade entre dois frames."""
import cv2
import numpy as np

cap=cv2.VideoCapture(0)
ret,old=cap.read()
if not ret: raise SystemExit("Câmera indisponível.")
old_gray=cv2.cvtColor(old,cv2.COLOR_BGR2GRAY)
p0=cv2.goodFeaturesToTrack(old_gray,maxCorners=150,qualityLevel=.3,minDistance=7,blockSize=7)
lk=dict(winSize=(15,15),maxLevel=2,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,10,.03))
while True:
    ret,frame=cap.read()
    if not ret: break
    gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    if p0 is not None:
        p1,st,err=cv2.calcOpticalFlowPyrLK(old_gray,gray,p0,None,**lk)
        if p1 is not None:
            good_new=p1[st==1]; good_old=p0[st==1]
            for a,b in zip(good_new,good_old):
                x,y=a.ravel(); u,v=b.ravel()
                cv2.arrowedLine(frame,(int(u),int(v)),(int(x),int(y)),(0,255,0),1)
            p0=good_new.reshape(-1,1,2)
    cv2.imshow("Lucas-Kanade",frame)
    old_gray=gray
    if cv2.waitKey(1)&0xFF==27: break
    if p0 is None or len(p0)<10:
        p0=cv2.goodFeaturesToTrack(old_gray,maxCorners=150,qualityLevel=.3,minDistance=7,blockSize=7)
cap.release();cv2.destroyAllWindows()
