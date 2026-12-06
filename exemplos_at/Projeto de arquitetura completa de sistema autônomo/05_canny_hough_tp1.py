"""Exemplo 05 — Canny e HoughLinesP, independente do exemplo 04."""
import cv2
import numpy as np

frame=cv2.imread("frame_camera.png")
if frame is None: raise SystemExit("Forneça frame_camera.png.")
h,w=frame.shape[:2]
src=np.float32([[.44*w,.63*h],[.56*w,.63*h],[.88*w,.94*h],[.16*w,.94*h]])
dst=np.float32([[.22*w,0],[.78*w,0],[.78*w,h],[.22*w,h]])
bev=cv2.warpPerspective(frame,cv2.getPerspectiveTransform(src,dst),(w,h))
hls=cv2.cvtColor(bev,cv2.COLOR_BGR2HLS);L,S=hls[:,:,1],hls[:,:,2]
gray=cv2.cvtColor(bev,cv2.COLOR_BGR2GRAY)
sx=cv2.Sobel(gray,cv2.CV_64F,1,0,ksize=3)
norm=np.uint8(255*np.abs(sx)/(np.max(np.abs(sx))+1e-9))
mask=np.zeros_like(gray)
mask[((S>=80)&(L>60))|(L>=165)|((norm>=25)&(L>80))]=255
edges=cv2.Canny(mask,50,150)
lines=cv2.HoughLinesP(edges,1,np.pi/180,threshold=25,minLineLength=25,maxLineGap=60)
out=cv2.cvtColor(edges,cv2.COLOR_GRAY2BGR);count=0
if lines is not None:
    for line in lines:
        x1,y1,x2,y2=line[0];slope=(y2-y1)/(x2-x1+1e-9)
        if abs(slope)>.4:
            cv2.line(out,(x1,y1),(x2,y2),(0,255,0),2);count+=1
cv2.imwrite("hough_tp1.png",out)
print("Segmentos filtrados:",count)
