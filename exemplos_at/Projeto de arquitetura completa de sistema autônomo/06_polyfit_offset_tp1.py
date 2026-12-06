"""Exemplo 06 — Polyfit e desvio lateral, independente do exemplo 04."""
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
ys,xs=np.nonzero(mask);mid=w//2
left=(xs<mid)&(xs>w*.08);right=(xs>=mid)&(xs<w*.92)
if left.sum()<100 or right.sum()<100: raise SystemExit("Poucos pixels para ajustar as duas laterais.")
lf=np.polyfit(ys[left],xs[left],2);rf=np.polyfit(ys[right],xs[right],2)
y=h-1;xl=np.polyval(lf,y);xr=np.polyval(rf,y)
lane_center=(xl+xr)/2;offset_px=w/2-lane_center;lane_width=max(1.0,xr-xl)
offset_norm=offset_px/lane_width
print(f"Centro da faixa={lane_center:.1f}px | largura={lane_width:.1f}px")
print(f"Desvio={offset_px:+.1f}px | desvio normalizado={offset_norm:+.3f}")
