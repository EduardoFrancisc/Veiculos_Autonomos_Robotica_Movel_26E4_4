"""Exemplo 07 — Detector TP1 compacto: BEV, HLS/Sobel, Canny/Hough e polyfit."""
import cv2
import numpy as np

def detectar(frame):
    h,w = frame.shape[:2]
    src = np.float32([[.44*w,.63*h],[.56*w,.63*h],[.88*w,.94*h],[.16*w,.94*h]])
    dst = np.float32([[.22*w,0],[.78*w,0],[.78*w,h],[.22*w,h]])
    M = cv2.getPerspectiveTransform(src,dst)
    bev = cv2.warpPerspective(frame,M,(w,h))
    hls = cv2.cvtColor(bev,cv2.COLOR_BGR2HLS)
    L,S = hls[:,:,1],hls[:,:,2]
    gray = cv2.cvtColor(bev,cv2.COLOR_BGR2GRAY)
    sx = cv2.Sobel(gray,cv2.CV_64F,1,0,ksize=3)
    sx = np.uint8(255*np.abs(sx)/(np.max(np.abs(sx))+1e-9))
    mask = np.zeros_like(gray)
    mask[((S>=80)&(L>60)) | (L>=165) | ((sx>=25)&(L>80))] = 255
    edges = cv2.Canny(mask,50,150)
    lines = cv2.HoughLinesP(edges,1,np.pi/180,25,minLineLength=25,maxLineGap=60)
    ys,xs = np.nonzero(mask); mid=w//2
    li=(xs<mid)&(xs>w*.08); ri=(xs>=mid)&(xs<w*.92)
    if li.sum()<100 or ri.sum()<100:
        return {"valid":False,"mask":mask,"bev":bev,"lines":0}
    lf=np.polyfit(ys[li],xs[li],2); rf=np.polyfit(ys[ri],xs[ri],2)
    y=h-1; xl=np.polyval(lf,y); xr=np.polyval(rf,y)
    width=xr-xl
    if width < .25*w or width > .9*w:
        return {"valid":False,"mask":mask,"bev":bev,"lines":0}
    offset=(w/2-(xl+xr)/2)/width
    return {"valid":True,"offset_norm":float(offset),"lane_width_px":float(width),
            "mask":mask,"bev":bev,"lines":0 if lines is None else len(lines)}

frame=cv2.imread("frame_camera.png")
if frame is None: raise SystemExit("Forneça frame_camera.png.")
result=detectar(frame)
print(result if not result["valid"] else {k:v for k,v in result.items() if k not in ("mask","bev")})
