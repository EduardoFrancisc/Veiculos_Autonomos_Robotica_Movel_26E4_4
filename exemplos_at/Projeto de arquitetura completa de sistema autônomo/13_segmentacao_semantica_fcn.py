"""Exemplo 13 — Segmentação semântica FCN-ResNet50 (torchvision)."""
import cv2
import torch
import numpy as np
from torchvision.models.segmentation import fcn_resnet50, FCN_ResNet50_Weights

path="frame_camera.png"
bgr=cv2.imread(path)
if bgr is None: raise SystemExit("Forneça frame_camera.png.")
weights=FCN_ResNet50_Weights.DEFAULT
model=fcn_resnet50(weights=weights).eval()
preprocess=weights.transforms()
rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
tensor=preprocess(torch.from_numpy(rgb).permute(2,0,1)).unsqueeze(0)
with torch.no_grad():
    logits=model(tensor)["out"][0]
mask=logits.argmax(0).byte().cpu().numpy()
mask=cv2.resize(mask,(bgr.shape[1],bgr.shape[0]),interpolation=cv2.INTER_NEAREST)
print("Classes presentes:",np.unique(mask).tolist())
colored=cv2.applyColorMap((mask.astype(np.uint8)*13)%256,cv2.COLORMAP_TURBO)
overlay=cv2.addWeighted(bgr,.55,colored,.45,0)
cv2.imwrite("segmentacao_fcn.png",overlay)
