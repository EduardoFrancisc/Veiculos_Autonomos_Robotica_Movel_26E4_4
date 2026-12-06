"""Exemplo 02 — Capturar um frame RGB real do MetaDrive."""
import cv2
import numpy as np
from metadrive.envs.metadrive_env import MetaDriveEnv
from metadrive.component.sensors.rgb_camera import RGBCamera

cfg = {
    "use_render": True, "image_observation": True, "norm_pixel": False, "stack_size": 1,
    "sensors": {"rgb_camera": (RGBCamera, 640, 360)},
    "vehicle_config": {"image_source": "rgb_camera"},
    "traffic_density": 0.10, "horizon": 100, "start_seed": 11, "log_level": 50
}
env = MetaDriveEnv(cfg)
try:
    obs, info = env.reset(seed=11)
    image = np.asarray(obs["image"])
    if image.ndim == 4:
        image = image[..., -1]
    image = image[..., :3].astype(np.uint8)
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    cv2.imwrite("camera_metadrive.png", bgr)
    print("Frame salvo:", bgr.shape, "RGB original convertido para BGR.")
finally:
    env.close()
