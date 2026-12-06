"""Exemplo 25 — Inicializar MetaDrive, capturar câmera e executar um passo."""
import numpy as np
from metadrive.envs.metadrive_env import MetaDriveEnv
from metadrive.component.sensors.rgb_camera import RGBCamera

env=MetaDriveEnv({"use_render":True,"image_observation":True,"norm_pixel":False,
                  "sensors":{"rgb_camera":(RGBCamera,640,360)},
                  "vehicle_config":{"image_source":"rgb_camera"},"horizon":20,"log_level":50})
try:
    obs,info=env.reset(seed=25)
    obs,reward,terminated,truncated,info=env.step([0.0,0.2])
    print("image:",np.asarray(obs["image"]).shape,"reward:",reward,"done:",terminated or truncated)
finally:
    env.close()
