"""Exemplo 26 — Baseline MetaDrive com PID de velocidade e direção neutra."""
from metadrive.envs.metadrive_env import MetaDriveEnv

env=MetaDriveEnv({"use_render":True,"horizon":500,"traffic_density":.05,"log_level":50})
try:
    obs,info=env.reset(seed=26)
    for step in range(500):
        # Ação MetaDrive: [steering, throttle_brake].
        action=[0.0,0.15]
        obs,reward,terminated,truncated,info=env.step(action)
        if step%50==0: print(step,"reward",round(float(reward),3))
        if terminated or truncated: break
finally:
    env.close()
