"""
EXEMPLO — Identificar a faixa atual e a faixa vizinha

OBJETIVO DIDÁTICO
Consultar a topologia de faixas do highway-env e localizar o centro da faixa de destino.

COMO FUNCIONA
O veículo fornece um lane_index que identifica a faixa atual. O script constrói o índice
da faixa adjacente e consulta sua geometria com road.network.get_lane e lane.position.

IMPORTÂNCIA NA DIREÇÃO AUTÔNOMA
O planejador precisa converter a decisão de mudar para a faixa ao lado em uma referência
geométrica que o controlador possa seguir.

COMO EXECUTAR
python exemplos/27_identificar_faixas_alvo.py
"""

import gymnasium as gym
import highway_env
import numpy as np
import matplotlib.pyplot as plt
try: gym.register_envs(highway_env)
except Exception: pass
env=gym.make("highway-v0",config={"lanes_count":4,"vehicles_count":0,"initial_lane_id":1},render_mode="rgb_array")
obs,info=env.reset(seed=27)
base=env.unwrapped; carro=base.vehicle
origem,destino,numero=carro.lane_index
alvo_numero=numero+1 if numero<base.config["lanes_count"]-1 else numero-1
faixa_atual=base.road.network.get_lane(carro.lane_index)
faixa_alvo=base.road.network.get_lane((origem,destino,alvo_numero))
s,_=faixa_atual.local_coordinates(carro.position)
print("Faixa atual:",carro.lane_index,"| faixa alvo:",(origem,destino,alvo_numero))
for delta in [0,20,40,60]:
    print(f"s={s+delta:.1f} m | centro alvo={faixa_alvo.position(s+delta,0)}")
plt.figure(figsize=(9,3)); plt.imshow(env.render()); plt.axis("off")
plt.title("Rodovia e faixas disponíveis"); plt.tight_layout()
plt.savefig("resultados_ex27_faixas.png",dpi=150); plt.show()
env.close()
