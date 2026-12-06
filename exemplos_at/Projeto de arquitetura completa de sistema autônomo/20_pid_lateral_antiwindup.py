"""Exemplo 20 — PID lateral com simple-pid, limites de saída e dt explícito."""
from simple_pid import PID

# A convenção de offset do TP1 é: positivo = veículo à direita.
# A saída do PID é invertida no MetaDrive para respeitar a convenção de steering.
pid = PID(Kp=1.0, Ki=.015, Kd=.08, setpoint=0.0,
          output_limits=(-1.0,1.0), sample_time=None)

for offset_norm in [.30,.20,.10,.02,0.0]:
    raw = pid(offset_norm, dt=.1)
    steering = -raw
    print(f"offset={offset_norm:+.3f} | saída PID={raw:+.3f} | steering MetaDrive={steering:+.3f}")

print("output_limits limita o comando; sample_time=None permite atualização em cada chamada.")
