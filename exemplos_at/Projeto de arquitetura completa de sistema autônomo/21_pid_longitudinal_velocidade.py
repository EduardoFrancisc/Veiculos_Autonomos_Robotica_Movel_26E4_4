"""Exemplo 21 — PID longitudinal com simple-pid para acelerador/freio."""
from simple_pid import PID

pid = PID(Kp=.18, Ki=.015, Kd=.01, setpoint=3.5,
          output_limits=(-1.0,1.0), sample_time=None)

for speed_mps in [0,1,2,3,3.5,4.2]:
    throttle_brake = pid(speed_mps, dt=.1)
    print(f"velocidade={speed_mps:.1f} m/s | throttle/brake={throttle_brake:+.3f}")

# Saída positiva acelera; negativa solicita frenagem no espaço de ação MetaDrive.
