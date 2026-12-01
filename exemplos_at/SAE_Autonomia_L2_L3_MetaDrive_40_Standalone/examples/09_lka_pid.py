#!/usr/bin/env python3
from __future__ import annotations

# Este script é autocontido: não importa módulos locais do pacote.
# Dependências externas e instalação estão documentadas no README.md.

from pathlib import Path
import math

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)


def wrap_angle(angle: float) -> float:
    """Normaliza um ângulo para [-pi, pi]."""
    return float(math.atan2(math.sin(angle), math.cos(angle)))


def percentile(values, q: float) -> float:
    """Percentil seguro para listas vazias."""
    import numpy as np
    if values is None or len(values) == 0:
        return float("nan")
    return float(np.percentile(np.asarray(values, dtype=float), q))

from dataclasses import dataclass, asdict
from enum import Enum
from pathlib import Path
import csv
import math
import numpy as np



class State(str, Enum):
    SEGUIR_FAIXA = "SEGUIR_FAIXA"
    ULTRAPASSAR = "ULTRAPASSAR"
    FREAR_EMERGENCIA = "FREAR_EMERGENCIA"
    PARADO = "PARADO"


class Mode(str, Enum):
    L2 = "L2"
    L3 = "L3"


@dataclass
class Transition:
    step: int
    time_s: float
    previous: str
    current: str
    reason: str


@dataclass
class StepRecord:
    step: int
    time_s: float
    mode: str
    state: str
    speed_mps: float
    front_distance_m: float
    relative_speed_mps: float
    ttc_s: float
    lateral_error_m: float
    acceleration_action: float
    steering_action: float
    target_lane: str
    takeover_requested: bool
    collision: bool


def make_highway_env(vehicles: int = 20, duration: int = 130, render_mode=None, seed: int = 7):
    """Cria highway-v0 com ação contínua [aceleração, direção]."""
    try:
        import gymnasium as gym
        import highway_env
    except ImportError as exc:
        raise RuntimeError(
            "Dependências ausentes. Ative o ambiente do pacote e execute: "
            "python -m pip install -r requirements.txt"
        ) from exc
    try:
        gym.register_envs(highway_env)
    except Exception:
        pass
    cfg = {
        "action": {
            "type": "ContinuousAction",
            "acceleration_range": [-5.0, 5.0],
            "steering_range": [-math.pi / 3, math.pi / 3],
            "longitudinal": True,
            "lateral": True,
            "clip": True,
        },
        "observation": {"type": "Kinematics", "vehicles_count": 7},
        "lanes_count": 4,
        "vehicles_count": int(vehicles),
        "controlled_vehicles": 1,
        "initial_lane_id": 1,
        "duration": int(duration),
        "ego_spacing": 2,
        "vehicles_density": 1.0,
        "simulation_frequency": 15,
        "policy_frequency": 5,
        "offroad_terminal": False,
        "show_trajectories": False,
    }
    env = gym.make("highway-v0", config=cfg, render_mode=render_mode)
    return env


def lane_s(network, lane_index, position):
    lane = network.get_lane(lane_index)
    s, lateral = lane.local_coordinates(position)
    return float(s), float(lateral), lane


def get_front_vehicle(base, ego=None, lane_index=None):
    """Retorna o veículo mais próximo à frente na faixa indicada."""
    ego = ego or base.vehicle
    lane_index = lane_index or ego.lane_index
    s_ego, _, lane = lane_s(base.road.network, lane_index, ego.position)
    candidates = []
    for vehicle in base.road.vehicles:
        if vehicle is ego:
            continue
        if getattr(vehicle, "lane_index", None) != lane_index:
            continue
        s_other, _, _ = lane_s(base.road.network, lane_index, vehicle.position)
        gap = s_other - s_ego
        if gap > 0:
            candidates.append((gap, vehicle))
    if not candidates:
        return None, float("inf")
    gap, vehicle = min(candidates, key=lambda item: item[0])
    return vehicle, float(gap)


def adjacent_lane_indices(base, lane_index):
    """Obtém faixas vizinhas no mesmo segmento, sem assumir o número de faixas."""
    origin, destination, lane_id = lane_index
    try:
        lane_count = len(base.road.network.graph[origin][destination])
    except Exception:
        lane_count = int(base.config.get("lanes_count", 4))
    result = []
    for candidate in (int(lane_id) - 1, int(lane_id) + 1):
        if 0 <= candidate < lane_count:
            idx = (origin, destination, candidate)
            try:
                base.road.network.get_lane(idx)
                result.append(idx)
            except Exception:
                continue
    return result


def lane_gap_metrics(base, ego, lane_index):
    """Distâncias livres à frente e atrás e velocidade média na faixa."""
    s_ego, _, lane = lane_s(base.road.network, lane_index, ego.position)
    front_gap, rear_gap = float("inf"), float("inf")
    rear_speed = 0.0
    speeds = []
    for vehicle in base.road.vehicles:
        if vehicle is ego or getattr(vehicle, "lane_index", None) != lane_index:
            continue
        s_other, _, _ = lane_s(base.road.network, lane_index, vehicle.position)
        delta = s_other - s_ego
        if abs(delta) < 100:
            speeds.append(float(vehicle.speed))
        if delta > 0:
            front_gap = min(front_gap, float(delta))
        elif delta < 0 and abs(delta) < rear_gap:
            rear_gap = abs(float(delta))
            rear_speed = float(vehicle.speed)
    lane_speed = float(np.mean(speeds)) if speeds else max(float(ego.speed), 25.0)
    return front_gap, rear_gap, rear_speed, lane_speed


class HighwayFSMController:
    """FSM didática com ACC + LKA e supervisão condicional simplificada."""
    # IMPORTANTE — SAE/segurança: em L2 o condutor monitora continuamente o ambiente;
    # em L3 o sistema executa a DDT dentro do ODD e a pessoa atua como fallback após
    # alerta/condição prevista. A diferença altera a transição de controle, a interface,
    # a validação e a análise de responsabilidade. Uma mudança automática de faixa,
    # isoladamente, NÃO transforma uma função L2 em L3.

    def __init__(self, env, mode: str = "L2", dt: float | None = None,
                 min_speed_l3: float = 18.0, cruise_speed: float = 27.0,
                 driver_available: bool = True, takeover_timeout_s: float = 2.0):
        try:
            from simple_pid import PID
        except ImportError as exc:
            raise RuntimeError("Instale simple-pid: python -m pip install simple-pid") from exc
        self.env = env
        self.base = env.unwrapped
        self.mode = Mode(mode.upper())
        self.ego = self.base.vehicle
        self.reference_lane = self.ego.lane_index
        self.target_lane = self.reference_lane
        self.original_lane = self.reference_lane
        self.overtake_lead = None
        self.dt = float(dt or 1.0 / self.base.config["policy_frequency"])
        self.min_speed_l3 = float(min_speed_l3)
        self.cruise_speed = float(cruise_speed)
        self.driver_available = bool(driver_available)
        self.takeover_timeout_steps = max(1, int(takeover_timeout_s / self.dt))
        self.takeover_requested = False
        self.takeover_step = None
        self.state = State.SEGUIR_FAIXA
        self.state_since = 0
        self.stopped_steps = 0
        self.transitions: list[Transition] = []
        self.records: list[StepRecord] = []
        self.lateral_pid = PID(0.42, 0.004, 0.20, setpoint=0, sample_time=None,
                               output_limits=(-0.8, 0.8))
        self.speed_pid = PID(0.14, 0.012, 0.015, setpoint=self.cruise_speed,
                             sample_time=None, output_limits=(-1.0, 1.0))

    def _transition(self, step: int, new_state: State, reason: str):
        if new_state == self.state:
            return
        old = self.state
        self.state = new_state
        self.state_since = step
        self.transitions.append(Transition(step, step * self.dt, old.value, new_state.value, reason))
        print(f"[FSM][{self.mode.value}] step={step:03d} {old.value} -> {new_state.value} | {reason}")

    def _lane_error(self, lane_index):
        _, lateral, lane = lane_s(self.base.road.network, lane_index, self.ego.position)
        s, _ = lane.local_coordinates(self.ego.position)
        heading_error = wrap_angle(float(self.ego.heading) - float(lane.heading_at(s)))
        return float(lateral), float(heading_error)

    def _safe_lane_change_target(self):
        candidates = []
        for idx in adjacent_lane_indices(self.base, self.ego.lane_index):
            front_gap, rear_gap, rear_speed, lane_speed = lane_gap_metrics(self.base, self.ego, idx)
            required_front = max(22.0, float(self.ego.speed) * 1.25)
            required_rear = max(15.0, rear_speed * 1.0)
            safe = front_gap > required_front and rear_gap > required_rear
            if safe and lane_speed > float(self.ego.speed) + 1.0:
                candidates.append((lane_speed, idx, front_gap, rear_gap))
        if not candidates:
            return None
        return max(candidates, key=lambda x: x[0])

    def _takeover_supervisor(self, step, perception_valid=True):
        """Modelo didático de fallback: não equivale a certificação SAE L3."""
        if self.mode != Mode.L3:
            return
        # ODD simplificado: velocidade, disponibilidade da faixa e percepção.
        odd_ok = float(self.ego.speed) <= 33.0 and bool(perception_valid)
        if not odd_ok and not self.takeover_requested:
            self.takeover_requested = True
            self.takeover_step = step
            print(f"[TAKEOVER][L3] step={step:03d} solicitação de retomada: saída/limite do ODD")
        if self.takeover_requested and self.driver_available:
            # A disponibilidade humana é simulada como confirmação imediata no laboratório.
            self.takeover_requested = False
            self.takeover_step = None
            print(f"[TAKEOVER][L3] step={step:03d} retomada confirmada pelo condutor simulado")
        elif self.takeover_requested and self.takeover_step is not None:
            if step - self.takeover_step >= self.takeover_timeout_steps:
                self._transition(step, State.FREAR_EMERGENCIA,
                                 "sem resposta à solicitação de retomada; iniciar contingência")

    def compute_action(self, step: int):
        self.ego = self.base.vehicle
        speed = float(self.ego.speed)
        lead, distance = get_front_vehicle(self.base, self.ego, self.ego.lane_index)
        lead_speed = float(lead.speed) if lead is not None else speed
        relative_speed = speed - lead_speed
        ttc = distance / relative_speed if relative_speed > 0.1 and math.isfinite(distance) else float("inf")
        lateral, heading_error = self._lane_error(self.target_lane if self.state == State.ULTRAPASSAR else self.ego.lane_index)
        self._takeover_supervisor(step, perception_valid=True)

        # Critério didático: distância de frenagem estimada + margem, combinado com TTC.
        braking_distance = (speed ** 2) / (2.0 * 5.0) + 8.0
        emergency = (distance < braking_distance) or (math.isfinite(ttc) and ttc < 1.5 and distance < 30.0)
        if emergency and self.state != State.PARADO:
            self._transition(step, State.FREAR_EMERGENCIA,
                             f"risco frontal: distância={distance:.1f} m, TTC={ttc:.2f} s")

        if self.state == State.FREAR_EMERGENCIA:
            acceleration = -1.0
            steering = float(self.lateral_pid(lateral, dt=self.dt))
            if speed < 0.5:
                self._transition(step, State.PARADO, "velocidade inferior a 0,5 m/s após frenagem")
                self.stopped_steps = 0
        elif self.state == State.PARADO:
            acceleration = -1.0
            steering = 0.0
            self.stopped_steps += 1
            obstacle_cleared = (lead is None) or (distance > 35.0 and lead_speed > 2.0)
            if obstacle_cleared and self.stopped_steps >= int(2.0 / self.dt):
                self._transition(step, State.SEGUIR_FAIXA, "obstáculo liberado e parada estabilizada")
        else:
            # ACC: reduz a velocidade-alvo quando há um veículo mais lento à frente.
            desired_gap = 8.0 + 1.25 * speed
            target_speed = self.cruise_speed
            if lead is not None:
                target_speed = min(self.cruise_speed, lead_speed + 0.32 * (distance - desired_gap))
                target_speed = max(0.0, target_speed)
            self.speed_pid.setpoint = target_speed
            acceleration = float(self.speed_pid(speed, dt=self.dt))

            if self.mode == Mode.L3 and self.state == State.SEGUIR_FAIXA:
                # Regra didática: quando a velocidade cai abaixo do mínimo por causa de
                # um líder lento, considerar ultrapassagem apenas se houver lacuna segura.
                slow_leader = (lead is not None and lead_speed < self.min_speed_l3
                               and distance < 65.0 and speed < self.min_speed_l3 + 2.0)
                if slow_leader:
                    candidate = self._safe_lane_change_target()
                    if candidate is not None:
                        _, idx, fg, rg = candidate
                        self.target_lane = idx
                        self.overtake_lead = lead
                        self._transition(step, State.ULTRAPASSAR,
                                         f"velocidade abaixo do mínimo; faixa-alvo segura (frente={fg:.1f} m, trás={rg:.1f} m)")

            if self.state == State.ULTRAPASSAR:
                lateral, heading_error = self._lane_error(self.target_lane)
                steering = float(self.lateral_pid(lateral, dt=self.dt))
                # Conclui quando o veículo já está geometricamente na faixa-alvo.
                s_target, lat_target, lane_target = lane_s(self.base.road.network, self.target_lane, self.ego.position)
                h_target = wrap_angle(float(self.ego.heading) - float(lane_target.heading_at(s_target)))
                passed_lead = False
                if self.overtake_lead is not None:
                    try:
                        s_lead_target, _, _ = lane_s(self.base.road.network, self.target_lane, self.overtake_lead.position)
                        passed_lead = (s_target - s_lead_target) > 10.0
                    except Exception:
                        passed_lead = False
                if abs(lat_target) < 0.35 and abs(h_target) < math.radians(5) and passed_lead:
                    self.reference_lane = self.target_lane
                    self.overtake_lead = None
                    self._transition(step, State.SEGUIR_FAIXA, "faixa-alvo estabilizada e veículo líder ultrapassado")
            else:
                self.target_lane = self.ego.lane_index
                lateral, heading_error = self._lane_error(self.ego.lane_index)
                steering = float(self.lateral_pid(lateral, dt=self.dt))

        action = np.asarray([acceleration, steering], dtype=np.float32)
        row = StepRecord(
            step=step, time_s=step * self.dt, mode=self.mode.value, state=self.state.value,
            speed_mps=speed, front_distance_m=float(distance),
            relative_speed_mps=float(relative_speed), ttc_s=float(ttc),
            lateral_error_m=float(lateral), acceleration_action=float(acceleration),
            steering_action=float(steering), target_lane=str(self.target_lane),
            takeover_requested=bool(self.takeover_requested),
            collision=bool(getattr(self.ego, "crashed", False)),
        )
        self.records.append(row)
        return action, row


def save_fsm_results(controller: HighwayFSMController, mode: str):
    RESULTS.mkdir(parents=True, exist_ok=True)
    rows = [asdict(r) for r in controller.records]
    if rows:
        with (RESULTS / f"fsm_steps_{mode}.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader(); writer.writerows(rows)
    transitions = [asdict(t) for t in controller.transitions]
    with (RESULTS / f"fsm_transitions_{mode}.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["step", "time_s", "previous", "current", "reason"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader(); writer.writerows(transitions)
    return rows, transitions


def plot_gantt(rows, mode: str, out_path: Path | None = None):
    import matplotlib.pyplot as plt
    if not rows:
        return None
    palette = {
        State.SEGUIR_FAIXA.value: "#2A9D8F",
        State.ULTRAPASSAR.value: "#E9C46A",
        State.FREAR_EMERGENCIA.value: "#E76F51",
        State.PARADO.value: "#6C757D",
    }
    segments = []
    start = 0
    current = rows[0]["state"]
    for i, row in enumerate(rows[1:], 1):
        if row["state"] != current:
            segments.append((current, start, i - start))
            current, start = row["state"], i
    segments.append((current, start, len(rows) - start))
    fig, ax = plt.subplots(figsize=(13, 2.8))
    for state, start, width in segments:
        ax.broken_barh([(start, width)], (10, 8), facecolors=palette[state], edgecolors="white")
        if width >= 8:
            ax.text(start + width / 2, 14, state.replace("_", " "), ha="center", va="center", fontsize=8)
    ax.set_xlim(0, len(rows)); ax.set_ylim(5, 23)
    ax.set_xlabel("Step de controle"); ax.set_yticks([])
    ax.set_title(f"Diagrama de Gantt da FSM — modo {mode} ({len(rows)} steps)")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    out_path = out_path or RESULTS / f"fsm_gantt_{mode}.png"
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def inject_deterministic_lead(env, mode="L3"):
    """Cria cenário controlado para tornar as transições observáveis em aula."""
    try:
        from highway_env.vehicle.kinematics import Vehicle
    except ImportError as exc:
        raise RuntimeError("highway-env é necessário para injetar o veículo de referência") from exc
    base = env.unwrapped
    ego = base.vehicle
    lane_index = ego.lane_index
    lane = base.road.network.get_lane(lane_index)
    s_ego, _ = lane.local_coordinates(ego.position)
    # Mantém somente o ego e acrescenta um líder de referência. Assim, o cenário é reprodutível.
    base.road.vehicles = [ego]
    if str(mode).upper() == "L2":
        ego.speed = 20.0
        lead_distance, lead_speed = 44.0, 0.0
    else:
        ego.speed = 19.0
        lead_distance, lead_speed = 60.0, 8.0
    lead = Vehicle.make_on_lane(base.road, lane_index, longitudinal=float(s_ego + lead_distance), speed=lead_speed)
    base.road.vehicles.append(lead)
    return lead


def run_fsm_experiment(mode="L3", steps=500, seed=7, render=False):
    render_mode = "rgb_array" if render else None
    env = make_highway_env(vehicles=0, duration=140, render_mode=render_mode, seed=seed)
    try:
        obs, info = env.reset(seed=seed)
        lead = inject_deterministic_lead(env, mode=mode)
        print(f"[FSM][{mode}] cenário de referência: líder a {44 if str(mode).upper()=='L2' else 60}m, velocidade {lead.speed:.1f}m/s")
        controller = HighwayFSMController(env, mode=mode, driver_available=True)
        frames = []
        for step in range(int(steps)):
            action, row = controller.compute_action(step)
            obs, reward, terminated, truncated, info = env.step(action)
            if render and step % 3 == 0:
                frame = env.render()
                if frame is not None:
                    frames.append(np.asarray(frame))
            if terminated or truncated:
                print(f"[FSM][{mode}] episódio terminou no step {step+1}; solicitado={steps}")
                break
        rows, transitions = save_fsm_results(controller, mode)
        gantt = plot_gantt(rows, mode)
        if frames:
            try:
                import imageio.v2 as imageio
                imageio.mimsave(RESULTS / f"highway_fsm_{mode}.mp4", frames, fps=10)
            except Exception as exc:
                print("Vídeo não foi gravado (opcional):", exc)
        print(f"[FSM][{mode}] steps={len(rows)} transições={len(transitions)} Gantt={gantt}")
        return controller, rows, transitions
    finally:
        env.close()


# ============================================================================
# CÓDIGO PRINCIPAL DO EXEMPLO
# ============================================================================

"""EXEMPLO 09/40 — Aplica PID lateral para manter o centro da faixa.

Execução a partir da raiz do pacote:
    python examples/09_lka_pid.py
"""

from simple_pid import PID
import numpy as np

env=make_highway_env(vehicles=0)
try:
    env.reset(seed=9); base=env.unwrapped; ego=base.vehicle; lane_idx=ego.lane_index
    lane=base.road.network.get_lane(lane_idx); s,_=lane.local_coordinates(ego.position)
    ego.position=lane.position(s,0.55)
    pid=PID(.38,.004,.20,setpoint=0,sample_time=None,output_limits=(-.8,.8))
    dt=1/base.config["policy_frequency"]
    for k in range(80):
        lane=base.road.network.get_lane(lane_idx); _,lateral=lane.local_coordinates(ego.position)
        steer=float(pid(float(lateral),dt=dt))
        env.step(np.array([0.0,steer],dtype=np.float32))
        if k%10==0: print(k, f"lateral={lateral:.3f}m", f"steer={steer:.3f}")
finally: env.close()
