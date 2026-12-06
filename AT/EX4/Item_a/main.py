from pathlib import Path
from types import SimpleNamespace
import argparse
import json
import os
import time
import cv2
import numpy as np
import utils
import torch

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

torch.set_num_threads(4)

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "resultados" / "main"
OUT.mkdir(parents=True, exist_ok=True)


def main():
    parser = argparse.ArgumentParser(description="Agente integrado MetaDrive (YOLO+TP1+FSM+PID)")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--traffic-density", type=float, default=0.10)
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--device", default="auto", help="auto/cpu (placa AMD: sem CUDA)")
    parser.add_argument("--render", action="store_true", help="Abrir janela MetaDrive")
    parser.add_argument("--record-screen", action="store_true",
                        help="Tambem gravar a tela (requer --render e mss)")
    args = parser.parse_args()

    cfg = SimpleNamespace(render=args.render, width=args.width, height=args.height,
                          traffic_density=args.traffic_density, steps=args.steps,
                          seed=args.seed, episodes=args.episodes)
    print("Carregando YOLOv8n e aquecendo modelo...")
    yolo = utils.YOLOTrafficDetector(weights=str(ROOT / "yolov8n.pt"),
                                     imgsz=args.imgsz, device=args.device)
    env = utils.create_environment(cfg)
    episode_rows, step_rows = [], []
    screen_recorder = None
    camera_writer = None
    try:
        for ep in range(args.episodes):
            print(f"\n=== EPISODIO {ep + 1}/{args.episodes} ===", flush=True)
            obs, info = env.reset(seed=args.seed + ep)
            lane_detector = utils.TP1LaneDetector()
            fsm = utils.DecisionFSM()
            pid_lat = utils.PID(1.00, 0.015, 0.08, low=-1, high=1)
            pid_speed = utils.PID(0.18, 0.015, 0.01, low=-1, high=1)
            dt = float(env.config.get("decision_repeat", 5)) * float(
                env.config.get("physics_world_step_size", 0.02))
            lane_age, last_offset = 0, 0.0
            pipeline_times, cycle_times = [], []
            positions = [np.asarray(env.agent.position, dtype=float).copy()]
            collision_episode, collision_steps, previous_collision = False, 0, False
            lane_inside_count = lane_valid_count = detections_total = actual_steps = 0
            states = {}

            if ep == 0 and args.record_screen and args.render:
                try:
                    screen_recorder = utils.ScreenRecorder(OUT / "screen_episode_01.mp4", fps=10)
                    print("Gravacao de tela ativada.")
                except Exception as exc:
                    print("AVISO: gravacao de tela indisponivel:", exc)
                    screen_recorder = None
            if ep == 0:
                camera_writer = cv2.VideoWriter(str(OUT / "camera_episode_01.mp4"),
                                                cv2.VideoWriter_fourcc(*"mp4v"), 10,
                                                (args.width, args.height))

            for step in range(args.steps):
                t_pipeline = time.perf_counter()
                frame = utils.frame_from_observation(obs)
                lane = lane_detector.detect(frame)
                if lane["valid"]:
                    lane_age = 0
                    last_offset = lane["offset_norm"]
                    lane_valid_count += 1
                else:
                    lane_age += 1
                detections = yolo.detect(frame)
                detections_total += len(detections)
                hazards = utils.assess_hazards(detections, frame.shape[1], frame.shape[0])
                state, target_offset, reason = fsm.update(hazards, lane, step)
                states[state] = states.get(state, 0) + 1
                measured_offset = lane["offset_norm"] if lane["valid"] else last_offset
                target_speed = 0.0 if state == "FREAR" else (4.0 if state == "ULTRAPASSAR" else 3.5)
                # Convencao MetaDrive: saida invertida corrige o sinal do offset TP1.
                steering = -pid_lat.update(target_offset, measured_offset, dt)
                speed = float(getattr(env.agent, "speed", 0.0))
                throttle = pid_speed.update(target_speed, speed, dt)
                if state == "FREAR":
                    throttle = -0.85
                pipeline_s = time.perf_counter() - t_pipeline
                pipeline_times.append(pipeline_s)

                t_step = time.perf_counter()
                action = np.array([steering, throttle], dtype=np.float32)
                obs, reward, terminated, truncated, info = env.step(action)
                sim_s = time.perf_counter() - t_step
                cycle_times.append(pipeline_s + sim_s)
                actual_steps += 1

                pos = np.asarray(getattr(env.agent, "position", [0, 0]), dtype=float).copy()
                positions.append(pos)
                flags = utils.collision_flags(info, env.agent)
                collided = any(flags.values())
                if collided and not previous_collision:
                    collision_steps += 1
                collision_episode = collision_episode or collided
                previous_collision = collided
                within = bool(lane["valid"] and abs(lane["offset_norm"]) <= 0.45)
                lane_inside_count += int(within)

                annotated = yolo.annotate(lane["overlay"] if lane["valid"] else frame, detections)
                color = (0, 200, 0) if state == "SEGUIR_FAIXA" else ((0, 165, 255) if state == "ULTRAPASSAR" else (0, 0, 255))
                cv2.putText(annotated, f"{state} | offset={measured_offset:+.3f} | steer={steering:+.2f} | thr={throttle:+.2f}",
                            (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA)
                cv2.putText(annotated, f"lane_valid={lane['valid']} | detections={len(detections)} | collision={collided}",
                            (8, 43), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
                if ep == 0 and camera_writer is not None:
                    camera_writer.write(annotated)
                if args.render:
                    try:
                        env.render()
                    except Exception:
                        pass
                if screen_recorder is not None:
                    screen_recorder.write()

                step_rows.append({
                    "episode": ep + 1, "step": step + 1, "state": state, "reason": reason,
                    "lane_valid": int(lane["valid"]), "lane_offset_norm": measured_offset,
                    "within_lane_proxy": int(within), "detections": len(detections),
                    "persons": hazards["person_count"], "vehicles": hazards["vehicle_count"],
                    "steering": steering, "throttle_brake": throttle, "speed_mps": speed,
                    "reward": float(reward), "pipeline_ms": pipeline_s * 1000,
                    "closed_loop_ms": (pipeline_s + sim_s) * 1000, "collision": int(collided),
                })
                if (step + 1) % 100 == 0:
                    print(f"step {step + 1}/{args.steps} | estado={state} | "
                          f"offset={measured_offset:+.3f} | FPS pipeline={1 / np.mean(pipeline_times):.2f}", flush=True)
                if (terminated or truncated) and step < args.steps - 1:
                    print("AVISO: episodio terminou antes dos steps solicitados.")
                    break

            distance = sum(float(np.linalg.norm(positions[i] - positions[i - 1]))
                           for i in range(1, len(positions))) if positions else 0.0
            fps_pipeline = float(1 / np.mean(pipeline_times)) if pipeline_times else 0.0
            fps_closed = float(1 / np.mean(cycle_times)) if cycle_times else 0.0
            lane_pct = 100.0 * lane_inside_count / max(1, actual_steps)
            row = {
                "episode": ep + 1, "steps_executed": actual_steps,
                "fps_pipeline_mean": round(fps_pipeline, 3),
                "fps_closed_loop_mean": round(fps_closed, 3),
                "collision": int(collision_episode),
                "collision_events_proxy": collision_steps,
                "collision_rate_pct_episode": 100.0 * int(collision_episode),
                "distance_m": round(distance, 3),
                "lane_time_pct": round(lane_pct, 2),
                "lane_valid_pct": round(100 * lane_valid_count / max(1, actual_steps), 2),
                "mean_yolo_detections_per_step": round(detections_total / max(1, actual_steps), 3),
                "state_steps": json.dumps(states, ensure_ascii=False),
            }
            episode_rows.append(row)
            print("Resumo episodio:", row, flush=True)
            if ep == 0 and camera_writer is not None:
                camera_writer.release()
                camera_writer = None
            if screen_recorder is not None:
                screen_recorder.close()
                screen_recorder = None

        utils.write_csv(OUT / "episodios_metricas.csv", episode_rows)
        utils.write_csv(OUT / "steps_metricas.csv", step_rows)
        aggregate = {
            "episodes": len(episode_rows),
            "steps_requested_per_episode": args.steps,
            "fps_pipeline_mean": round(float(np.mean([r["fps_pipeline_mean"] for r in episode_rows])), 3),
            "collision_rate_pct": round(100 * float(np.mean([r["collision"] for r in episode_rows])), 2),
            "distance_mean_m": round(float(np.mean([r["distance_m"] for r in episode_rows])), 3),
            "lane_time_mean_pct": round(float(np.mean([r["lane_time_pct"] for r in episode_rows])), 2),
            "fps_closed_loop_mean": round(float(np.mean([r["fps_closed_loop_mean"] for r in episode_rows])), 3),
        }
        (OUT / "resumo_agregado.json").write_text(
            json.dumps(aggregate, indent=2, ensure_ascii=False), encoding="utf-8")
        table = ("| Episodio | FPS pipeline | Colisao | Distancia (m) | Tempo dentro da faixa (%) |\n"
                 "|---:|---:|---:|---:|---:|\n")
        for r in episode_rows:
            table += (f"| {r['episode']} | {r['fps_pipeline_mean']:.2f} | {r['collision']} | "
                      f"{r['distance_m']:.2f} | {r['lane_time_pct']:.2f} |\n")
        table += ("\nMedia: **{fps_pipeline_mean:.2f} FPS**, **{collision_rate_pct:.1f}%** dos episodios "
                  "com colisao, **{distance_mean_m:.2f} m** e **{lane_time_mean_pct:.2f}%** do tempo "
                  "dentro da faixa (proxy visual).").format(**aggregate)
        (OUT / "tabela_final.md").write_text(table, encoding="utf-8")
        print("\nRESULTADO AGREGADO:", json.dumps(aggregate, indent=2, ensure_ascii=False))
        print("Arquivos gerados em:", OUT.resolve())
    finally:
        if camera_writer is not None:
            camera_writer.release()
        if screen_recorder is not None:
            screen_recorder.close()
        env.close()


if __name__ == "__main__":
    main()
    print("AT EX4 Item A concluido em:", OUT)
