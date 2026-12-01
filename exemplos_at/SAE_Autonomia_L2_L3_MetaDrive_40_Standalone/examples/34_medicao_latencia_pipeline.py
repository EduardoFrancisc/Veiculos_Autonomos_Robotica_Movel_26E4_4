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

from dataclasses import dataclass
import time
import numpy as np


@dataclass
class LaneResult:
    valid: bool
    offset_norm: float | None
    offset_px: float | None
    lane_center_px: float | None
    lane_width_px: float | None
    curvature_px: float | None
    overlay_bgr: np.ndarray
    edges: np.ndarray
    mask: np.ndarray
    reason: str = ""
    latency_ms: float = 0.0


class ClassicalLaneDetector:
    """Detector didático: HLS/Sobel + ROI + Canny/Hough + ajuste x(y)."""
    def __init__(self, canny_low=55, canny_high=150, hough_threshold=28,
                 min_line_length=18, max_line_gap=45):
        self.canny_low = int(canny_low)
        self.canny_high = int(canny_high)
        self.hough_threshold = int(hough_threshold)
        self.min_line_length = int(min_line_length)
        self.max_line_gap = int(max_line_gap)

    def detect(self, frame_bgr: np.ndarray) -> LaneResult:
        import cv2
        t0 = time.perf_counter()
        if frame_bgr is None or frame_bgr.ndim != 3 or frame_bgr.shape[2] < 3:
            raise ValueError("O detector de faixas espera imagem BGR HxWx3.")
        frame = np.asarray(frame_bgr[..., :3], dtype=np.uint8)
        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)

        # Máscara HLS: pintura branca e amarela; limites são didáticos e calibráveis.
        hls = cv2.cvtColor(frame, cv2.COLOR_BGR2HLS)
        H, L, S = cv2.split(hls)
        white = (L > 165) & (S < 105)
        yellow = (H >= 12) & (H <= 42) & (S > 65) & (L > 70)
        color_mask = (white | yellow).astype(np.uint8) * 255

        # Gradiente horizontal: realça bordas longitudinais da pista.
        sobelx = cv2.Sobel(blur, cv2.CV_64F, 1, 0, ksize=3)
        abs_sobel = np.absolute(sobelx)
        if abs_sobel.max() > 0:
            scaled = np.uint8(255 * abs_sobel / abs_sobel.max())
        else:
            scaled = np.zeros_like(gray)
        grad_mask = (scaled > 35).astype(np.uint8) * 255
        combined = cv2.bitwise_or(color_mask, grad_mask)

        # ROI trapezoidal para priorizar a região rodoviária à frente do veículo.
        polygon = np.array([[
            (int(0.06 * w), h - 1),
            (int(0.40 * w), int(0.54 * h)),
            (int(0.60 * w), int(0.54 * h)),
            (int(0.94 * w), h - 1),
        ]], dtype=np.int32)
        roi_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(roi_mask, polygon, 255)
        roi = cv2.bitwise_and(combined, roi_mask)
        edges = cv2.Canny(roi, self.canny_low, self.canny_high)
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180, self.hough_threshold,
                                minLineLength=self.min_line_length,
                                maxLineGap=self.max_line_gap)

        left_points, right_points = [], []
        if lines is not None:
            mid = w / 2
            for line in lines.reshape(-1, 4):
                x1, y1, x2, y2 = map(int, line)
                dx = x2 - x1
                if abs(dx) < 2:
                    continue
                slope = (y2 - y1) / dx
                xm = (x1 + x2) / 2
                if slope < -0.20 and xm < mid:
                    left_points.extend([(y1, x1), (y2, x2)])
                elif slope > 0.20 and xm > mid:
                    right_points.extend([(y1, x1), (y2, x2)])

        overlay = frame.copy()
        left_fit = self._fit_side(left_points)
        right_fit = self._fit_side(right_points)
        valid = left_fit is not None and right_fit is not None
        offset_px = lane_center = lane_width = curvature = None
        reason = ""
        if valid:
            y_eval = h - 1
            xl = float(np.polyval(left_fit, y_eval))
            xr = float(np.polyval(right_fit, y_eval))
            lane_width = xr - xl
            if lane_width < 0.12 * w or lane_width > 0.95 * w:
                valid = False
                reason = "largura aparente fora da faixa plausível"
            else:
                lane_center = (xl + xr) / 2.0
                offset_px = lane_center - (w / 2.0)
                offset_norm = offset_px / max(lane_width, 1.0)
                curvature = self._radius_px((left_fit + right_fit) / 2.0, y_eval)
                self._draw_fit(overlay, left_fit, right_fit, h, w)
                cv2.line(overlay, (w // 2, h - 1), (int(lane_center), h - 1), (0, 255, 255), 2)
                cv2.putText(overlay, f"offset={offset_px:.1f}px", (12, 24),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
        else:
            reason = "duas laterais não foram detectadas"
            offset_norm = None
        latency = (time.perf_counter() - t0) * 1000.0
        return LaneResult(bool(valid), float(offset_norm) if valid else None,
                          float(offset_px) if valid else None,
                          float(lane_center) if valid else None,
                          float(lane_width) if valid else None,
                          float(curvature) if valid else None,
                          overlay, edges, roi, reason, latency)

    @staticmethod
    def _fit_side(points):
        if len(points) < 4:
            return None
        arr = np.asarray(points, dtype=float)
        y, x = arr[:, 0], arr[:, 1]
        degree = 2 if len(points) >= 4 else 1
        try:
            return np.polyfit(y, x, degree)
        except (ValueError, np.linalg.LinAlgError):
            return None

    @staticmethod
    def _radius_px(poly, y):
        coeff = np.pad(np.asarray(poly, dtype=float), (max(0, 3-len(poly)), 0))
        a, b, _ = coeff[-3:]
        dxdy = 2 * a * y + b
        d2 = 2 * a
        if abs(d2) < 1e-8:
            return float("inf")
        return float((1 + dxdy ** 2) ** 1.5 / abs(d2))

    @staticmethod
    def _draw_fit(image, left_fit, right_fit, h, w):
        import cv2
        ys = np.linspace(int(0.54*h), h-1, 40).astype(int)
        for fit, color in ((left_fit, (0, 220, 0)), (right_fit, (0, 150, 255))):
            pts = np.array([[int(np.clip(np.polyval(fit, y), 0, w-1)), int(y)] for y in ys], dtype=np.int32)
            cv2.polylines(image, [pts], False, color, 3, cv2.LINE_AA)


class YOLOTrafficDetector:
    """Adaptador YOLOv8n/Ultralytics para classes COCO relacionadas ao tráfego."""
    TRAFFIC_NAMES = {"car", "truck", "bus", "motorcycle", "bicycle", "person", "traffic light", "stop sign"}

    def __init__(self, weights="yolov8n.pt", imgsz=320, conf=0.25, device=None):
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError("Instale Ultralytics: python -m pip install ultralytics") from exc
        self.model = YOLO(weights)
        self.weights = weights
        self.imgsz = int(imgsz)
        self.conf = float(conf)
        self.device = device

    def warmup(self, frame_bgr):
        self.detect(frame_bgr)

    def detect(self, frame_bgr):
        t0 = time.perf_counter()
        results = self.model.predict(source=frame_bgr, imgsz=self.imgsz,
                                     conf=self.conf, device=self.device, verbose=False)
        detections = []
        if results:
            result = results[0]
            names = result.names
            boxes = getattr(result, "boxes", None)
            if boxes is not None:
                xyxy = boxes.xyxy.cpu().numpy() if boxes.xyxy is not None else np.empty((0, 4))
                cls = boxes.cls.cpu().numpy() if boxes.cls is not None else np.empty((0,))
                confs = boxes.conf.cpu().numpy() if boxes.conf is not None else np.empty((0,))
                for box, class_id, score in zip(xyxy, cls, confs):
                    name = names.get(int(class_id), str(int(class_id))) if isinstance(names, dict) else names[int(class_id)]
                    if name not in self.TRAFFIC_NAMES:
                        continue
                    x1, y1, x2, y2 = map(float, box)
                    detections.append({"class": name, "confidence": float(score),
                                       "bbox": [x1, y1, x2, y2]})
        h, w = frame_bgr.shape[:2]
        # Heurística didática: veículo grande e próximo ao eixo da câmera.
        hazard = False
        for det in detections:
            if det["class"] not in {"car", "truck", "bus", "motorcycle"}:
                continue
            x1, y1, x2, y2 = det["bbox"]
            cx, cy = (x1+x2)/2, (y1+y2)/2
            area = max(0, x2-x1) * max(0, y2-y1)
            if 0.28*w <= cx <= 0.72*w and cy >= 0.48*h and area >= 0.008*w*h:
                hazard = True
                break
        return {"detections": detections, "count": len(detections),
                "hazard_candidate": hazard,
                "latency_ms": (time.perf_counter()-t0)*1000.0}


def draw_yolo_detections(frame_bgr, detections):
    import cv2
    out = frame_bgr.copy()
    for det in detections:
        x1, y1, x2, y2 = [int(v) for v in det["bbox"]]
        label = f"{det['class']} {det['confidence']:.2f}"
        cv2.rectangle(out, (x1, y1), (x2, y2), (40, 220, 40), 2)
        cv2.putText(out, label, (x1, max(18, y1-6)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (40, 220, 40), 1, cv2.LINE_AA)
    return out


class LucasKanadeSpeedEstimator:
    """Fluxo óptico LK; calibra px/s -> m/s com velocidade de referência do simulador."""
    def __init__(self, max_corners=200, quality=0.01, min_distance=8,
                 calibration_min_samples=20):
        self.max_corners = int(max_corners)
        self.quality = float(quality)
        self.min_distance = int(min_distance)
        self.calibration_min_samples = int(calibration_min_samples)
        self.previous_gray = None
        self.samples_flow = []
        self.samples_speed = []
        self.coefficients = None
        self.r2 = None

    def reset(self):
        self.previous_gray = None
        self.samples_flow.clear()
        self.samples_speed.clear()
        self.coefficients = None
        self.r2 = None

    def update(self, frame_bgr, dt: float, reference_speed_mps: float | None = None):
        import cv2
        t0 = time.perf_counter()
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        flow_px_s = 0.0
        tracks = 0
        if self.previous_gray is not None:
            p0 = cv2.goodFeaturesToTrack(self.previous_gray, maxCorners=self.max_corners,
                                         qualityLevel=self.quality, minDistance=self.min_distance,
                                         blockSize=7)
            if p0 is not None and len(p0):
                p1, status, error = cv2.calcOpticalFlowPyrLK(
                    self.previous_gray, gray, p0, None, winSize=(21, 21), maxLevel=3,
                    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
                if p1 is not None and status is not None:
                    valid = status.reshape(-1) == 1
                    old = p0.reshape(-1, 2)[valid]
                    new = p1.reshape(-1, 2)[valid]
                    if len(new):
                        displacement = np.linalg.norm(new - old, axis=1)
                        # Mediana reduz influência de pontos aberrantes.
                        flow_px_s = float(np.median(displacement) / max(float(dt), 1e-6))
                        tracks = int(len(new))
        self.previous_gray = gray
        if reference_speed_mps is not None and tracks >= 5 and flow_px_s > 0.05:
            self.samples_flow.append(flow_px_s)
            self.samples_speed.append(float(reference_speed_mps))
            if len(self.samples_flow) >= self.calibration_min_samples:
                x = np.asarray(self.samples_flow, dtype=float)
                y = np.asarray(self.samples_speed, dtype=float)
                if np.ptp(x) > 1e-3:
                    coeff = np.polyfit(x, y, 1)
                    pred = np.polyval(coeff, x)
                    ss_res = float(np.sum((y-pred)**2))
                    ss_tot = float(np.sum((y-y.mean())**2))
                    self.coefficients = coeff
                    self.r2 = 1.0 - ss_res/ss_tot if ss_tot > 1e-9 else 0.0
        estimated = None
        if self.coefficients is not None:
            estimated = float(max(0.0, np.polyval(self.coefficients, flow_px_s)))
        return {"flow_px_s": flow_px_s, "flow_px_frame": flow_px_s*float(dt),
                "speed_est_mps": estimated, "tracks": tracks,
                "calibration_samples": len(self.samples_flow),
                "calibration_r2": self.r2,
                "latency_ms": (time.perf_counter()-t0)*1000.0}

import numpy as np


class SplineLaneChangePlanner:
    """Spline cúbica lateral em unidades de largura de faixa (não em metros)."""
    def __init__(self, length_m: float = 45.0):
        from scipy.interpolate import CubicSpline
        self.CubicSpline = CubicSpline
        self.length_m = float(length_m)
        self.curve = None
        self.start_offset = 0.0
        self.end_offset = 0.0
        self.progress_m = 0.0
        self.active = False
        self.direction = 1

    def start(self, current_offset_norm: float, direction: int = 1, length_m: float | None = None):
        self.length_m = float(length_m or self.length_m)
        self.start_offset = float(current_offset_norm)
        self.direction = 1 if direction >= 0 else -1
        self.end_offset = self.start_offset + self.direction * 1.0
        # Inclinações nulas nas extremidades: entrada e saída suaves.
        self.curve = self.CubicSpline(
            [0.0, self.length_m], [self.start_offset, self.end_offset],
            bc_type=((1, 0.0), (1, 0.0))
        )
        self.progress_m = 0.0
        self.active = True
        return self

    def advance(self, distance_m: float):
        if self.active:
            self.progress_m = min(self.length_m, self.progress_m + max(0.0, float(distance_m)))
        return self.sample()

    def sample(self):
        if self.curve is None:
            return float(self.start_offset)
        value = float(self.curve(self.progress_m))
        if self.progress_m >= self.length_m:
            self.active = False
        return value

    def reset(self):
        self.curve = None
        self.progress_m = 0.0
        self.active = False

import numpy as np


class MetaDrivePIDController:
    """Controlador PID lateral e longitudinal, com ação MetaDrive [steering, throttle/brake]."""
    def __init__(self, target_speed_mps=12.0):
        try:
            from simple_pid import PID
        except ImportError as exc:
            raise RuntimeError("Instale simple-pid: python -m pip install simple-pid") from exc
        self.lateral = PID(0.42, 0.002, 0.12, setpoint=0.0, sample_time=None,
                           output_limits=(-0.75, 0.75))
        self.longitudinal = PID(0.16, 0.012, 0.02, setpoint=float(target_speed_mps),
                                sample_time=None, output_limits=(-1.0, 1.0))

    def compute(self, target_offset_norm: float, speed_mps: float, dt: float):
        # O sinal do offset é lane_center - image_center. Em MetaDrive, steering<0
        # corresponde à correção para a direita; simple_pid retorna setpoint-medida.
        steering = float(self.lateral(float(target_offset_norm), dt=dt))
        throttle_brake = float(self.longitudinal(float(speed_mps), dt=dt))
        return float(np.clip(steering, -1.0, 1.0)), float(np.clip(throttle_brake, -1.0, 1.0))

    def reset(self):
        self.lateral.reset()
        self.longitudinal.reset()

from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


def make_block_diagram(out_path=None):
    fig, ax = plt.subplots(figsize=(13, 5.5))
    ax.set_xlim(0, 13); ax.set_ylim(0, 6); ax.axis("off")
    boxes = [
        (0.3, 3.4, 2.1, 1.35, "CÂMERA RGB\nMetaDrive", "#DCEAF7"),
        (2.8, 3.4, 2.2, 1.35, "PERCEPÇÃO\nFaixas + YOLO + LK", "#DDF1E8"),
        (5.4, 3.4, 2.0, 1.35, "FUSÃO / ESTADO\nOffset, objetos, fluxo", "#FFF0D8"),
        (7.8, 3.4, 2.0, 1.35, "PLANEJAMENTO\nSpline + decisão", "#FCE3E3"),
        (10.2, 3.4, 2.3, 1.35, "EXECUÇÃO\nPID + ação", "#E9E2F7"),
    ]
    for x,y,w,h,title,color in boxes:
        patch = FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.12,rounding_size=0.12",
                               facecolor=color,edgecolor="#34495E",linewidth=1.4)
        ax.add_patch(patch); ax.text(x+w/2,y+h/2,title,ha="center",va="center",fontsize=10,weight="bold")
    for x1,x2 in [(2.4,2.8),(5.0,5.4),(7.4,7.8),(9.8,10.2)]:
        ax.add_patch(FancyArrowPatch((x1,4.07),(x2,4.07),arrowstyle="-|>",mutation_scale=15,linewidth=1.5,color="#34495E"))
    ax.add_patch(FancyArrowPatch((11.35,3.35),(1.35,3.35),connectionstyle="arc3,rad=-0.28",
                                 arrowstyle="-|>",mutation_scale=15,linewidth=1.3,color="#477B9C"))
    ax.text(6.3,1.55,"Ação [steering, throttle/brake] → nova observação → repetição do ciclo",
            ha="center",va="center",fontsize=11,color="#234")
    ax.text(6.3,0.75,"Medição de latência por módulo: captura | faixas | YOLO | fluxo óptico | spline | PID | step do simulador",
            ha="center",va="center",fontsize=9,color="#555")
    ax.set_title("Arquitetura modular de percepção, planejamento e execução",fontsize=16,pad=18)
    fig.tight_layout()
    out_path = Path(out_path) if out_path else RESULTS / "diagrama_blocos_pipeline.png"
    fig.savefig(out_path,dpi=180,bbox_inches="tight")
    plt.close(fig)
    return out_path

import csv
import time
from pathlib import Path
import numpy as np



def make_metadrive_env(seed=0, render=False, traffic_density=0.08, camera_size=(640, 360)):
    try:
        from metadrive import MetaDriveEnv
        from metadrive.component.sensors.rgb_camera import RGBCamera
    except ImportError as exc:
        raise RuntimeError(
            "MetaDrive não está instalado neste interpretador. Use Python 3.11 e execute "
            "python -m pip install -r requirements.txt"
        ) from exc
    width, height = camera_size
    cfg = {
        "map": "SSSSSSSSSS",
        "traffic_density": float(traffic_density),
        "start_seed": int(seed),
        "num_scenarios": 1,
        "use_render": bool(render),
        "image_observation": True,
        "norm_pixel": False,
        "stack_size": 1,
        "sensors": {"rgb_camera": (RGBCamera, int(width), int(height))},
        "vehicle_config": {"image_source": "rgb_camera"},
        "horizon": 1000,
        "log_level": 50,
    }
    return MetaDriveEnv(cfg)


def extract_frame_bgr(obs):
    import cv2
    if not isinstance(obs, dict) or "image" not in obs:
        raise RuntimeError("A observação do MetaDrive não contém obs['image']; confira image_observation/sensors/image_source.")
    frame = np.asarray(obs["image"])
    if frame.ndim == 4:
        frame = frame[..., -1]
    if frame.ndim != 3 or frame.shape[-1] not in (3, 4):
        raise ValueError(f"Formato de imagem inesperado: {frame.shape}")
    frame = frame[..., :3]
    if np.issubdtype(frame.dtype, np.floating):
        scale = 255.0 if float(frame.max()) <= 1.01 else 1.0
        frame = np.clip(frame * scale, 0, 255).astype(np.uint8)
    else:
        frame = np.clip(frame, 0, 255).astype(np.uint8)
    return cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)


def _collision(info, agent):
    keys = ("crash", "crash_vehicle", "crash_object", "crash_building")
    return any(bool(info.get(k, False)) for k in keys) or any(
        bool(getattr(agent, k, False)) for k in ("crash_vehicle", "crash_object", "crash_building", "crashed")
    )


def run_meta_pipeline(episodes=3, steps=300, seed=100, render=False,
                      yolo_every=1, lane_change_step=120, traffic_density=0.08,
                      yolo_weights="yolov8n.pt", yolo_imgsz=320,
                      flow_calibration_steps=25, save_frames=True):
    """Executa 3x300 (por padrão) e grava telemetria por step e métricas por episódio."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    lane_detector = ClassicalLaneDetector()
    yolo = YOLOTrafficDetector(weights=yolo_weights, imgsz=yolo_imgsz, conf=0.25)
    dt = 0.1  # valor de reserva; será confirmado pela configuração efetiva do ambiente.
    step_rows, episode_rows = [], []
    all_trajectories = []
    yolo_last = {"detections": [], "count": 0, "hazard_candidate": False, "latency_ms": 0.0}

    for ep in range(int(episodes)):
        env = make_metadrive_env(seed=seed + ep, render=render, traffic_density=traffic_density)
        try:
            obs, reset_info = env.reset(seed=seed + ep)
            cfg = getattr(env, "config", {})
            dt = float(cfg.get("decision_repeat", 5)) * float(cfg.get("physics_world_step_size", 0.02))
            frame = extract_frame_bgr(obs)
            if ep == 0:
                # Aquecimento e download dos pesos ficam fora da latência por step.
                yolo.warmup(frame)
            flow = LucasKanadeSpeedEstimator(calibration_min_samples=flow_calibration_steps)
            controller = MetaDrivePIDController(target_speed_mps=12.0)
            planner = SplineLaneChangePlanner(length_m=45.0)
            previous_position = np.asarray(env.agent.position, dtype=float).copy()
            distance_total = 0.0
            collision_any = False
            lane_valid_count = 0
            lane_change_trigger = "não acionada"
            lane_change_started = False
            lane_change_completed = False
            lane_change_progress = 0.0
            previous_yolo = yolo_last
            lat_total, lat_lane, lat_yolo, lat_flow, lat_plan, lat_control, lat_sim = [], [], [], [], [], [], []
            flow_abs_errors = []
            trajectory = []
            last_target_offset = 0.0
            invalid_lane_age = 0
            completed = 0
            for step in range(int(steps)):
                t_cycle = time.perf_counter()
                frame = extract_frame_bgr(obs)

                t0 = time.perf_counter()
                lane = lane_detector.detect(frame)
                lane_ms = (time.perf_counter() - t0) * 1000.0
                if lane.valid:
                    lane_valid_count += 1
                    invalid_lane_age = 0
                    last_target_offset = float(lane.offset_norm)
                else:
                    invalid_lane_age += 1

                if step % max(1, int(yolo_every)) == 0:
                    yolo_last = yolo.detect(frame)
                    yolo_ms = float(yolo_last["latency_ms"])
                    previous_yolo = yolo_last
                else:
                    yolo_ms = 0.0
                    yolo_last = previous_yolo
                yolo_age = step % max(1, int(yolo_every))

                agent_speed = float(getattr(env.agent, "speed", 0.0))
                t0 = time.perf_counter()
                flow_result = flow.update(frame, dt=dt, reference_speed_mps=agent_speed)
                flow_ms = (time.perf_counter() - t0) * 1000.0
                flow_speed = flow_result["speed_est_mps"]
                use_flow_speed = flow_speed is not None and flow_result["calibration_r2"] is not None and flow_result["calibration_r2"] >= 0.15
                speed_for_control = float(flow_speed if use_flow_speed else agent_speed)
                if flow_speed is not None:
                    flow_abs_errors.append(abs(float(flow_speed) - agent_speed))

                # O detector fornece offset em larguras de faixa; a spline desloca uma faixa.
                t0 = time.perf_counter()
                if not lane_change_started and lane.valid:
                    # A detecção YOLO central é o gatilho preferencial. O step programado
                    # garante uma demonstração reprodutível se o domínio simulado não gerar box.
                    if yolo_last["hazard_candidate"]:
                        planner.start(float(lane.offset_norm), direction=1, length_m=45.0)
                        lane_change_started = True
                        lane_change_trigger = "candidato YOLO central"
                    elif step >= int(lane_change_step):
                        planner.start(float(lane.offset_norm), direction=1, length_m=45.0)
                        lane_change_started = True
                        lane_change_trigger = "gatilho didático programado"
                if planner.active:
                    distance_increment = max(0.0, agent_speed * dt)
                    target_offset = planner.advance(distance_increment)
                    lane_change_progress = planner.progress_m
                    if not planner.active:
                        lane_change_completed = True
                else:
                    target_offset = float(lane.offset_norm) if lane.valid else last_target_offset
                plan_ms = (time.perf_counter() - t0) * 1000.0

                t0 = time.perf_counter()
                if invalid_lane_age <= 3:
                    steering, throttle_brake = controller.compute(target_offset, speed_for_control, dt)
                else:
                    # Falha de percepção persistente: degradação controlada, não continuidade cega.
                    steering, throttle_brake = 0.0, -0.35
                control_ms = (time.perf_counter() - t0) * 1000.0

                action = np.asarray([steering, throttle_brake], dtype=np.float32)
                before = np.asarray(env.agent.position, dtype=float).copy()
                t0 = time.perf_counter()
                obs, reward, terminated, truncated, info = env.step(action)
                sim_ms = (time.perf_counter() - t0) * 1000.0
                after = np.asarray(env.agent.position, dtype=float).copy()
                distance_step = float(np.linalg.norm(after[:2] - before[:2]))
                distance_total += distance_step
                collision = _collision(info, env.agent)
                collision_any = collision_any or collision
                trajectory.append(after[:2].tolist())
                completed += 1
                total_ms = (time.perf_counter() - t_cycle) * 1000.0

                lat_lane.append(lane_ms); lat_yolo.append(yolo_ms); lat_flow.append(flow_ms)
                lat_plan.append(plan_ms); lat_control.append(control_ms); lat_sim.append(sim_ms); lat_total.append(total_ms)
                step_rows.append({
                    "episode": ep + 1, "step": step, "lane_valid": bool(lane.valid),
                    "lane_offset_norm": lane.offset_norm, "lane_width_px": lane.lane_width_px,
                    "yolo_count": yolo_last["count"], "yolo_hazard_candidate": yolo_last["hazard_candidate"],
                    "yolo_age_steps": yolo_age, "flow_px_s": flow_result["flow_px_s"],
                    "flow_speed_est_mps": flow_speed, "flow_calibration_r2": flow_result["calibration_r2"],
                    "speed_reference_mps": agent_speed, "speed_used_mps": speed_for_control,
                    "target_offset_norm": target_offset, "lane_change_active": planner.active,
                    "lane_change_progress_m": lane_change_progress,
                    "steering": steering, "throttle_brake": throttle_brake,
                    "distance_step_m": distance_step, "collision": collision,
                    "latency_lane_ms": lane_ms, "latency_yolo_ms": yolo_ms,
                    "latency_flow_ms": flow_ms, "latency_planning_ms": plan_ms,
                    "latency_control_ms": control_ms, "latency_simulation_ms": sim_ms,
                    "latency_total_ms": total_ms,
                })

                if save_frames and ep == 0 and step in (0, 60, 120, 180, 240, 299):
                    import cv2
                    annotated = draw_yolo_detections(lane.overlay_bgr, yolo_last["detections"])
                    cv2.imwrite(str(RESULTS / f"metadrive_ep1_step{step:03d}.png"), annotated)
                if terminated or truncated:
                    print(f"[MetaDrive] episódio {ep+1} terminou no step {step+1}; alvo={steps}")
                    break

            all_trajectories.append(trajectory)
            episode_rows.append({
                "episode": ep + 1, "seed": seed + ep, "steps_completed": completed,
                "target_steps": int(steps), "complete_target_steps": completed == int(steps),
                "collision": collision_any, "distance_m": distance_total,
                "mean_latency_ms": float(np.mean(lat_total)) if lat_total else float("nan"),
                "p95_latency_ms": percentile(lat_total, 95),
                "mean_lane_ms": float(np.mean(lat_lane)) if lat_lane else float("nan"),
                "mean_yolo_ms": float(np.mean(lat_yolo)) if lat_yolo else float("nan"),
                "mean_flow_ms": float(np.mean(lat_flow)) if lat_flow else float("nan"),
                "mean_planning_ms": float(np.mean(lat_plan)) if lat_plan else float("nan"),
                "mean_control_ms": float(np.mean(lat_control)) if lat_control else float("nan"),
                "mean_simulation_ms": float(np.mean(lat_sim)) if lat_sim else float("nan"),
                "lane_detection_rate": lane_valid_count / max(1, completed),
                "flow_speed_mae_mps": float(np.mean(flow_abs_errors)) if flow_abs_errors else float("nan"),
                "flow_calibration_r2_final": flow.r2 if flow.r2 is not None else float("nan"),
                "lane_change_trigger": lane_change_trigger,
                "lane_change_completed": lane_change_completed,
                "resets_inside_episode": 0,
            })
            print(f"[MetaDrive] ep={ep+1} steps={completed}/{steps} collision={collision_any} "
                  f"distance={distance_total:.1f}m mean_latency={np.mean(lat_total):.2f}ms")
        finally:
            env.close()

    # CSV por step e por episódio.
    step_path = RESULTS / "metadrive_step_metrics.csv"
    if step_rows:
        with step_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(step_rows[0].keys()))
            writer.writeheader(); writer.writerows(step_rows)
    episode_path = RESULTS / "metadrive_episode_metrics.csv"
    if episode_rows:
        with episode_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(episode_rows[0].keys()))
            writer.writeheader(); writer.writerows(episode_rows)
    make_pipeline_plots(step_rows, episode_rows, all_trajectories)
    return step_rows, episode_rows


def make_pipeline_plots(step_rows, episode_rows, trajectories):
    import matplotlib.pyplot as plt
    RESULTS.mkdir(parents=True, exist_ok=True)
    if step_rows:
        fig, ax = plt.subplots(figsize=(12, 4))
        x = np.arange(len(step_rows))
        ax.plot(x, [r["latency_total_ms"] for r in step_rows], label="Pipeline total", linewidth=1)
        ax.plot(x, [r["latency_yolo_ms"] for r in step_rows], label="YOLO", alpha=0.8)
        ax.set_xlabel("Amostra de step concatenada"); ax.set_ylabel("Latência (ms)")
        ax.set_title("Latência por step — episódios MetaDrive")
        ax.grid(True, alpha=0.25); ax.legend(); fig.tight_layout()
        fig.savefig(RESULTS / "metadrive_latency_timeseries.png", dpi=160); plt.close(fig)
    if episode_rows:
        fig, ax = plt.subplots(figsize=(9, 4))
        ids = [str(r["episode"]) for r in episode_rows]
        ax.bar(ids, [r["distance_m"] for r in episode_rows])
        ax.set_xlabel("Episódio"); ax.set_ylabel("Distância acumulada (m)")
        ax.set_title("Distância percorrida por episódio")
        ax.grid(axis="y", alpha=0.25); fig.tight_layout()
        fig.savefig(RESULTS / "metadrive_distance_by_episode.png", dpi=160); plt.close(fig)
        names = ["lane", "YOLO", "flow", "planning", "control", "simulation"]
        cols = ["mean_lane_ms", "mean_yolo_ms", "mean_flow_ms", "mean_planning_ms", "mean_control_ms", "mean_simulation_ms"]
        vals = [float(np.nanmean([r[c] for r in episode_rows])) for c in cols]
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.bar(names, vals)
        ax.set_ylabel("Latência média (ms)"); ax.set_title("Custo médio por módulo")
        ax.grid(axis="y", alpha=0.25); fig.tight_layout()
        fig.savefig(RESULTS / "metadrive_module_latency.png", dpi=160); plt.close(fig)
    if trajectories:
        fig, ax = plt.subplots(figsize=(9, 5))
        for i, path in enumerate(trajectories, 1):
            arr = np.asarray(path, dtype=float)
            if len(arr): ax.plot(arr[:, 0], arr[:, 1], label=f"Episódio {i}")
        ax.set_xlabel("x global (m)"); ax.set_ylabel("y global (m)")
        ax.set_title("Trajetórias do agente MetaDrive")
        ax.grid(True, alpha=0.25); ax.legend(); fig.tight_layout()
        fig.savefig(RESULTS / "metadrive_trajectories.png", dpi=160); plt.close(fig)


def main_cli():
    import argparse
    parser = argparse.ArgumentParser(description="Pipeline integrado de percepção-planejamento-execução no MetaDrive")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--yolo-every", type=int, default=1)
    parser.add_argument("--lane-change-step", type=int, default=120)
    parser.add_argument("--traffic-density", type=float, default=0.08)
    parser.add_argument("--yolo-weights", default="yolov8n.pt")
    parser.add_argument("--yolo-imgsz", type=int, default=320)
    args = parser.parse_args()
    step_rows, episode_rows = run_meta_pipeline(
        episodes=args.episodes, steps=args.steps, seed=args.seed, render=args.render,
        yolo_every=args.yolo_every, lane_change_step=args.lane_change_step,
        traffic_density=args.traffic_density, yolo_weights=args.yolo_weights,
        yolo_imgsz=args.yolo_imgsz,
    )
    if episode_rows:
        collisions = sum(bool(r["collision"]) for r in episode_rows)
        print("\nResumo:")
        for row in episode_rows: print(row)
        print(f"Taxa de episódios com colisão: {collisions}/{len(episode_rows)} = {collisions/len(episode_rows):.1%}")
        print("CSV por step:", RESULTS / "metadrive_step_metrics.csv")
        print("CSV por episódio:", RESULTS / "metadrive_episode_metrics.csv")




def capture_frames(count=2, seed=42, render=False):
    """Captura frames sequenciais do MetaDrive para os exemplos isolados."""
    env = make_metadrive_env(seed=seed, render=render, traffic_density=0.0)
    frames = []
    try:
        obs, info = env.reset(seed=seed)
        frames.append(extract_frame_bgr(obs))
        for _ in range(max(0, int(count)-1)):
            obs, reward, terminated, truncated, info = env.step(np.asarray([0.0, 0.25], dtype=np.float32))
            frames.append(extract_frame_bgr(obs))
            if terminated or truncated:
                break
        return frames
    finally:
        env.close()


# ============================================================================
# CÓDIGO PRINCIPAL DO EXEMPLO
# ============================================================================

"""EXEMPLO 34/40 — Cronometra separadamente os módulos de percepção e execução.

Execução a partir da raiz do pacote:
    python examples/34_medicao_latencia_pipeline.py
"""

from time import perf_counter
import numpy as np

env=make_metadrive_env(seed=34,traffic_density=0.0)
try:
    obs,_=env.reset(seed=34); frame=extract_frame_bgr(obs); lane=ClassicalLaneDetector(); yolo=YOLOTrafficDetector(); yolo.warmup(frame)
    flow=LucasKanadeSpeedEstimator(); dt=float(env.config.get("decision_repeat",5))*float(env.config.get("physics_world_step_size",.02))
    for k in range(10):
        t=perf_counter(); frame=extract_frame_bgr(obs); lane.detect(frame); t1=perf_counter(); yolo.detect(frame); t2=perf_counter()
        flow.update(frame,dt,reference_speed_mps=float(env.agent.speed)); t3=perf_counter()
        obs,_,term,trunc,_=env.step(np.array([0.0,.25],dtype=np.float32)); t4=perf_counter()
        print(k,"lane_ms",(t1-t)*1000,"yolo_ms",(t2-t1)*1000,"flow_ms",(t3-t2)*1000,"step_ms",(t4-t3)*1000)
        if term or trunc: break
finally: env.close()
