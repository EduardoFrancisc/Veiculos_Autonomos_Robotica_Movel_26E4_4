#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Projeto final — Agente autônomo integrado no MetaDrive.
YOLOv8n + detector de faixas TP1 (BEV/HLS/Sobel/Canny/Hough/polyfit)
+ FSM de três estados (SEGUIR_FAIXA, ULTRAPASSAR, FREAR) + PID lateral/longitudinal.

Executa 5 episódios de 500 steps por padrão, gera CSVs e grava a tela no episódio 1.
MetaDrive usa ação [steering, throttle_brake]. A calibração BEV é inicial e precisa
ser conferida visualmente para a resolução/lente usadas no computador de execução.
"""
import argparse, csv, json, math, time, warnings
from pathlib import Path
import cv2
import numpy as np
import torch
from ultralytics import YOLO
from scipy.interpolate import CubicSpline
from simple_pid import PID as SimplePID
from metadrive.envs.metadrive_env import MetaDriveEnv
from metadrive.component.sensors.rgb_camera import RGBCamera

class PID:
    """Adaptador para simple-pid: setpoint dinâmico, output_limits e dt explícito."""
    def __init__(self, kp, ki, kd, low=-1.0, high=1.0):
        self.controller = SimplePID(
            Kp=float(kp), Ki=float(ki), Kd=float(kd),
            setpoint=0.0, output_limits=(float(low), float(high)),
            sample_time=None
        )

    def reset(self):
        self.controller.reset()

    def update(self, setpoint, measurement, dt):
        self.controller.setpoint = float(setpoint)
        return float(self.controller(float(measurement), dt=max(float(dt), 1e-4)))

class TP1LaneDetector:
    """Adaptação do TP1-3a/3b. Recalibrar os quatro pontos BEV para a câmera MetaDrive."""
    def __init__(self):
        self.previous_left = None
        self.previous_right = None
        self.alpha = 0.25
        self.src_ratio = [(0.44,0.63),(0.56,0.63),(0.88,0.94),(0.16,0.94)]
        self.dst_ratio = [(0.22,0.0),(0.78,0.0),(0.78,1.0),(0.22,1.0)]

    def reset(self):
        self.previous_left = None
        self.previous_right = None

    def detect(self, frame_bgr):
        h, w = frame_bgr.shape[:2]
        src = np.float32([[x*w,y*h] for x,y in self.src_ratio])
        dst = np.float32([[x*w,y*h] for x,y in self.dst_ratio])
        M = cv2.getPerspectiveTransform(src,dst)
        Minv = cv2.getPerspectiveTransform(dst,src)
        bev = cv2.warpPerspective(frame_bgr,M,(w,h))
        hls = cv2.cvtColor(bev,cv2.COLOR_BGR2HLS)
        L,S = hls[:,:,1],hls[:,:,2]
        gray = cv2.cvtColor(bev,cv2.COLOR_BGR2GRAY)
        sobel = cv2.Sobel(gray,cv2.CV_64F,1,0,ksize=3)
        sobel = np.uint8(255*np.abs(sobel)/(np.max(np.abs(sobel))+1e-9))
        mask = np.zeros_like(gray)
        mask[((S>=80)&(L>60)) | (L>=165) | ((sobel>=25)&(L>80))] = 255
        edges = cv2.Canny(mask,50,150)
        lines = cv2.HoughLinesP(edges,1,np.pi/180,25,minLineLength=25,maxLineGap=60)
        ys,xs = np.nonzero(mask)
        mid = w//2
        left = (xs<mid)&(xs>w*.08)
        right = (xs>=mid)&(xs<w*.92)
        left_fit = self.previous_left
        right_fit = self.previous_right
        if int(left.sum()) > 100:
            fit = np.polyfit(ys[left],xs[left],2)
            left_fit = fit if left_fit is None else self.alpha*fit+(1-self.alpha)*left_fit
            self.previous_left = left_fit
        if int(right.sum()) > 100:
            fit = np.polyfit(ys[right],xs[right],2)
            right_fit = fit if right_fit is None else self.alpha*fit+(1-self.alpha)*right_fit
            self.previous_right = right_fit
        if left_fit is None or right_fit is None:
            return {"valid":False,"offset_norm":None,"lane_width_px":None,
                    "curvature_px":None,"mask":mask,"bev":bev,"overlay":frame_bgr.copy(),
                    "hough_count":0 if lines is None else len(lines)}
        y_eval = h-1
        xl = float(np.polyval(left_fit,y_eval))
        xr = float(np.polyval(right_fit,y_eval))
        lane_width = xr-xl
        if not (0.20*w < lane_width < 0.90*w):
            return {"valid":False,"offset_norm":None,"lane_width_px":None,
                    "curvature_px":None,"mask":mask,"bev":bev,"overlay":frame_bgr.copy(),
                    "hough_count":0 if lines is None else len(lines)}
        center = (xl+xr)/2.0
        offset_px = w/2.0-center
        offset_norm = offset_px/lane_width
        # Curvatura em coordenadas de imagem: não converter para metros sem calibração da câmera MetaDrive.
        def curvature_px(fit):
            a,b=fit[0],fit[1]
            return ((1+(2*a*y_eval+b)**2)**1.5)/(2*abs(a)+1e-7)
        curv = float(min(9999.0,(curvature_px(left_fit)+curvature_px(right_fit))/2))
        plot_y=np.linspace(0,h-1,h)
        lx=np.polyval(left_fit,plot_y); rx=np.polyval(right_fit,plot_y)
        warp=np.zeros((h,w,3),dtype=np.uint8)
        pts_l=np.array([np.transpose(np.vstack([lx,plot_y]))])
        pts_r=np.array([np.flipud(np.transpose(np.vstack([rx,plot_y])))])
        pts=np.hstack((pts_l,pts_r))
        cv2.fillPoly(warp,np.int_([pts]),(0,180,0))
        cv2.polylines(warp,np.int_([pts_l]),False,(0,0,255),3)
        cv2.polylines(warp,np.int_([pts_r]),False,(255,0,0),3)
        overlay=cv2.addWeighted(frame_bgr,1.0,cv2.warpPerspective(warp,Minv,(w,h)),.35,0)
        return {"valid":True,"offset_norm":float(offset_norm),"lane_width_px":float(lane_width),
                "curvature_px":curv,"mask":mask,"bev":bev,"overlay":overlay,
                "hough_count":0 if lines is None else len(lines)}

class YOLOTrafficDetector:
    """YOLOv8n para pessoas e usuários viários; caixa 2D é risco visual, não distância métrica."""
    CLASS_IDS = [0,1,2,3,5,7]
    def __init__(self, weights="yolov8n.pt", imgsz=416, conf=.25, device="auto"):
        self.model=YOLO(weights)
        self.imgsz=int(imgsz); self.conf=float(conf)
        self.device=(0 if torch.cuda.is_available() else "cpu") if device=="auto" else device
        self.names=self.model.names
        self.model.predict(np.zeros((360,640,3),dtype=np.uint8),imgsz=self.imgsz,
                           classes=self.CLASS_IDS,device=self.device,verbose=False)

    def detect(self, frame):
        result=self.model.predict(frame,imgsz=self.imgsz,conf=self.conf,
                                  classes=self.CLASS_IDS,device=self.device,verbose=False)[0]
        detections=[]
        for box in result.boxes:
            x1,y1,x2,y2=[float(v) for v in box.xyxy[0].tolist()]
            cid=int(box.cls[0]); score=float(box.conf[0])
            detections.append({"class_id":cid,"class":self.names[cid],"confidence":score,
                               "box":[x1,y1,x2,y2]})
        return detections

    def annotate(self, frame, detections):
        out=frame.copy()
        for d in detections:
            x1,y1,x2,y2=map(int,d["box"])
            cv2.rectangle(out,(x1,y1),(x2,y2),(0,200,255),2)
            cv2.putText(out,f'{d["class"]} {d["confidence"]:.2f}',(x1,max(18,y1-5)),
                        cv2.FONT_HERSHEY_SIMPLEX,.45,(0,200,255),1,cv2.LINE_AA)
        return out

def assess_hazards(detections, width, height):
    people=[]
    vehicles=[]
    for d in detections:
        x1,y1,x2,y2=d["box"]
        cx=((x1+x2)/2)/width
        bottom=y2/height
        area=((x2-x1)*(y2-y1))/(width*height)
        item={**d,"cx":cx,"bottom":bottom,"area":area}
        if d["class"]=="person":
            people.append(item)
        elif d["class"] in ("car","truck","bus","motorcycle","bicycle"):
            vehicles.append(item)
    pedestrian_close=any(.18<=p["cx"]<=.82 and p["bottom"]>.48 and p["area"]>.003 for p in people)
    front_vehicle=any(.34<=v["cx"]<=.66 and v["bottom"]>.56 and v["area"]>.008 for v in vehicles)
    left_blocked=any(v["cx"]<.43 and v["bottom"]>.48 and v["area"]>.004 for v in vehicles+people)
    right_blocked=any(v["cx"]>.57 and v["bottom"]>.48 and v["area"]>.004 for v in vehicles+people)
    return {"pedestrian_close":pedestrian_close,"front_vehicle":front_vehicle,
            "left_clear":not left_blocked,"right_clear":not right_blocked,
            "vehicle_count":len(vehicles),"person_count":len(people)}

class LaneChangeProfile:
    """Referência lateral suave em unidades de largura de faixa."""
    def __init__(self):
        self.active=False; self.start_step=0; self.duration=45; self.spline=None
    def start(self,current,target,step,duration=45):
        self.start_step=step; self.duration=duration
        self.spline=CubicSpline([0,.5,1],[current,(current+target)/2,target],
                                bc_type=((1,0),(1,0)))
        self.active=True
    def value(self,step):
        if not self.active or self.spline is None: return 0.0
        t=float(np.clip((step-self.start_step)/max(1,self.duration),0,1))
        value=float(self.spline(t))
        if t>=1: self.active=False
        return value

class DecisionFSM:
    """FSM de três estados conforme o enunciado; emergência tem prioridade."""
    def __init__(self):
        self.state="SEGUIR_FAIXA"; self.enter_step=0; self.last_clear_step=0
        self.target_shift=0.0; self.lane_change=LaneChangeProfile()
        self.lane_loss_count=0; self.clear_count=0

    def update(self, hazards, lane, step):
        self.lane_loss_count=0 if lane["valid"] else self.lane_loss_count+1
        severe_lane_error=lane["valid"] and abs(lane["offset_norm"])>.62
        if hazards["pedestrian_close"] or severe_lane_error or self.lane_loss_count>=4:
            self.state="FREAR"; self.clear_count=0
            return self.state,0.0,"risco frontal/pedestre ou percepção de faixa inválida"
        if self.state=="FREAR":
            if not hazards["front_vehicle"] and not hazards["pedestrian_close"] and lane["valid"]:
                self.clear_count+=1
            else:
                self.clear_count=0
            if self.clear_count>=12:
                self.state="SEGUIR_FAIXA"; self.enter_step=step
            else:
                return self.state,0.0,"aguardando condição estável para retomar"
        if self.state=="ULTRAPASSAR":
            if step-self.enter_step < 65 and hazards["front_vehicle"]:
                target=self.lane_change.value(step)
                return self.state,target,"manobra lateral temporizada; validar lacuna no simulador"
            self.state="SEGUIR_FAIXA"; self.enter_step=step
            self.lane_change.active=False
        if hazards["front_vehicle"]:
            if hazards["left_clear"]:
                shift=-0.75
            elif hazards["right_clear"]:
                shift=0.75
            else:
                self.state="FREAR"; self.clear_count=0
                return self.state,0.0,"obstáculo frontal sem lacuna lateral visualmente livre"
            current=lane["offset_norm"] if lane["valid"] else 0.0
            self.lane_change.start(current,shift,step)
            self.state="ULTRAPASSAR"; self.enter_step=step
            return self.state,self.lane_change.value(step),"obstáculo frontal; iniciar desvio didático"
        return "SEGUIR_FAIXA",0.0,"faixa e corredor frontal sem risco visual próximo"

def frame_from_observation(obs):
    if not isinstance(obs,dict) or "image" not in obs:
        raise RuntimeError("Observação MetaDrive não contém a chave 'image'.")
    image=np.asarray(obs["image"])
    if image.ndim==4: image=image[...,-1]
    if image.ndim!=3 or image.shape[-1]<3:
        raise RuntimeError(f"Formato de imagem inesperado: {image.shape}")
    image=image[...,:3]
    if np.issubdtype(image.dtype,np.floating):
        image=np.clip(image*(255.0 if image.max()<=1.01 else 1.0),0,255).astype(np.uint8)
    else: image=np.clip(image,0,255).astype(np.uint8)
    return cv2.cvtColor(image,cv2.COLOR_RGB2BGR)

def collision_flags(info, agent):
    keys=("crash_vehicle","crash_object","crash_human","crash_building","crash_sidewalk")
    return {k:bool(info.get(k,False) or getattr(agent,k,False)) for k in keys}

def create_environment(args):
    cfg={
        "use_render":bool(args.render),"image_observation":True,"norm_pixel":False,"stack_size":1,
        "sensors":{"rgb_camera":(RGBCamera,args.width,args.height)},
        "vehicle_config":{"image_source":"rgb_camera"},
        "traffic_density":float(args.traffic_density),"horizon":int(args.steps),
        "start_seed":int(args.seed),"num_scenarios":max(1024,args.episodes*4),
        "decision_repeat":5,"physics_world_step_size":.02,"log_level":50,
        "crash_vehicle_done":False,"crash_object_done":False,"crash_human_done":False,
        "out_of_road_done":False,"on_continuous_line_done":False,"out_of_route_done":False
    }
    return MetaDriveEnv(cfg)

class ScreenRecorder:
    """Captura o desktop; mantenha a janela do MetaDrive visível e em primeiro plano."""
    def __init__(self,path,fps=20):
        from mss import mss
        self.sct=mss()
        self.monitor=self.sct.monitors[1]
        size=(self.monitor["width"],self.monitor["height"])
        self.writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*"mp4v"),fps,size)
        if not self.writer.isOpened():
            raise RuntimeError("Não foi possível abrir VideoWriter para a gravação de tela.")
    def write(self):
        frame=np.asarray(self.sct.grab(self.monitor))
        self.writer.write(cv2.cvtColor(frame,cv2.COLOR_BGRA2BGR))
    def close(self):
        self.writer.release()
        self.sct.close()

def write_csv(path, rows):
    if not rows: return
    with Path(path).open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0].keys()))
        writer.writeheader();writer.writerows(rows)

def main():
    parser=argparse.ArgumentParser(description="Agente integrado YOLOv8n + TP1 + FSM + PID no MetaDrive")
    parser.add_argument("--episodes",type=int,default=5)
    parser.add_argument("--steps",type=int,default=500)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--width",type=int,default=640)
    parser.add_argument("--height",type=int,default=360)
    parser.add_argument("--traffic-density",type=float,default=.10)
    parser.add_argument("--imgsz",type=int,default=416)
    parser.add_argument("--device",default="auto")
    parser.add_argument("--render",dest="render",action="store_true",default=True)
    parser.add_argument("--no-render",dest="render",action="store_false")
    parser.add_argument("--record-screen",dest="record_screen",action="store_true",default=True)
    parser.add_argument("--no-screen-record",dest="record_screen",action="store_false")
    parser.add_argument("--output",default="results_final")
    args=parser.parse_args()
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    print("Carregando YOLOv8n e aquecendo modelo...")
    yolo=YOLOTrafficDetector(imgsz=args.imgsz,device=args.device)
    env=create_environment(args)
    episode_rows=[]; step_rows=[]
    screen_recorder=None; camera_writer=None
    try:
        for ep in range(args.episodes):
            print(f"\n=== EPISÓDIO {ep+1}/{args.episodes} ===")
            obs,info=env.reset(seed=args.seed+ep)
            lane_detector=TP1LaneDetector(); fsm=DecisionFSM()
            pid_lat=PID(1.00,.015,.08,low=-1,high=1)
            pid_speed=PID(.18,.015,.01,low=-1,high=1)
            dt=float(env.config.get("decision_repeat",5))*float(env.config.get("physics_world_step_size",.02))
            lane_age=0; last_offset=0.0
            pipeline_times=[]; cycle_times=[]; positions=[np.asarray(env.agent.position,dtype=float).copy()]
            collision_episode=False; collision_steps=0; previous_collision=False
            lane_inside_count=0; lane_valid_count=0; states={}
            detections_total=0; actual_steps=0
            if ep==0 and args.record_screen and args.render:
                try:
                    screen_recorder=ScreenRecorder(out/"screen_episode_01.mp4",fps=10)
                    print("Gravação de tela ativada:",out/"screen_episode_01.mp4")
                except Exception as exc:
                    print("AVISO: gravação de tela indisponível:",exc)
            if ep==0:
                camera_writer=cv2.VideoWriter(str(out/"camera_episode_01.mp4"),
                    cv2.VideoWriter_fourcc(*"mp4v"),10,(args.width,args.height))
            for step in range(args.steps):
                t_pipeline=time.perf_counter()
                frame=frame_from_observation(obs)
                lane=lane_detector.detect(frame)
                if lane["valid"]:
                    lane_age=0; last_offset=lane["offset_norm"]; lane_valid_count+=1
                else:
                    lane_age+=1
                detections=yolo.detect(frame)
                detections_total+=len(detections)
                hazards=assess_hazards(detections,frame.shape[1],frame.shape[0])
                state,target_offset,reason=fsm.update(hazards,lane,step)
                states[state]=states.get(state,0)+1
                measured_offset=lane["offset_norm"] if lane["valid"] else last_offset
                if state=="FREAR":
                    target_speed=0.0
                else:
                    target_speed=4.0 if state=="ULTRAPASSAR" else 3.5
                # No MetaDrive, a convenção de steering é invertida em relação ao sinal do offset TP1: inverter a saída corrige o desvio.
                steering=-pid_lat.update(target_offset,measured_offset,dt)
                agent=env.agent
                speed=float(getattr(agent,"speed",0.0))
                throttle=pid_speed.update(target_speed,speed,dt)
                if state=="FREAR":
                    throttle=-.85
                pipeline_s=time.perf_counter()-t_pipeline
                pipeline_times.append(pipeline_s)
                t_step=time.perf_counter()
                action=np.array([steering,throttle],dtype=np.float32)  # MetaDrive: [direção, acelerador/freio]
                obs,reward,terminated,truncated,info=env.step(action)
                sim_s=time.perf_counter()-t_step
                cycle_times.append(pipeline_s+sim_s)
                actual_steps+=1
                agent=env.agent
                pos=np.asarray(getattr(agent,"position",[0,0]),dtype=float).copy()
                positions.append(pos)
                flags=collision_flags(info,agent)
                collided=any(flags.values())
                if collided and not previous_collision:
                    collision_steps+=1
                collision_episode=collision_episode or collided
                previous_collision=collided
                within=bool(lane["valid"] and abs(lane["offset_norm"])<=.45)
                lane_inside_count+=int(within)
                annotated=yolo.annotate(lane["overlay"] if lane["valid"] else frame,detections)
                color=(0,200,0) if state=="SEGUIR_FAIXA" else ((0,165,255) if state=="ULTRAPASSAR" else (0,0,255))
                cv2.putText(annotated,f"{state} | offset={measured_offset:+.3f} | steer={steering:+.2f} | thr={throttle:+.2f}",
                            (8,22),cv2.FONT_HERSHEY_SIMPLEX,.48,color,1,cv2.LINE_AA)
                cv2.putText(annotated,f"lane_valid={lane['valid']} | detections={len(detections)} | collision={collided}",
                            (8,43),cv2.FONT_HERSHEY_SIMPLEX,.42,(255,255,255),1,cv2.LINE_AA)
                if ep==0 and camera_writer is not None:
                    camera_writer.write(annotated)
                if args.render:
                    try: env.render()
                    except Exception: pass
                if screen_recorder is not None:
                    screen_recorder.write()
                step_rows.append({
                    "episode":ep+1,"step":step+1,"state":state,"reason":reason,
                    "lane_valid":int(lane["valid"]),"lane_offset_norm":measured_offset,
                    "within_lane_proxy":int(within),"detections":len(detections),
                    "persons":hazards["person_count"],"vehicles":hazards["vehicle_count"],
                    "steering":steering,"throttle_brake":throttle,"speed_mps":speed,
                    "reward":float(reward),"pipeline_ms":pipeline_s*1000,
                    "closed_loop_ms":(pipeline_s+sim_s)*1000,"collision":int(collided)
                })
                if args.render:
                    try: env.render()
                    except Exception: pass
                if (step+1)%100==0:
                    print(f"step {step+1}/{args.steps} | estado={state} | offset={measured_offset:+.3f} | FPS pipeline={1/np.mean(pipeline_times):.2f}")
                if (terminated or truncated) and step<args.steps-1:
                    print("AVISO: episódio terminou antes dos 500 steps; verificar condição terminal/configuração.")
                    break
            if positions:
                distance=sum(float(np.linalg.norm(positions[i]-positions[i-1])) for i in range(1,len(positions)))
            else:
                distance=0.0
            fps_pipeline=float(1/np.mean(pipeline_times)) if pipeline_times else 0.0
            fps_closed=float(1/np.mean(cycle_times)) if cycle_times else 0.0
            lane_pct=100.0*lane_inside_count/max(1,actual_steps)
            row={
                "episode":ep+1,"steps_executed":actual_steps,"fps_pipeline_mean":round(fps_pipeline,3),
                "fps_closed_loop_mean":round(fps_closed,3),"collision":int(collision_episode),
                "collision_events_proxy":collision_steps,"collision_rate_pct_episode":100.0*int(collision_episode),
                "distance_m":round(distance,3),"lane_time_pct":round(lane_pct,2),
                "lane_valid_pct":round(100*lane_valid_count/max(1,actual_steps),2),
                "mean_yolo_detections_per_step":round(detections_total/max(1,actual_steps),3),
                "state_steps":json.dumps(states,ensure_ascii=False)
            }
            episode_rows.append(row)
            print("Resumo episódio:",row)
            if ep==0 and camera_writer is not None:
                camera_writer.release();camera_writer=None
            if screen_recorder is not None:
                screen_recorder.close();screen_recorder=None
        write_csv(out/"episodios_metricas.csv",episode_rows)
        write_csv(out/"steps_metricas.csv",step_rows)
        aggregate={
            "episodes":len(episode_rows),
            "steps_requested_per_episode":args.steps,
            "fps_pipeline_mean":round(float(np.mean([r["fps_pipeline_mean"] for r in episode_rows])),3),
            "collision_rate_pct":round(100*float(np.mean([r["collision"] for r in episode_rows])),2),
            "distance_mean_m":round(float(np.mean([r["distance_m"] for r in episode_rows])),3),
            "lane_time_mean_pct":round(float(np.mean([r["lane_time_pct"] for r in episode_rows])),2),
            "fps_closed_loop_mean":round(float(np.mean([r["fps_closed_loop_mean"] for r in episode_rows])),3)
        }
        (out/"resumo_agregado.json").write_text(json.dumps(aggregate,indent=2,ensure_ascii=False),encoding="utf-8")
        table="| Episódio | FPS pipeline | Colisão | Distância (m) | Tempo dentro da faixa (%) |\n|---:|---:|---:|---:|---:|\n"
        for r in episode_rows:
            table+=f'| {r["episode"]} | {r["fps_pipeline_mean"]:.2f} | {r["collision"]} | {r["distance_m"]:.2f} | {r["lane_time_pct"]:.2f} |\n'
        table+="\nMédia: **{fps_pipeline_mean:.2f} FPS**, **{collision_rate_pct:.1f}%** dos episódios com colisão, **{distance_mean_m:.2f} m** e **{lane_time_mean_pct:.2f}%** do tempo dentro da faixa (proxy visual).".format(**aggregate)
        (out/"tabela_final.md").write_text(table,encoding="utf-8")
        print("\nRESULTADO AGREGADO:",json.dumps(aggregate,indent=2,ensure_ascii=False))
        print("Arquivos gerados em:",out.resolve())
        if args.record_screen and args.render and not (out/"screen_episode_01.mp4").exists():
            print("ATENÇÃO: vídeo de tela não foi criado. Execute em desktop com MetaDrive visível.")
    finally:
        if camera_writer is not None: camera_writer.release()
        if screen_recorder is not None: screen_recorder.close()
        env.close()

if __name__=="__main__":
    main()
