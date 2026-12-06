"""Exemplo 24 — Fusão simples de estado de faixa e detecções YOLO."""
def fundir(lane_result, detections, frame_timestamp, now_timestamp):
    age=now_timestamp-frame_timestamp
    valid=lane_result.get("valid",False) and age<.15
    people=[d for d in detections if d["class"]=="person"]
    vehicles=[d for d in detections if d["class"] in ("car","truck","bus","motorcycle")]
    return {"lane_valid":valid,"lane_offset":lane_result.get("offset_norm"),
            "people_count":len(people),"vehicle_count":len(vehicles),
            "perception_age_s":age,"validity":"VALID" if valid else "DEGRADED"}
lane={"valid":True,"offset_norm":.08}
objects=[{"class":"person","confidence":.88},{"class":"car","confidence":.94}]
print(fundir(lane,objects,10.0,10.04))
