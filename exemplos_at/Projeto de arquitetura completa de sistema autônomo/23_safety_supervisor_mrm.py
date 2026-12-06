"""Exemplo 23 — Safety supervisor independente da política nominal."""
def safety_supervisor(frame_age_ms, lane_valid, localization_sigma_m, heartbeat_ok, pedestrian_close):
    if not heartbeat_ok:
        return "MRM: comando de segurança independente"
    if pedestrian_close:
        return "FREIO IMEDIATO / CEDER PASSAGEM"
    if frame_age_ms>150 or not lane_valid or localization_sigma_m>.5:
        return "MODO DEGRADADO: limitar velocidade e preparar MRM"
    return "NOMINAL"
for s in [(30,True,.03,True,False),(220,True,.03,True,False),(20,True,.02,False,False)]:
    print(safety_supervisor(*s))
