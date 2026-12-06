"""Exemplo 16 — Monitorar integridade GNSS/RTK e decidir degradação."""
def avaliar_gnss(fix_type, age_corrections_s, horizontal_sigma_m, multipath_flag):
    valid = fix_type == "RTK_FIXED" and age_corrections_s < 2.0 and horizontal_sigma_m < .10 and not multipath_flag
    degraded = fix_type in ("RTK_FLOAT","DGPS") or horizontal_sigma_m >= .10 or multipath_flag
    if valid: return "NOMINAL"
    if degraded and horizontal_sigma_m < .75: return "DEGRADADO: reduzir velocidade e confiar mais em LiDAR/IMU"
    return "ODD EXIT: iniciar MRM"
print(avaliar_gnss("RTK_FIXED",.4,.03,False))
print(avaliar_gnss("RTK_FLOAT",1.5,.25,True))
