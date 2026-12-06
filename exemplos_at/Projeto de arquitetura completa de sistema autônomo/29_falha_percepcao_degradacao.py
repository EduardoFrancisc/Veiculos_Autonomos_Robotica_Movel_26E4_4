"""Exemplo 29 — Injeção de falha de percepção e degradação graciosa."""
def supervisor(lane_ok, yolo_fresh, localization_ok, failure_duration):
    if not localization_ok:
        return "MRM: localização sem integridade"
    if not yolo_fresh:
        return "REDUZIR: limitar velocidade e proibir ultrapassagem"
    if not lane_ok and failure_duration<.3:
        return "DEGRADADO: manter apenas correção limitada por curto prazo"
    if not lane_ok:
        return "FREAR: perda persistente de faixa"
    return "NOMINAL"
tests=[(True,True,True,0),(False,True,True,.1),(False,True,True,.5),(True,False,True,0)]
for t in tests: print(t,"->",supervisor(*t))
