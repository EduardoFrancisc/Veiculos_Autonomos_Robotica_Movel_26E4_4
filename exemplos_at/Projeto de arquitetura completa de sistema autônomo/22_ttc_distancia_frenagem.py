"""Exemplo 22 — TTC e distância de frenagem como sinais de risco."""
def risco(distancia_m, velocidade_ego, velocidade_objeto, desaceleracao=3.0, atraso_s=.2):
    closing=velocidade_ego-velocidade_objeto
    ttc=float("inf") if closing<=0 else distancia_m/closing
    d_brake=velocidade_ego**2/(2*desaceleracao)+velocidade_ego*atraso_s
    return {"ttc_s":ttc,"distancia_frenagem_m":d_brake,
            "risco":ttc<2.0 or distancia_m<d_brake}
print(risco(12,5,1))
