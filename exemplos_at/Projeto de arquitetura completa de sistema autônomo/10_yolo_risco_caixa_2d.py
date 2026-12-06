"""Exemplo 10 — Heurística didática de risco por posição e área da bounding box."""
def avaliar_caixa(box, largura, altura):
    x1,y1,x2,y2=box
    cx=((x1+x2)/2)/largura
    bottom=y2/altura
    area=((x2-x1)*(y2-y1))/(largura*altura)
    central=(.30<=cx<=.70)
    close_visual=(bottom>.58 and area>.008)
    return {"centro_x_norm":cx,"base_y_norm":bottom,"area_norm":area,
            "risco_frontal":bool(central and close_visual)}

box=[250,170,390,330]
print(avaliar_caixa(box,640,360))
print("A caixa 2D não fornece distância métrica nem TTC; é apenas um gatilho visual.")
