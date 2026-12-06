"""Exemplo 19 — FSM de três estados exigidos: SEGUIR_FAIXA, ULTRAPASSAR e FREAR."""
from enum import Enum

class Estado(Enum):
    SEGUIR_FAIXA=1
    ULTRAPASSAR=2
    FREAR=3

def transicao(estado, pessoa_proxima, veiculo_lento, faixa_adjacente_livre, faixa_valida, desvio):
    # Prioridade: risco a pedestre e perda de faixa prevalecem sobre ultrapassagem.
    if pessoa_proxima or not faixa_valida or abs(desvio)>.60:
        return Estado.FREAR
    if estado==Estado.FREAR and veiculo_lento and not faixa_adjacente_livre:
        return Estado.FREAR
    if veiculo_lento and faixa_adjacente_livre:
        return Estado.ULTRAPASSAR
    return Estado.SEGUIR_FAIXA

s=Estado.SEGUIR_FAIXA
for signals in [(False,True,True,True,.02),(False,False,False,True,.01),(True,False,True,True,0)]:
    s=transicao(s,*signals)
    print("Estado:",s.name)
