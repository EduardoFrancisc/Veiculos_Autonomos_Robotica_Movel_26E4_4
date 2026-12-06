"""Exemplo 01 — Definir ODD, DDT e MRC para um shuttle universitário."""
ODD = {
    "area": "vias internas mapeadas do campus",
    "max_speed_kmh": 15,
    "weather": ["seco", "chuva leve validada"],
    "visibility": "mínimo validado em ensaios",
    "roads": ["pavimentadas", "geofence ativa"],
    "excluded": ["alagamento", "neblina densa", "obras não mapeadas"],
}
DDT = ["controle lateral", "controle longitudinal", "detecção e resposta a objetos", "planejamento tático"]
MRC = ["desacelerar", "selecionar local de parada compatível", "parar de forma estável", "sinalizar falha"]
print("ODD:", ODD)
print("DDT:", DDT)
print("Fallback/MRC:", MRC)
print("A operação L4 exige que o ADS execute a DDT e o fallback dentro do ODD.")
