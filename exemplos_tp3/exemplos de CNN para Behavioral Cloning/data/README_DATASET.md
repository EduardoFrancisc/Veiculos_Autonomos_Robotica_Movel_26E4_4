# Dataset de Behavioral Cloning

Este exercício não usa um dataset de imagens fixo. O conjunto de demonstrações é gerado
diretamente no MetaDrive pela política expert.

Execute `python exemplos/13_coletar_2000_steps.py` para produzir:
`resultados/demonstracoes_2000.npz`.

O NPZ contém:
- `images`: frames RGB uint8;
- `actions`: ações float32 `[steering, throttle/brake]`;
- `episode_ids`: identificadores de episódios;
- `map_name`: mapa da coleta.

A segunda componente é o controle normalizado de aceleração/frenagem do MetaDrive; não é
aceleração física em m/s². Não existe dataset estático anexado porque os rótulos são
produzidos pelo expert durante a simulação.
