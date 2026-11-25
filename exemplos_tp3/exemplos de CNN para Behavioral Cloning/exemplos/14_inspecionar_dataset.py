"""
EXEMPLO 14 — Inspecionar o dataset de demonstrações

OBJETIVO DIDÁTICO
Verificar dimensões, tipos, amplitude das ações e quantidade de episódios antes do treinamento. Essa checagem detecta dados vazios, imagens malformadas e ações fora do intervalo esperado.

COMO FUNCIONA
Este arquivo é autônomo: contém as importações e as funções necessárias para
realizar o experimento. Leia os comentários de cada etapa, execute o programa
e observe as imagens, tabelas ou arquivos produzidos.

COMO EXECUTAR
    python exemplos/14_inspecionar_dataset.py

REQUISITOS
Consulte requirements.txt e o README da pasta VSCode. Os exemplos que usam
MetaDrive precisam que o simulador esteja instalado e que seus assets tenham
sido baixados pelo comando `python -m metadrive.pull_asset`.

OBSERVAÇÃO
O ambiente é simulado. Os resultados são didáticos e não demonstram segurança
para condução de veículos reais.
"""

from pathlib import Path
Path("resultados").mkdir(parents=True, exist_ok=True)

from pathlib import Path
import numpy as np

arquivo = Path("resultados/demonstracoes_2000.npz")
if arquivo.exists():
    dados = np.load(arquivo)
    imagens, acoes, grupos = dados["images"], dados["actions"], dados["episode_ids"]
    print("Inspecionando dataset real coletado do MetaDrive.")
else:
    # Fallback didático para permitir testar este arquivo isoladamente.
    # Para o exercício oficial, gere as demonstrações com o exemplo 13.
    rng = np.random.default_rng(14)
    imagens = rng.integers(0, 256, size=(100, 96, 160, 3), dtype=np.uint8)
    acoes = rng.uniform(-1, 1, size=(100, 2)).astype(np.float32)
    grupos = np.repeat(np.arange(5), 20)
    print("Arquivo de demonstração não encontrado: usando amostra artificial de inspeção.")
print("Imagens:", imagens.shape, imagens.dtype)
print("Ações:", acoes.shape, acoes.dtype)
print("Episódios:", np.unique(grupos))
print("Steering: min/max", acoes[:, 0].min(), acoes[:, 0].max())
print("Throttle/brake: min/max", acoes[:, 1].min(), acoes[:, 1].max())
assert len(imagens) > 0
assert imagens.shape[0] == acoes.shape[0] == grupos.shape[0]
