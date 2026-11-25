"""
EXEMPLO 36 — Pipeline completo dos itens A e B

OBJETIVO DIDÁTICO
Executar o fluxo completo: coletar 2.000 demonstrações, treinar BC, comparar aleatório/perito/BC em cinco episódios, treinar somente em retas, avaliar em curvas, coletar correções DAgger, retreinar por cinco épocas e comparar antes/depois.

COMO FUNCIONA
Este arquivo é autônomo: contém as importações e as funções necessárias para
realizar o experimento. Leia os comentários de cada etapa, execute o programa
e observe as imagens, tabelas ou arquivos produzidos.

COMO EXECUTAR
    python exemplos/36_pipeline_completo_item_a_item_b.py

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

import numpy as np
from metadrive import MetaDriveEnv
from metadrive.component.sensors.rgb_camera import RGBCamera

def criar_ambiente(mapa="SSSSSS", render=None, horizonte=400):
    """Cria um MetaDrive com câmera RGB e mapa procedural configurável."""
    if render is None:
        import os
        render = os.getenv("METADRIVE_RENDER", "0") == "1"
    config = {
        "use_render": render,
        "image_observation": True,
        "window_size": (160, 96),
        "norm_pixel": False,
        "stack_size": 1,
        "sensors": {"rgb_camera": (RGBCamera, 160, 96)},
        "vehicle_config": {"image_source": "rgb_camera"},
        "map": mapa,
        "traffic_density": 0.05,
        "horizon": horizonte,
        "num_scenarios": 2000,
        "start_seed": 0,
        "log_level": 50,
        "out_of_road_done": True,
        "crash_vehicle_done": False,
        "crash_object_done": False,
    }
    return MetaDriveEnv(config)

def extrair_frame(observacao):
    """Extrai o frame RGB mais recente e o converte para uint8."""
    imagem = np.asarray(observacao["image"])
    if imagem.ndim == 4:          # H x W x C x stack
        imagem = imagem[..., -1]  # último frame da pilha
    if imagem.ndim == 3 and imagem.shape[0] in (1, 3, 4) and imagem.shape[-1] not in (1, 3, 4):
        imagem = np.transpose(imagem, (1, 2, 0))
    if imagem.ndim == 2:
        imagem = np.repeat(imagem[..., None], 3, axis=-1)
    if imagem.shape[-1] == 1:
        imagem = np.repeat(imagem, 3, axis=-1)
    if imagem.dtype != np.uint8:
        if float(np.max(imagem)) <= 1.0:
            imagem = imagem * 255.0
        imagem = np.clip(imagem, 0, 255).astype(np.uint8)
    return imagem[..., :3]

def acao_perito(veiculo):
    """Consulta o PPO expert nativo do MetaDrive e limita a ação ao espaço válido."""
    from metadrive.examples import expert
    acao = np.asarray(expert(veiculo, deterministic=True), dtype=np.float32).reshape(-1)
    return np.clip(acao[:2], -1.0, 1.0)

def construir_cnn():
    """CNN do Exercício 1b adaptada para prever dois controles do veículo."""
    import tensorflow as tf
    entrada = tf.keras.Input(shape=(96, 160, 3), name="camera_rgb")
    x = tf.keras.layers.Rescaling(1.0 / 255.0)(entrada)

    # Três blocos convolucionais do Exercício 1b: Conv2D + BN + MaxPooling.
    x = tf.keras.layers.Conv2D(32, 3, padding="same", activation="relu")(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.MaxPooling2D(pool_size=(2, 2))(x)

    x = tf.keras.layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.MaxPooling2D(pool_size=(2, 2))(x)

    x = tf.keras.layers.Conv2D(128, 3, padding="same", activation="relu")(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.MaxPooling2D(pool_size=(2, 2))(x)

    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.30)(x)
    x = tf.keras.layers.Dense(64, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.50)(x)

    # No Exercício 1b a saída era um steering; aqui são dois controles.
    # Saída linear, com clipping para [-1, 1] antes de enviar ao MetaDrive.
    saida = tf.keras.layers.Dense(2, activation="linear", name="acao")(x)
    modelo = tf.keras.Model(entrada, saida, name="BC_CNN_Exercicio_1b")
    modelo.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="mse",
        metrics=["mae"]
    )
    return modelo

def preparar_imagem(frame):
    """Redimensiona para a entrada da CNN e preserva pixels como uint8."""
    from PIL import Image
    return np.asarray(Image.fromarray(frame).resize((160, 96)), dtype=np.uint8)

def coletar_demonstracoes(quantidade=2000, mapa="SCSCS", semente=10, max_episodios=300):
    """Coleta pelo menos a quantidade solicitada de pares (frame, ação perita)."""
    import time
    env = criar_ambiente(mapa=mapa, render=False, horizonte=400)
    imagens, acoes, grupos = [], [], []
    episodio = 0
    try:
        obs, info = env.reset(seed=semente)
        while len(imagens) < quantidade and episodio < max_episodios:
            veiculo = env.agent
            frame = preparar_imagem(extrair_frame(obs))
            acao = acao_perito(veiculo)
            imagens.append(frame)
            acoes.append(acao)
            grupos.append(episodio)
            obs, recompensa, terminou, truncou, info = env.step(acao)
            if terminou or truncou:
                episodio += 1
                obs, info = env.reset(seed=semente + episodio)
        if len(imagens) < quantidade:
            raise RuntimeError(
                f"Foram coletados {len(imagens)} steps; aumente max_episodios/horizonte."
            )
    finally:
        env.close()
    return (
        np.asarray(imagens, dtype=np.uint8),
        np.asarray(acoes, dtype=np.float32),
        np.asarray(grupos, dtype=np.int32)
    )

def dividir_por_episodio(imagens, acoes, grupos, fracao_validacao=0.20):
    """Separa episódios inteiros para evitar frames vizinhos nos dois conjuntos."""
    episodios = np.unique(grupos)
    rng = np.random.default_rng(123)
    rng.shuffle(episodios)
    n_val = max(1, int(np.ceil(len(episodios) * fracao_validacao)))
    episodios_val = episodios[:n_val]
    mascara_val = np.isin(grupos, episodios_val)
    if mascara_val.all() or (~mascara_val).sum() == 0:
        corte = max(1, int(0.8 * len(imagens)))
        mascara_val = np.zeros(len(imagens), dtype=bool)
        mascara_val[corte:] = True
    return imagens[~mascara_val], acoes[~mascara_val], imagens[mascara_val], acoes[mascara_val]

def treinar_bc(imagens, acoes, grupos, epocas=20, callbacks=True):
    """Treina a CNN supervisionada e retorna modelo e histórico."""
    import tensorflow as tf
    x_tr, y_tr, x_va, y_va = dividir_por_episodio(imagens, acoes, grupos)
    modelo = construir_cnn()
    lista_callbacks = []
    if callbacks:
        lista_callbacks.extend([
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=10, restore_best_weights=True
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.5, patience=4, min_lr=1e-6
            )
        ])
    historico = modelo.fit(
        x_tr, y_tr, validation_data=(x_va, y_va),
        epochs=epocas, batch_size=32, verbose=2,
        callbacks=lista_callbacks
    )
    return modelo, historico

def prever_acao(modelo, frame):
    """Executa a política BC sobre um frame."""
    entrada = preparar_imagem(frame)[None, ...]
    return np.clip(modelo.predict(entrada, verbose=0)[0], -1.0, 1.0)

def avaliar_politica(tipo, modelo=None, mapa="SCSCS", episodios=5, semente=100):
    """Mede distância, colisões e permanência na faixa em episódios independentes."""
    import pandas as pd
    env = criar_ambiente(mapa=mapa, render=False, horizonte=500)
    linhas = []
    try:
        for ep in range(episodios):
            obs, info = env.reset(seed=semente + ep)
            distancia = 0.0
            passos = 0
            dentro_faixa = 0
            colisoes = 0
            colisao_anterior = False
            pos_anterior = np.asarray(env.agent.position, dtype=np.float32)
            while True:
                veiculo = env.agent
                if tipo == "aleatoria":
                    acao = env.action_space.sample()
                elif tipo == "perito":
                    acao = acao_perito(veiculo)
                elif tipo == "bc":
                    acao = prever_acao(modelo, extrair_frame(obs))
                else:
                    raise ValueError("tipo deve ser aleatoria, perito ou bc")
                obs, recompensa, terminou, truncou, info = env.step(acao)
                pos_atual = np.asarray(env.agent.position, dtype=np.float32)
                distancia += float(np.linalg.norm(pos_atual - pos_anterior))
                pos_anterior = pos_atual
                passos += 1
                dentro_faixa += int(bool(getattr(env.agent, "on_lane", False)))
                colisao_atual = bool(
                    info.get("crash", False)
                    or info.get("crash_vehicle", False)
                    or info.get("crash_object", False)
                    or info.get("crash_building", False)
                    or info.get("crash_human", False)
                )
                if colisao_atual and not colisao_anterior:
                    colisoes += 1
                colisao_anterior = colisao_atual
                if terminou or truncou:
                    break
            linhas.append({
                "politica": tipo, "episodio": ep + 1,
                "distancia_m": distancia, "colisoes": colisoes,
                "permanencia_faixa": dentro_faixa / max(passos, 1),
                "passos": passos,
                "chegou_destino": bool(info.get("arrive_dest", False))
            })
    finally:
        env.close()
    return pd.DataFrame(linhas)

import pandas as pd
import matplotlib.pyplot as plt

# ITEM A — demonstrações variadas e treinamento BC.
x, y, g = coletar_demonstracoes(2000, mapa="SCSCS", semente=360)
modelo, hist_a = treinar_bc(x, y, g, epocas=20)
avaliacoes = pd.concat([
    avaliar_politica("aleatoria", episodios=5, semente=900),
    avaliar_politica("perito", episodios=5, semente=900),
    avaliar_politica("bc", modelo=modelo, episodios=5, semente=900)
], ignore_index=True)
avaliacoes.to_csv("resultados/item_A_metricas_5_episodios.csv", index=False)
print("ITEM A — médias:")
print(avaliacoes.groupby("politica")[["distancia_m","colisoes","permanencia_faixa"]].mean())

# ITEM B — retreino específico: modelo treinado em retas.
xr, yr, gr = coletar_demonstracoes(2000, mapa="SSSSSS", semente=361)
modelo_reta, hist_reta = treinar_bc(xr, yr, gr, epocas=20)
antes = avaliar_politica("bc", modelo=modelo_reta, mapa="SCSCS", episodios=5, semente=950)

# Consulta ao expert nos estados visitados pelo modelo em curvas.
env = criar_ambiente(mapa="SCSCS", horizonte=400)
xq, yq, erros = [], [], []
try:
    obs, info = env.reset(seed=362)
    for _ in range(400):
        frame = preparar_imagem(extrair_frame(obs))
        pred = prever_acao(modelo_reta, frame)
        alvo = acao_perito(env.agent)
        xq.append(frame); yq.append(alvo)
        erros.append(float(np.mean((pred-alvo)**2)))
        obs, reward, terminated, truncated, info = env.step(pred)
        if terminated or truncated: break
finally:
    env.close()

# Agrega apenas os estados com erro entre os 30% maiores e retreina exatamente 5 épocas.
mask = np.asarray(erros) >= np.percentile(erros, 70)
x_ag = np.concatenate([xr, np.asarray(xq)[mask]], axis=0)
y_ag = np.concatenate([yr, np.asarray(yq)[mask]], axis=0)
hist_d = modelo_reta.fit(x_ag, y_ag, epochs=5, batch_size=32,
                         validation_split=0.1, verbose=2)
depois = avaliar_politica("bc", modelo=modelo_reta, mapa="SCSCS", episodios=5, semente=950)
antes["fase"] = "antes_DAgger"; depois["fase"] = "apos_DAgger"
comp = pd.concat([antes, depois], ignore_index=True)
comp.to_csv("resultados/item_B_antes_depois_DAgger.csv", index=False)
plt.figure(figsize=(7,4))
plt.plot(hist_d.history["loss"], marker="o", label="Treino")
plt.plot(hist_d.history["val_loss"], marker="o", label="Validação")
plt.xlabel("Época"); plt.ylabel("MSE"); plt.title("Erro no retreinamento DAgger")
plt.legend(); plt.grid(alpha=.25); plt.tight_layout()
plt.savefig("resultados/item_B_curva_retreino.png", dpi=150)
print("ITEM B — médias:")
print(comp.groupby("fase")[["distancia_m","colisoes","permanencia_faixa"]].mean())
print("Correções agregadas:", int(mask.sum()), "| retreinamento: 5 épocas")
