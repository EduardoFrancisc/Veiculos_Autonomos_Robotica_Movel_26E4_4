"""
TP3 - EX3 - Item A: Behavioral Cloning no MetaDrive com CNN de Regressao (Exercicio 1b).

Descricao:
1. Coleta dataset de demonstracoes peritas (>= 2000 steps) de pares (frame_rgb, acao_continua)
   com acoes continuas de estercamento (steering) e aceleracao/frenagem (throttle/brake).
2. Treina a arquitetura CNN de regressao do Exercicio 1b adaptada para 2 saidas continuas.
3. Carrega o modelo treinado e o utiliza como politica em modo closed-loop (avaliacao).
4. Avalia e compara 5 episodios da politica aleatoria, do agente perito e da politica BC.
5. Gera:
   - Feed gravado da camera do MetaDrive com HUD do agente BC em execucao (.gif e .png);
   - Tabela comparativa e graficos das politicas (.csv e .png);
   - CSV detalhado com todas as metricas dos 5 episodios por politica.
"""

from __future__ import annotations
import os
import sys
import time
from pathlib import Path

# Garante que TensorFlow seja carregado antes do MetaDrive/Panda3D no Windows
# para evitar conflitos de inicializacao de DLLs em tempo de execucao.
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import tensorflow as tf

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from metadrive import MetaDriveEnv
from metadrive.component.sensors.rgb_camera import RGBCamera
from metadrive.examples import expert

# Caminhos locais dentro de TP3/EX3/Item_a
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "resultados"
DATA_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

DATASET_PATH = DATA_DIR / "demonstracoes_metadrive_2000.npz"
MODEL_PATH = OUT_DIR / "modelo_bc_metadrive.keras"
METRICS_CSV_PATH = OUT_DIR / "metricas_5_episodios.csv"
SUMMARY_CSV_PATH = OUT_DIR / "tabela_comparativa_resumo.csv"
TABLE_PNG_PATH = OUT_DIR / "tabela_comparativa.png"
TRAIN_CURVES_PNG_PATH = OUT_DIR / "curvas_treinamento.png"
FEED_GIF_PATH = OUT_DIR / "feed_metadrive_bc.gif"
FEED_FRAMES_PNG_PATH = OUT_DIR / "feed_metadrive_frames.png"
DATASET_SAMPLE_PNG_PATH = OUT_DIR / "amostras_dataset.png"


def criar_ambiente(mapa: str = "SCSCS", render: bool = False, horizonte: int = 400) -> MetaDriveEnv:
    """Cria ambiente MetaDrive com camera RGB de baixa resolucao e mapa procedural configuravel."""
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


def extrair_frame(observacao: dict | np.ndarray) -> np.ndarray:
    """Extrai frame RGB uint8 da observacao da camera com formato (96, 160, 3)."""
    imagem = np.asarray(observacao["image"])
    if imagem.ndim == 4:  # H x W x C x stack
        imagem = imagem[..., -1]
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


def preparar_imagem(frame: np.ndarray) -> np.ndarray:
    """Garante resolucao (96, 160, 3) e tipo uint8 para a entrada da CNN."""
    if frame.shape[:2] != (96, 160):
        frame = cv2.resize(frame, (160, 96), interpolation=cv2.INTER_AREA)
    return np.asarray(frame, dtype=np.uint8)


def acao_perito(veiculo) -> np.ndarray:
    """Consulta o agente especialista (PPO treinado) do MetaDrive."""
    acao = np.asarray(expert(veiculo, deterministic=True), dtype=np.float32).reshape(-1)
    return np.clip(acao[:2], -1.0, 1.0)


# ==============================================================================
# ETAPA 1: Coleta de Dataset de Demonstracao (ao menos 2.000 steps)
# ==============================================================================

def coletar_dataset_demonstracao(
    caminho_npz: Path,
    min_steps: int = 2000,
    mapa: str = "SCSCS",
    semente_base: int = 42
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Coleta dataset com no minimo min_steps demonstracoes do perito."""
    if caminho_npz.exists():
        print(f"[Dataset] Arquivo encontrado em: {caminho_npz}")
        dados = np.load(caminho_npz)
        imagens = dados["images"]
        acoes = dados["actions"]
        grupos = dados["episode_ids"]
        print(f"[Dataset] Carregadas {len(imagens)} amostras salvas previamente.")
        return imagens, acoes, grupos

    print(f"\n[Dataset] Iniciando coleta de ao menos {min_steps} steps com agente perito...")
    env = criar_ambiente(mapa=mapa, render=False, horizonte=400)
    imagens, acoes, grupos = [], [], []
    episodio = 0
    t0 = time.time()

    try:
        obs, info = env.reset(seed=semente_base)
        while len(imagens) < min_steps:
            veiculo = env.agent
            frame = preparar_imagem(extrair_frame(obs))
            acao = acao_perito(veiculo)

            imagens.append(frame)
            acoes.append(acao)
            grupos.append(episodio)

            obs, recompensa, terminou, truncou, info = env.step(acao)

            if len(imagens) % 250 == 0 or len(imagens) == min_steps:
                print(f"  -> Coletados {len(imagens)}/{min_steps} steps (Episodio atual: {episodio + 1})...")

            if terminou or truncou:
                episodio += 1
                obs, info = env.reset(seed=semente_base + episodio)

    finally:
        env.close()

    imagens_arr = np.asarray(imagens, dtype=np.uint8)
    acoes_arr = np.asarray(acoes, dtype=np.float32)
    grupos_arr = np.asarray(grupos, dtype=np.int32)

    tempo_coleta = time.time() - t0
    print(f"[Dataset] Concluido em {tempo_coleta:.1f}s: {len(imagens_arr)} steps em {len(np.unique(grupos_arr))} episódios.")

    # Salva dataset compactado
    np.savez_compressed(
        caminho_npz,
        images=imagens_arr,
        actions=acoes_arr,
        episode_ids=grupos_arr,
        map_name=np.asarray(mapa)
    )
    print(f"[Dataset] Salvo com sucesso em: {caminho_npz}")

    # Salva painel de amostras visuais do dataset coletado
    salvar_amostras_dataset(imagens_arr, acoes_arr, DATASET_SAMPLE_PNG_PATH)

    return imagens_arr, acoes_arr, grupos_arr


def salvar_amostras_dataset(imagens: np.ndarray, acoes: np.ndarray, caminho_saida: Path):
    """Gera visualizacao com amostras do dataset coletado."""
    num_amostras = 8
    indices = np.linspace(0, len(imagens) - 1, num_amostras, dtype=int)
    fig, axes = plt.subplots(2, 4, figsize=(14, 6))
    axes = axes.ravel()
    for i, idx in enumerate(indices):
        axes[i].imshow(imagens[idx])
        steer, acc = acoes[idx]
        axes[i].set_title(f"Amostra #{idx}\nSteer: {steer:+.2f} | Throttle: {acc:+.2f}", fontsize=9)
        axes[i].axis("off")
    fig.suptitle("Amostras Coletadas do Agente Perito (MetaDrive RGB)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(caminho_saida, dpi=120)
    plt.close(fig)
    print(f"[Visualizacao] Amostras do dataset salvas em: {caminho_saida}")


# ==============================================================================
# ETAPA 2: Construcao e Treino da CNN de Regressao do Exercicio 1b
# ==============================================================================

def construir_cnn_regressao_ex1b() -> tf.keras.Model:
    """
    Arquitetura CNN de regressao do Exercicio 1b adaptada para 2 saidas continuas
    (steering e aceleracao/frenagem do MetaDrive).
    
    Blocos:
      - Rescaling(1/255)
      - Conv2D(32, 3) + BatchNorm + MaxPool(2)
      - Conv2D(64, 3) + BatchNorm + MaxPool(2)
      - Conv2D(128, 3) + BatchNorm + MaxPool(2)
      - GlobalAveragePooling2D
      - Dense(128, relu) + Dropout(0.30)
      - Dense(64, relu) + Dropout(0.50)
      - Dense(2, linear)
    """
    inputs = tf.keras.Input(shape=(96, 160, 3), name="camera_rgb")
    x = tf.keras.layers.Rescaling(1.0 / 255.0)(inputs)

    # 3 Blocos convolucionais identicos ao Exercicio 1b
    for filters in (32, 64, 128):
        x = tf.keras.layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.MaxPooling2D(pool_size=(2, 2))(x)

    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.30)(x)
    x = tf.keras.layers.Dense(64, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.50)(x)

    outputs = tf.keras.layers.Dense(2, activation="linear", name="acoes_preditas")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="CNN_BC_Exercicio_1b")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="mse",
        metrics=["mae"]
    )
    return model


def dividir_por_episodio(
    imagens: np.ndarray,
    acoes: np.ndarray,
    grupos: np.ndarray,
    fracao_validacao: float = 0.20,
    seed: int = 123
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Separa episódios completos entre treino e validação para evitar vazamento temporal."""
    episodios = np.unique(grupos)
    rng = np.random.default_rng(seed)
    rng.shuffle(episodios)
    n_val = max(1, int(np.ceil(len(episodios) * fracao_validacao)))
    episodios_val = set(episodios[:n_val])

    mascara_val = np.isin(grupos, list(episodios_val))
    if mascara_val.all() or (~mascara_val).sum() == 0:
        corte = int((1.0 - fracao_validacao) * len(imagens))
        mascara_val = np.zeros(len(imagens), dtype=bool)
        mascara_val[corte:] = True

    return imagens[~mascara_val], acoes[~mascara_val], imagens[mascara_val], acoes[mascara_val]


def treinar_modelo_bc(
    imagens: np.ndarray,
    acoes: np.ndarray,
    grupos: np.ndarray,
    caminho_modelo: Path,
    epocas: int = 20
) -> tf.keras.Model:
    """Treina a CNN sobre o dataset coletado e salva o modelo e as curvas."""
    print(f"\n[Treino] Preparando divisao treino/validacao por episodios...")
    x_tr, y_tr, x_va, y_va = dividir_por_episodio(imagens, acoes, grupos, fracao_validacao=0.20)
    print(f"  Treino:    {len(x_tr)} amostras ({len(x_tr)/len(imagens):.1%})")
    print(f"  Validacao: {len(x_va)} amostras ({len(x_va)/len(imagens):.1%})")

    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(42)

    modelo = construir_cnn_regressao_ex1b()
    modelo.summary(print_fn=lambda x: None)  # Verificacao interna

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=8, restore_best_weights=True, verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=1
        )
    ]

    print(f"[Treino] Iniciando treinamento da CNN (max {epocas} epocas)...")
    t0 = time.time()
    historico = modelo.fit(
        x_tr, y_tr,
        validation_data=(x_va, y_va),
        epochs=epocas,
        batch_size=32,
        callbacks=callbacks,
        verbose=1
    )
    tempo_treino = time.time() - t0
    print(f"[Treino] Finalizado em {tempo_treino:.1f}s.")

    # Salva modelo treinado
    modelo.save(caminho_modelo)
    print(f"[Treino] Modelo salvo com sucesso em: {caminho_modelo}")

    # Plota e salva curvas de treinamento
    plotar_curvas_treinamento(historico, TRAIN_CURVES_PNG_PATH)

    # Avaliacao final na validacao
    val_loss, val_mae = modelo.evaluate(x_va, y_va, verbose=0)
    print(f"[Treino] Desempenho final validacao: MSE={val_loss:.4f} | MAE={val_mae:.4f}")

    return modelo


def plotar_curvas_treinamento(historico: tf.keras.callbacks.History, caminho_saida: Path):
    """Salva graficos com historico de Loss (MSE) e MAE."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # Curva de MSE (Loss)
    axes[0].plot(historico.history["loss"], label="Treino", color="#1f77b4", lw=2)
    axes[0].plot(historico.history["val_loss"], label="Validacao", color="#ff7f0e", lw=2)
    axes[0].set_title("Evolucao do Erro Quadratico Medio (MSE)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Epoca")
    axes[0].set_ylabel("MSE")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Curva de MAE
    axes[1].plot(historico.history["mae"], label="Treino", color="#2ca02c", lw=2)
    axes[1].plot(historico.history["val_mae"], label="Validacao", color="#d62728", lw=2)
    axes[1].set_title("Evolucao do Erro Medio Absoluto (MAE)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Epoca")
    axes[1].set_ylabel("MAE")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(caminho_saida, dpi=150)
    plt.close(fig)
    print(f"[Visualizacao] Curvas de treino salvas em: {caminho_saida}")


# ==============================================================================
# ETAPA 3 & 4: Politica BC em closed-loop e Avaliacao Comparativa (5 episodios)
# ==============================================================================

def prever_acao(modelo: tf.keras.Model, frame: np.ndarray) -> np.ndarray:
    """Prediz acao continua [steering, throttle] para o frame da camera."""
    entrada = preparar_imagem(frame)[None, ...]
    pred = modelo.predict(entrada, verbose=0)[0]
    return np.clip(pred, -1.0, 1.0)


def adicionar_hud_no_frame(
    frame: np.ndarray,
    titulo: str,
    episodio: int,
    passo: int,
    acao: np.ndarray,
    velocidade_kmh: float,
    na_faixa: bool,
    distancia: float,
    colisoes: int
) -> np.ndarray:
    """Renderiza painel informativo (HUD) sobre o frame para feed visual."""
    h, w = frame.shape[:2]
    escala = 2
    vis = cv2.resize(frame, (w * escala, h * escala), interpolation=cv2.INTER_NEAREST)

    # Faixa superior semitransparente para texto
    overlay = vis.copy()
    cv2.rectangle(overlay, (0, 0), (w * escala, 46), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.65, vis, 0.35, 0, vis)

    # Textos do HUD
    cv2.putText(vis, f"{titulo} | Ep {episodio} Passo {passo}",
                (8, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 1, cv2.LINE_AA)

    cor_faixa = (0, 255, 0) if na_faixa else (0, 0, 255)
    status_faixa = "NA FAIXA" if na_faixa else "FORA DA FAIXA"
    cv2.putText(vis, f"Steer: {acao[0]:+.2f} | Throttle: {acao[1]:+.2f} | Vel: {velocidade_kmh:.1f} km/h",
                (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 255), 1, cv2.LINE_AA)

    cv2.putText(vis, f"Dist: {distancia:.1f}m | Colisoes: {colisoes} | {status_faixa}",
                (8, 41), cv2.FONT_HERSHEY_SIMPLEX, 0.36, cor_faixa, 1, cv2.LINE_AA)

    return vis


def avaliar_politica(
    tipo_politica: str,
    modelo_bc: tf.keras.Model | None = None,
    mapa: str = "SCSCS",
    num_episodios: int = 5,
    semente_base: int = 500,
    gravar_feed: bool = False
) -> tuple[pd.DataFrame, list[np.ndarray]]:
    """
    Executa num_episodios para uma politica especifica e calcula:
    - Distancia percorrida (metros)
    - Numero de colisoes
    - Taxa de permanencia na faixa
    """
    nome_display = {
        "aleatoria": "Politica Aleatoria",
        "perito": "Agente Perito (Expert)",
        "bc": "Behavioral Cloning (CNN Ex 1b)"
    }.get(tipo_politica, tipo_politica)

    print(f"\n[Avaliacao] Executando {num_episodios} episodios para: {nome_display}...")
    env = criar_ambiente(mapa=mapa, render=False, horizonte=500)
    registros = []
    frames_gravados = []

    try:
        for ep in range(num_episodios):
            semente = semente_base + ep
            obs, info = env.reset(seed=semente)

            distancia = 0.0
            passos = 0
            dentro_faixa = 0
            colisoes = 0
            colisao_anterior = False
            pos_anterior = np.asarray(env.agent.position, dtype=np.float32)
            velocidades = []

            while True:
                veiculo = env.agent
                vel_kmh = float(getattr(veiculo, "speed_km_h", 0.0))
                velocidades.append(vel_kmh)
                na_faixa_atual = bool(getattr(veiculo, "on_lane", False))

                # Selecao da acao baseada no tipo de politica
                if tipo_politica == "aleatoria":
                    acao = env.action_space.sample()
                elif tipo_politica == "perito":
                    acao = acao_perito(veiculo)
                elif tipo_politica == "bc":
                    acao = prever_acao(modelo_bc, extrair_frame(obs))
                else:
                    raise ValueError(f"Politica desconhecida: {tipo_politica}")

                # Gravacao de frames anotados para o feed do agente BC
                if gravar_feed and ep == 0:
                    raw_frame = extrair_frame(obs)
                    hud_frame = adicionar_hud_no_frame(
                        raw_frame,
                        titulo="MetaDrive BC Feed (Ex 1b)",
                        episodio=ep + 1,
                        passo=passos,
                        acao=acao,
                        velocidade_kmh=vel_kmh,
                        na_faixa=na_faixa_atual,
                        distancia=distancia,
                        colisoes=colisoes
                    )
                    frames_gravados.append(hud_frame)

                obs, recompensa, terminou, truncou, info = env.step(acao)

                # Metrica 1: Distancia percorrida acumulada (m)
                pos_atual = np.asarray(env.agent.position, dtype=np.float32)
                distancia += float(np.linalg.norm(pos_atual - pos_anterior))
                pos_anterior = pos_atual

                passos += 1

                # Metrica 2: Permanencia na faixa
                dentro_faixa += int(na_faixa_atual)

                # Metrica 3: Colisoes (contabiliza borda de subida do evento de colisao)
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

            taxa_faixa = dentro_faixa / max(passos, 1)
            chegou = bool(info.get("arrive_dest", False))
            vel_media = float(np.mean(velocidades)) if velocidades else 0.0

            motivo = "Destino alcancado" if chegou else (
                "Fora da pista" if info.get("out_of_road", False) else (
                    "Colisao critica" if info.get("crash", False) else "Limite de passos"
                )
            )

            registros.append({
                "politica": tipo_politica,
                "nome_politica": nome_display,
                "episodio": ep + 1,
                "semente": semente,
                "distancia_m": round(distancia, 2),
                "colisoes": int(colisoes),
                "permanencia_faixa": round(taxa_faixa, 4),
                "passos": int(passos),
                "chegou_destino": chegou,
                "velocidade_media_kmh": round(vel_media, 2),
                "motivo_termino": motivo
            })

            print(f"  Ep {ep + 1}/{num_episodios}: Distancia={distancia:6.1f}m | "
                  f"Colisoes={colisoes:2d} | Faixa={taxa_faixa * 100:5.1f}% | "
                  f"Passos={passos:3d} | {motivo}")

    finally:
        env.close()

    df = pd.DataFrame(registros)
    return df, frames_gravados


def salvar_feed_animado(frames: list[np.ndarray], caminho_gif: Path, caminho_grid_png: Path):
    """Salva GIF animado e painel de fotos representativas do feed do agente BC."""
    if not frames:
        print("[Aviso] Nenhum frame para salvar.")
        return

    print(f"\n[Feed] Gerando GIF animado do agente BC ({len(frames)} frames)...")
    pil_frames = [Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)) for f in frames]

    # Amostragem para manter GIF em tamanho razoavel (max 120 frames a cada passo)
    passo_amostragem = max(1, len(pil_frames) // 120)
    pil_frames_amostrados = pil_frames[::passo_amostragem]

    pil_frames_amostrados[0].save(
        caminho_gif,
        save_all=True,
        append_images=pil_frames_amostrados[1:],
        duration=70,
        loop=0,
        optimize=True
    )
    print(f"[Feed] GIF animado salvo em: {caminho_gif}")

    # Salva tambem um mosaico de 6 frames do feed
    indices = np.linspace(0, len(frames) - 1, min(6, len(frames)), dtype=int)
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    axes = axes.ravel()
    for i, idx in enumerate(indices):
        frame_rgb = cv2.cvtColor(frames[idx], cv2.COLOR_BGR2RGB)
        axes[i].imshow(frame_rgb)
        axes[i].set_title(f"Feed Frame #{idx}", fontsize=10, fontweight="bold")
        axes[i].axis("off")
    fig.suptitle("Feed de Execucao Closed-Loop do MetaDrive com Agente BC", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(caminho_grid_png, dpi=130)
    plt.close(fig)
    print(f"[Feed] Painel de frames do feed salvo em: {caminho_grid_png}")


def gerar_grafico_e_tabela_comparativa(df_metricas: pd.DataFrame, caminho_png: Path):
    """Gera visualizacao grafica e tabela formatada comparando as 3 politicas."""
    resumo = df_metricas.groupby("nome_politica").agg(
        distancia_media=("distancia_m", "mean"),
        distancia_std=("distancia_m", "std"),
        colisoes_media=("colisoes", "mean"),
        permanencia_media=("permanencia_faixa", "mean"),
        permanencia_std=("permanencia_faixa", "std"),
        passos_medio=("passos", "mean"),
        sucesso_taxa=("chegou_destino", lambda x: np.mean(x) * 100)
    ).reset_index()

    # Ordena para consistencia: Aleatoria -> BC -> Perito
    ordem_map = {
        "Politica Aleatoria": 0,
        "Behavioral Cloning (CNN Ex 1b)": 1,
        "Agente Perito (Expert)": 2
    }
    resumo["ordem"] = resumo["nome_politica"].map(ordem_map)
    resumo = resumo.sort_values("ordem").drop(columns=["ordem"])

    fig = plt.figure(figsize=(15, 9))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.2, 0.8])

    cores = ["#e74c3c", "#3498db", "#2ecc71"]
    nomes_curtos = ["Aleatoria", "BC (Ex 1b)", "Perito"]

    # Grafico 1: Distancia Percorrida
    ax1 = fig.add_subplot(gs[0, 0])
    bars1 = ax1.bar(nomes_curtos, resumo["distancia_media"], yerr=resumo["distancia_std"].fillna(0),
                    capsize=5, color=cores, alpha=0.85, edgecolor="black")
    ax1.set_title("Distancia Percorrida (m)", fontweight="bold")
    ax1.set_ylabel("Metros")
    ax1.grid(axis="y", alpha=0.3)
    for b in bars1:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 5,
                 f"{b.get_height():.1f}m", ha="center", va="bottom", fontsize=9, fontweight="bold")

    # Grafico 2: Numero de Colisoes
    ax2 = fig.add_subplot(gs[0, 1])
    bars2 = ax2.bar(nomes_curtos, resumo["colisoes_media"], color=cores, alpha=0.85, edgecolor="black")
    ax2.set_title("Media de Colisoes", fontweight="bold")
    ax2.set_ylabel("Qtd de Colisoes")
    ax2.grid(axis="y", alpha=0.3)
    for b in bars2:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.05,
                 f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    # Grafico 3: Permanencia na Faixa
    ax3 = fig.add_subplot(gs[0, 2])
    bars3 = ax3.bar(nomes_curtos, resumo["permanencia_media"] * 100, yerr=resumo["permanencia_std"].fillna(0) * 100,
                    capsize=5, color=cores, alpha=0.85, edgecolor="black")
    ax3.set_title("Permanencia na Faixa (%)", fontweight="bold")
    ax3.set_ylabel("% na faixa")
    ax3.set_ylim(0, 105)
    ax3.grid(axis="y", alpha=0.3)
    for b in bars3:
        ax3.text(b.get_x() + b.get_width() / 2, b.get_height() + 2,
                 f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")

    # Subplot Inferior: Tabela Resumo Formatada
    ax_tab = fig.add_subplot(gs[1, :])
    ax_tab.axis("off")

    dados_tabela = [
        [
            r["nome_politica"],
            f"{r['distancia_media']:.1f} +- {r['distancia_std']:.1f}" if pd.notna(r['distancia_std']) else f"{r['distancia_media']:.1f}",
            f"{r['colisoes_media']:.2f}",
            f"{r['permanencia_media'] * 100:.1f}% +- {r['permanencia_std'] * 100:.1f}%" if pd.notna(r['permanencia_std']) else f"{r['permanencia_media'] * 100:.1f}%",
            f"{r['passos_medio']:.1f}",
            f"{r['sucesso_taxa']:.0f}%"
        ]
        for _, r in resumo.iterrows()
    ]
    colunas = [
        "Politica", "Distancia Media (m)", "Colisoes Medias",
        "Permanencia Faixa (%)", "Passos Medios", "Taxa Sucesso"
    ]

    tabela = ax_tab.table(
        cellText=dados_tabela,
        colLabels=colunas,
        loc="center",
        cellLoc="center"
    )
    tabela.auto_set_font_size(False)
    tabela.set_fontsize(10.5)
    tabela.scale(1.0, 1.8)

    # Estiliza o cabecalho da tabela
    for col_idx in range(len(colunas)):
        cell = tabela[(0, col_idx)]
        cell.set_facecolor("#2c3e50")
        cell.set_text_props(color="white", weight="bold")

    fig.suptitle("TP3 - EX3 - Item A: Comparativo de Politicas no MetaDrive (5 Episodios)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(caminho_png, dpi=140)
    plt.close(fig)
    print(f"[Visualizacao] Grafico comparativo salvo em: {caminho_png}")


# ==============================================================================
# Funcao Principal de Execucao
# ==============================================================================

def main():
    print("=" * 78)
    print("TP3 - EX3 - Item A: Behavioral Cloning no MetaDrive (CNN Exercicio 1b)")
    print("=" * 78)

    # 1. Coleta dataset de demonstracoes (>= 2000 steps)
    imagens, acoes, grupos = coletar_dataset_demonstracao(
        caminho_npz=DATASET_PATH,
        min_steps=2000,
        mapa="SCSCS",
        semente_base=42
    )

    # 2. Treina a CNN de regressao do Exercicio 1b sobre o dataset
    modelo = treinar_modelo_bc(
        imagens=imagens,
        acoes=acoes,
        grupos=grupos,
        caminho_modelo=MODEL_PATH,
        epocas=20
    )

    # 3. Carrega o modelo treinado (assegurando que o carregamento funcione)
    print(f"\n[Modo Avaliacao] Carregando modelo salvo em: {MODEL_PATH}...")
    modelo_carregado = tf.keras.models.load_model(MODEL_PATH)
    print("[Modo Avaliacao] Modelo carregado com sucesso!")

    # 4. Avalia as 3 politicas em 5 episodios independentes (mesmas sementes para comparacao justa)
    semente_teste = 500
    num_eps = 5
    mapa_teste = "SCSCS"

    # Politica 1: Aleatoria
    df_aleatoria, _ = avaliar_politica(
        tipo_politica="aleatoria",
        mapa=mapa_teste,
        num_episodios=num_eps,
        semente_base=semente_teste
    )

    # Politica 2: Perito (Expert)
    df_perito, _ = avaliar_politica(
        tipo_politica="perito",
        mapa=mapa_teste,
        num_episodios=num_eps,
        semente_base=semente_teste
    )

    # Politica 3: Behavioral Cloning (CNN treinada) + Gravacao do Feed
    df_bc, frames_feed = avaliar_politica(
        tipo_politica="bc",
        modelo_bc=modelo_carregado,
        mapa=mapa_teste,
        num_episodios=num_eps,
        semente_base=semente_teste,
        gravar_feed=True
    )

    # Salva o feed do agente BC em execucao
    salvar_feed_animado(frames_feed, FEED_GIF_PATH, FEED_FRAMES_PNG_PATH)

    # Concatena todos os resultados
    df_metricas_total = pd.concat([df_aleatoria, df_perito, df_bc], ignore_index=True)

    # Salva CSV com metricas detalhadas dos 5 episodios
    df_metricas_total.to_csv(METRICS_CSV_PATH, index=False)
    print(f"\n[Metricas] CSV com todas as metricas dos 5 episodios salvo em: {METRICS_CSV_PATH}")

    # Gera e salva tabela de resumo comparativa
    resumo = df_metricas_total.groupby(["politica", "nome_politica"]).agg(
        distancia_media_m=("distancia_m", "mean"),
        distancia_std_m=("distancia_m", "std"),
        colisoes_media=("colisoes", "mean"),
        permanencia_faixa_media=("permanencia_faixa", "mean"),
        permanencia_faixa_std=("permanencia_faixa", "std"),
        passos_medio=("passos", "mean"),
        taxa_sucesso_pct=("chegou_destino", lambda x: np.mean(x) * 100)
    ).reset_index()

    resumo.to_csv(SUMMARY_CSV_PATH, index=False)
    print(f"[Metricas] Tabela resumo comparativa salva em: {SUMMARY_CSV_PATH}")

    # Gera visualizacao grafica e tabela renderizada em imagem
    gerar_grafico_e_tabela_comparativa(df_metricas_total, TABLE_PNG_PATH)

    # Exibe tabela comparativa no terminal
    print("\n" + "=" * 78)
    print("TABELA COMPARATIVA FINAL (Media de 5 Episodios no MetaDrive)")
    print("=" * 78)
    print(f"{'Politica':<32} | {'Distancia (m)':<15} | {'Colisoes':<10} | {'Permanencia Faixa':<18} | {'Taxa Sucesso':<12}")
    print("-" * 78)
    for _, row in resumo.iterrows():
        dist_str = f"{row['distancia_media_m']:.1f} +- {row['distancia_std_m']:.1f}" if pd.notna(row['distancia_std_m']) else f"{row['distancia_media_m']:.1f}"
        faixa_str = f"{row['permanencia_faixa_media']*100:.1f}% +- {row['permanencia_faixa_std']*100:.1f}%" if pd.notna(row['permanencia_faixa_std']) else f"{row['permanencia_faixa_media']*100:.1f}%"
        print(f"{row['nome_politica']:<32} | {dist_str:<15} | {row['colisoes_media']:<10.2f} | {faixa_str:<18} | {row['taxa_sucesso_pct']:.0f}%")
    print("=" * 78)
    print("Pipeline do TP3 EX3 Item A concluido com sucesso!")


if __name__ == "__main__":
    main()
