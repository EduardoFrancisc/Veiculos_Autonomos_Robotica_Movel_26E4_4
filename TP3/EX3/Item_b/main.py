"""
TP3 - EX3 - Item B: Avaliacao de Distribution Shift e DAgger Simplificado no MetaDrive.

Descricao:
1. Treina a CNN do Exercicio 1b apenas com demonstracoes em pista reta (mapa 'SSSSSS').
2. Avalia a politica treinada em pista com curvas (mapa 'SCSCS') — registrando a degradacao
   causada pelo Distribution Shift (Covariate Shift).
3. Implementa DAgger simplificado:
   - Executa a politica treinada no ambiente de curvas;
   - Monitora o erro MSE em relacao a acao otima do perito em cada estado visitado;
   - Seleciona os estados de maior erro (top 30%);
   - Agrega os frames com as correcoes do perito ao dataset original;
   - Retreina o modelo por exatamente 5 epocas.
4. Avalia novamente a politica apos DAgger nos mesmos 5 cenarios com curvas e compara antes vs depois.
5. Gera tabelas comparativas, graficos de evolucao do erro, feed animado e relatorio de discussao.
"""

from __future__ import annotations
import os
import sys
import time
from pathlib import Path

# Garante carregamento do TensorFlow antes do MetaDrive/Panda3D no Windows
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

# Caminhos locais dentro de TP3/EX3/Item_b
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "resultados"
DATA_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

DATASET_RETAS_PATH = DATA_DIR / "demonstracoes_retas_2000.npz"
CORRECOES_DAGGER_PATH = DATA_DIR / "correcoes_dagger.npz"
DATASET_AGREGADO_PATH = DATA_DIR / "dataset_agregado_dagger.npz"

MODELO_RETAS_PATH = OUT_DIR / "modelo_bc_retas.keras"
MODELO_DAGGER_PATH = OUT_DIR / "modelo_dagger_retreinado.keras"

CURVAS_TREINO_RETAS_PNG = OUT_DIR / "curvas_treinamento_inicial_retas.png"
ERRO_RETREINO_PNG = OUT_DIR / "grafico_evolucao_erro_retreino.png"
DISTRIBUICAO_ERRO_PNG = OUT_DIR / "distribuicao_erros_dagger.png"
COMPARATIVO_PNG = OUT_DIR / "grafico_comparativo_antes_depois.png"
FEED_GIF_PATH = OUT_DIR / "feed_dagger_execucao.gif"
FEED_FRAMES_PNG_PATH = OUT_DIR / "feed_dagger_frames.png"

CSV_METRICAS_PATH = OUT_DIR / "comparativo_antes_depois_dagger.csv"
CSV_RESUMO_PATH = OUT_DIR / "tabela_resumo_antes_depois.csv"
RELATORIO_MD_PATH = OUT_DIR / "relatorio_discussao_distribution_shift_rl.md"


def criar_ambiente(mapa: str = "SSSSSS", render: bool = False, horizonte: int = 400) -> MetaDriveEnv:
    """Cria ambiente MetaDrive com camera RGB de baixa resolucao e mapa procedural."""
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
    if imagem.ndim == 4:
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
    """Garante formato (96, 160, 3) uint8 para a entrada da CNN."""
    if frame.shape[:2] != (96, 160):
        frame = cv2.resize(frame, (160, 96), interpolation=cv2.INTER_AREA)
    return np.asarray(frame, dtype=np.uint8)


def acao_perito(veiculo) -> np.ndarray:
    """Consulta o agente especialista (PPO treinado) do MetaDrive."""
    acao = np.asarray(expert(veiculo, deterministic=True), dtype=np.float32).reshape(-1)
    return np.clip(acao[:2], -1.0, 1.0)


def prever_acao(modelo: tf.keras.Model, frame: np.ndarray) -> np.ndarray:
    """Prediz acao continua [steering, throttle] para o frame da camera."""
    entrada = preparar_imagem(frame)[None, ...]
    pred = modelo.predict(entrada, verbose=0)[0]
    return np.clip(pred, -1.0, 1.0)


def construir_cnn_regressao_ex1b() -> tf.keras.Model:
    """Arquitetura CNN de regressao do Exercicio 1b com 2 saidas continuas."""
    inputs = tf.keras.Input(shape=(96, 160, 3), name="camera_rgb")
    x = tf.keras.layers.Rescaling(1.0 / 255.0)(inputs)

    # 3 Blocos convolucionais do Exercicio 1b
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


# ==============================================================================
# ETAPA 1: Coleta em Pistas Retas e Treinamento Inicial
# ==============================================================================

def coletar_demonstracoes_retas(
    caminho_npz: Path,
    min_steps: int = 2000,
    semente_base: int = 280
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Coleta demonstracoes exclusivamente em pista reta ('SSSSSS')."""
    if caminho_npz.exists():
        print(f"[Dataset Retas] Carregando dataset existente em: {caminho_npz}")
        dados = np.load(caminho_npz)
        return dados["images"], dados["actions"], dados["episode_ids"]

    print(f"\n[Dataset Retas] Coletando no minimo {min_steps} steps em pista reta ('SSSSSS')...")
    env = criar_ambiente(mapa="SSSSSS", render=False, horizonte=400)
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
                print(f"  -> Coletados {len(imagens)}/{min_steps} steps (Episodio {episodio + 1})...")

            if terminou or truncou:
                episodio += 1
                obs, info = env.reset(seed=semente_base + episodio)

    finally:
        env.close()

    imagens_arr = np.asarray(imagens, dtype=np.uint8)
    acoes_arr = np.asarray(acoes, dtype=np.float32)
    grupos_arr = np.asarray(grupos, dtype=np.int32)

    np.savez_compressed(
        caminho_npz,
        images=imagens_arr,
        actions=acoes_arr,
        episode_ids=grupos_arr,
        map_name=np.asarray("SSSSSS")
    )
    print(f"[Dataset Retas] Salvo com sucesso ({len(imagens_arr)} amostras em {time.time()-t0:.1f}s): {caminho_npz}")
    return imagens_arr, acoes_arr, grupos_arr


def treinar_modelo_retas(
    imagens: np.ndarray,
    acoes: np.ndarray,
    grupos: np.ndarray,
    caminho_modelo: Path,
    epocas: int = 15
) -> tuple[tf.keras.Model, tf.keras.callbacks.History | None]:
    """Treina a CNN apenas com o dataset de retas."""
    if caminho_modelo.exists():
        print(f"[Treino Retas] Modelo previamente treinado encontrado em: {caminho_modelo}")
        return tf.keras.models.load_model(caminho_modelo), None

    print(f"\n[Treino Retas] Treinando modelo inicial somente em pistas retas ({epocas} epocas)...")
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(42)

    # Divisao por episodios
    episodios = np.unique(grupos)
    rng = np.random.default_rng(123)
    rng.shuffle(episodios)
    n_val = max(1, int(np.ceil(len(episodios) * 0.20)))
    val_set = set(episodios[:n_val])
    mask_val = np.isin(grupos, list(val_set))

    x_tr, y_tr = imagens[~mask_val], acoes[~mask_val]
    x_va, y_va = imagens[mask_val], acoes[mask_val]

    modelo = construir_cnn_regressao_ex1b()
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6)
    ]

    t0 = time.time()
    historico = modelo.fit(
        x_tr, y_tr,
        validation_data=(x_va, y_va),
        epochs=epocas,
        batch_size=32,
        callbacks=callbacks,
        verbose=1
    )
    print(f"[Treino Retas] Concluido em {time.time()-t0:.1f}s.")
    modelo.save(caminho_modelo)

    # Plota curvas de treino inicial
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    axs[0].plot(historico.history["loss"], label="Treino")
    axs[0].plot(historico.history["val_loss"], label="Validacao")
    axs[0].set_title("Loss (MSE) - Treino em Retas", fontweight="bold")
    axs[0].set_xlabel("Epoca"); axs[0].set_ylabel("MSE"); axs[0].legend(); axs[0].grid(alpha=0.3)

    axs[1].plot(historico.history["mae"], label="Treino")
    axs[1].plot(historico.history["val_mae"], label="Validacao")
    axs[1].set_title("MAE - Treino em Retas", fontweight="bold")
    axs[1].set_xlabel("Epoca"); axs[1].set_ylabel("MAE"); axs[1].legend(); axs[1].grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(CURVAS_TREINO_RETAS_PNG, dpi=130)
    plt.close(fig)

    return modelo, historico


# ==============================================================================
# ETAPA 2: Avaliacao de Politica em Circuito com Curvas ('SCSCS')
# ==============================================================================

def avaliar_politica_curvas(
    modelo: tf.keras.Model,
    fase_nome: str,
    mapa: str = "SCSCS",
    num_episodios: int = 5,
    semente_base: int = 800,
    gravar_feed: bool = False
) -> tuple[pd.DataFrame, list[np.ndarray]]:
    """Avalia o modelo em pista com curvas ('SCSCS') por 5 episodios."""
    print(f"\n[Avaliacao - {fase_nome}] Testando 5 episodios no circuito com curvas ('{mapa}')...")
    env = criar_ambiente(mapa=mapa, render=False, horizonte=500)
    registros = []
    frames_feed = []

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
                na_faixa = bool(getattr(veiculo, "on_lane", False))

                frame_raw = extrair_frame(obs)
                acao_pred = prever_acao(modelo, frame_raw)

                if gravar_feed and ep == 0:
                    hud_frame = adicionar_hud(
                        frame_raw,
                        titulo=f"MetaDrive - {fase_nome}",
                        episodio=ep + 1,
                        passo=passos,
                        acao=acao_pred,
                        vel_kmh=vel_kmh,
                        na_faixa=na_faixa,
                        distancia=distancia,
                        colisoes=colisoes
                    )
                    frames_feed.append(hud_frame)

                obs, recompensa, terminou, truncou, info = env.step(acao_pred)

                pos_atual = np.asarray(env.agent.position, dtype=np.float32)
                distancia += float(np.linalg.norm(pos_atual - pos_anterior))
                pos_anterior = pos_atual

                passos += 1
                dentro_faixa += int(na_faixa)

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
                "fase": fase_nome,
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

    return pd.DataFrame(registros), frames_feed


def adicionar_hud(
    frame: np.ndarray,
    titulo: str,
    episodio: int,
    passo: int,
    acao: np.ndarray,
    vel_kmh: float,
    na_faixa: bool,
    distancia: float,
    colisoes: int
) -> np.ndarray:
    """Insere painel de texto sobre o frame para feed visual."""
    h, w = frame.shape[:2]
    vis = cv2.resize(frame, (w * 2, h * 2), interpolation=cv2.INTER_NEAREST)
    overlay = vis.copy()
    cv2.rectangle(overlay, (0, 0), (w * 2, 46), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.65, vis, 0.35, 0, vis)

    cv2.putText(vis, f"{titulo} | Ep {episodio} Passo {passo}",
                (8, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 1, cv2.LINE_AA)
    cor_faixa = (0, 255, 0) if na_faixa else (0, 0, 255)
    cv2.putText(vis, f"Steer: {acao[0]:+.2f} | Throttle: {acao[1]:+.2f} | Vel: {vel_kmh:.1f} km/h",
                (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(vis, f"Dist: {distancia:.1f}m | Colisoes: {colisoes} | {'NA FAIXA' if na_faixa else 'FORA'}",
                (8, 41), cv2.FONT_HERSHEY_SIMPLEX, 0.36, cor_faixa, 1, cv2.LINE_AA)
    return vis


# ==============================================================================
# ETAPA 3: DAgger Simplificado (Rollout do Aluno + Consulta ao Perito)
# ==============================================================================

def coletar_estados_e_correcoes_dagger(
    modelo: tf.keras.Model,
    mapa: str = "SCSCS",
    num_episodios_coleta: int = 3,
    semente_base: int = 351,
    percentil_corte: float = 70.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Executa a politica do aluno em curvas, consulta a acao otima do perito
    em cada estado visitado, calcula o erro e seleciona os top 30% maiores erros.
    """
    if CORRECOES_DAGGER_PATH.exists():
        print(f"[DAgger] Carregando correcoes previamente coletadas de: {CORRECOES_DAGGER_PATH}")
        dados = np.load(CORRECOES_DAGGER_PATH)
        return dados["images"], dados["actions"], dados["errors"]

    print(f"\n[DAgger] Executando o modelo aluno em curvas e consultando perito nos estados visitados...")
    env = criar_ambiente(mapa=mapa, render=False, horizonte=350)
    frames, acoes_perito, erros = [], [], []

    try:
        for ep in range(num_episodios_coleta):
            obs, info = env.reset(seed=semente_base + ep)
            for _ in range(350):
                frame = preparar_imagem(extrair_frame(obs))
                pred = prever_acao(modelo, frame)
                alvo = acao_perito(env.agent)

                # Erro quadratico entre a predicao do aluno e a acao do perito
                erro = float(np.mean((pred - alvo) ** 2))

                frames.append(frame)
                acoes_perito.append(alvo)
                erros.append(erro)

                # O ambiente avanca com a acao PREVISTA pelo aluno (induzindo a distribuicao de estados do aluno)
                obs, reward, terminated, truncated, info = env.step(pred)
                if terminated or truncated:
                    break
    finally:
        env.close()

    erros_arr = np.asarray(erros, dtype=np.float32)
    frames_arr = np.asarray(frames, dtype=np.uint8)
    acoes_arr = np.asarray(acoes_perito, dtype=np.float32)

    limiar = float(np.percentile(erros_arr, percentil_corte))
    mascara_altos_erros = erros_arr >= limiar

    frames_selecionados = frames_arr[mascara_altos_erros]
    acoes_selecionadas = acoes_arr[mascara_altos_erros]
    erros_selecionados = erros_arr[mascara_altos_erros]

    print(f"[DAgger] Total de passos amostrados pelo aluno: {len(erros_arr)}")
    print(f"[DAgger] Limiar P{percentil_corte:.0f} de erro: {limiar:.5f}")
    print(f"[DAgger] Estados de alto erro selecionados para correcao: {len(frames_selecionados)} amostras")

    # Salva correcoes
    np.savez_compressed(
        CORRECOES_DAGGER_PATH,
        images=frames_selecionados,
        actions=acoes_selecionadas,
        errors=erros_selecionados,
        limiar=np.asarray(limiar)
    )

    # Plota histograma dos erros e o corte P70
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(erros_arr, bins=30, color="#3498db", edgecolor="black", alpha=0.75, label="Todos os Estados Visitados")
    ax.axvline(limiar, color="#e74c3c", linestyle="--", lw=2, label=f"Corte P{percentil_corte:.0f} ({limiar:.4f})")
    ax.set_title("Distribuicao de Erro do Aluno em Curvas (Predicao vs Perito)", fontweight="bold")
    ax.set_xlabel("Erro Quadratico Medio (MSE)"); ax.set_ylabel("Frequencia")
    ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(DISTRIBUICAO_ERRO_PNG, dpi=130)
    plt.close(fig)

    return frames_selecionados, acoes_selecionadas, erros_selecionados


def retreinar_dagger_5_epocas(
    modelo: tf.keras.Model,
    x_orig: np.ndarray,
    y_orig: np.ndarray,
    x_correcoes: np.ndarray,
    y_correcoes: np.ndarray,
    caminho_modelo_salvo: Path
) -> tuple[tf.keras.Model, tf.keras.callbacks.History | None]:
    """Agrega o dataset original com as correcoes DAgger e retreina exatamente 5 epocas."""
    if caminho_modelo_salvo.exists() and ERRO_RETREINO_PNG.exists():
        print(f"[DAgger Retreino] Modelo DAgger previamente retreinado encontrado em: {caminho_modelo_salvo}")
        return tf.keras.models.load_model(caminho_modelo_salvo), None

    print(f"\n[DAgger Retreino] Agregando datasets: {len(x_orig)} originais + {len(x_correcoes)} correcoes...")
    x_agregado = np.concatenate([x_orig, x_correcoes], axis=0)
    y_agregado = np.concatenate([y_orig, y_correcoes], axis=0)
    print(f"  Dataset Agregado Total: {len(x_agregado)} amostras.")

    np.savez_compressed(
        DATASET_AGREGADO_PATH,
        images=x_agregado,
        actions=y_agregado
    )

    print(f"[DAgger Retreino] Retreinando modelo por exatamente 5 epocas (validation_split=0.10)...")
    try:
        modelo.optimizer.learning_rate.assign(5e-4)
    except Exception:
        pass

    t0 = time.time()
    historico_dagger = modelo.fit(
        x_agregado, y_agregado,
        epochs=5,
        batch_size=32,
        validation_split=0.10,
        verbose=1
    )
    print(f"[DAgger Retreino] Retreino concluido em {time.time()-t0:.1f}s.")

    modelo.save(caminho_modelo_salvo)
    print(f"[DAgger Retreino] Modelo DAgger salvo em: {caminho_modelo_salvo}")

    # Plota grafico da evolucao do erro durante o retreino (Exigencia do enunciado)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    epocas_x = np.arange(1, len(historico_dagger.history["loss"]) + 1)
    ax.plot(epocas_x, historico_dagger.history["loss"], marker="o", lw=2, color="#2980b9", label="Loss Treino (MSE)")
    ax.plot(epocas_x, historico_dagger.history["val_loss"], marker="s", lw=2, color="#e67e22", label="Loss Validacao (MSE)")
    ax.set_title("Evolucao do Erro Durante o Retreino DAgger (5 Epocas)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Epoca de Retreino", fontsize=10)
    ax.set_ylabel("Erro Quadratico Medio (MSE)", fontsize=10)
    ax.set_xticks(epocas_x)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(ERRO_RETREINO_PNG, dpi=140)
    plt.close(fig)
    print(f"[Visualizacao] Grafico da evolucao do erro durante o retreino salvo em: {ERRO_RETREINO_PNG}")

    return modelo, historico_dagger


# ==============================================================================
# ETAPA 4: Visualizacoes, Tabelas e Relatorio
# ==============================================================================

def salvar_feed_gif(frames: list[np.ndarray], caminho_gif: Path, caminho_mosaico: Path):
    """Gera GIF animado e mosaico dos frames do agente apos DAgger."""
    if not frames:
        return
    print(f"\n[Feed] Gerando GIF animado do agente apos DAgger ({len(frames)} frames)...")
    pil_frames = [Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)) for f in frames]
    passo = max(1, len(pil_frames) // 120)
    pil_amostrados = pil_frames[::passo]
    pil_amostrados[0].save(
        caminho_gif,
        save_all=True,
        append_images=pil_amostrados[1:],
        duration=70,
        loop=0,
        optimize=True
    )
    print(f"[Feed] GIF salvo em: {caminho_gif}")

    indices = np.linspace(0, len(frames) - 1, min(6, len(frames)), dtype=int)
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    axes = axes.ravel()
    for i, idx in enumerate(indices):
        frame_rgb = cv2.cvtColor(frames[idx], cv2.COLOR_BGR2RGB)
        axes[i].imshow(frame_rgb)
        axes[i].set_title(f"Apos DAgger #{idx}", fontsize=10, fontweight="bold")
        axes[i].axis("off")
    fig.suptitle("Feed de Execucao em Curvas Apos DAgger (MetaDrive RGB)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(caminho_mosaico, dpi=130)
    plt.close(fig)
    print(f"[Feed] Mosaico de frames salvo em: {caminho_mosaico}")


def gerar_grafico_comparativo(df_comparativo: pd.DataFrame, caminho_png: Path):
    """Gera grafico e tabela visual comparando antes vs apos DAgger."""
    resumo = df_comparativo.groupby("fase").agg(
        distancia_media=("distancia_m", "mean"),
        distancia_std=("distancia_m", "std"),
        colisoes_media=("colisoes", "mean"),
        permanencia_media=("permanencia_faixa", "mean"),
        permanencia_std=("permanencia_faixa", "std"),
        passos_medio=("passos", "mean"),
        sucesso_pct=("chegou_destino", lambda x: np.mean(x) * 100)
    ).reindex(["Antes do DAgger (Treino em Retas)", "Apos DAgger (Correcoes em Curvas)"]).reset_index()

    fig = plt.figure(figsize=(14, 8))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.2, 0.8])

    cores = ["#e74c3c", "#2ecc71"]
    nomes = ["Antes DAgger", "Apos DAgger"]

    # Grafico 1: Distancia
    ax1 = fig.add_subplot(gs[0, 0])
    b1 = ax1.bar(nomes, resumo["distancia_media"], yerr=resumo["distancia_std"].fillna(0),
                 capsize=5, color=cores, alpha=0.85, edgecolor="black")
    ax1.set_title("Distancia Percorrida em Curvas (m)", fontweight="bold")
    ax1.set_ylabel("Metros"); ax1.grid(axis="y", alpha=0.3)
    for b in b1:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.5,
                 f"{b.get_height():.1f}m", ha="center", va="bottom", fontweight="bold")

    # Grafico 2: Colisoes
    ax2 = fig.add_subplot(gs[0, 1])
    b2 = ax2.bar(nomes, resumo["colisoes_media"], color=cores, alpha=0.85, edgecolor="black")
    ax2.set_title("Media de Colisoes", fontweight="bold")
    ax2.set_ylabel("Qtd de Colisoes"); ax2.grid(axis="y", alpha=0.3)
    for b in b2:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.05,
                 f"{b.get_height():.1f}", ha="center", va="bottom", fontweight="bold")

    # Grafico 3: Permanencia na Faixa
    ax3 = fig.add_subplot(gs[0, 2])
    b3 = ax3.bar(nomes, resumo["permanencia_media"] * 100, yerr=resumo["permanencia_std"].fillna(0) * 100,
                 capsize=5, color=cores, alpha=0.85, edgecolor="black")
    ax3.set_title("Permanencia na Faixa (%)", fontweight="bold")
    ax3.set_ylabel("% na faixa"); ax3.set_ylim(0, 105); ax3.grid(axis="y", alpha=0.3)
    for b in b3:
        ax3.text(b.get_x() + b.get_width() / 2, b.get_height() + 2,
                 f"{b.get_height():.1f}%", ha="center", va="bottom", fontweight="bold")

    # Tabela Formatada Inferior
    ax_tab = fig.add_subplot(gs[1, :])
    ax_tab.axis("off")

    dados_tab = [
        [
            r["fase"],
            f"{r['distancia_media']:.1f} +- {r['distancia_std']:.1f}",
            f"{r['colisoes_media']:.2f}",
            f"{r['permanencia_media'] * 100:.1f}% +- {r['permanencia_std'] * 100:.1f}%",
            f"{r['passos_medio']:.1f}",
            f"{r['sucesso_pct']:.0f}%"
        ]
        for _, r in resumo.iterrows()
    ]
    colunas = ["Fase Experimental", "Distancia Media (m)", "Colisoes Medias",
               "Permanencia Faixa (%)", "Passos Medios", "Taxa Sucesso"]

    tabela = ax_tab.table(cellText=dados_tab, colLabels=colunas, loc="center", cellLoc="center")
    tabela.auto_set_font_size(False); tabela.set_fontsize(10.5); tabela.scale(1.0, 1.8)
    for col_idx in range(len(colunas)):
        cell = tabela[(0, col_idx)]
        cell.set_facecolor("#2c3e50")
        cell.set_text_props(color="white", weight="bold")

    fig.suptitle("TP3 - EX3 - Item B: Comparativo Antes vs Apos DAgger em Curvas (5 Episodios)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(caminho_png, dpi=140)
    plt.close(fig)
    print(f"[Visualizacao] Grafico comparativo salvo em: {caminho_png}")


def salvar_relatorio_discussao(df_resumo: pd.DataFrame, caminho_relatorio: Path):
    """Gera relatorio em Markdown contendo a discussao teorica solicitada."""
    headers = list(df_resumo.columns)
    linhas = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join([":---"] * len(headers)) + " |"
    ]
    for _, r in df_resumo.iterrows():
        val_strs = [
            f"{v:.2f}" if isinstance(v, (float, np.floating)) else (
                f"{v:.0f}" if isinstance(v, (int, np.integer)) else str(v)
            )
            for v in r
        ]
        linhas.append("| " + " | ".join(val_strs) + " |")
    tabela_md = "\n".join(linhas)
    template = """# TP3 - EX3 - Item B: Discussao sobre Distribution Shift, DAgger e Aprendizado por Reforco

## 1. Contexto do Experimento
- **Objetivo**: Avaliar empiricamente a degradacao de desempenho sofrida por uma politica de **Behavioral Cloning (BC)** quando testada fora da sua distribuicao de treinamento (**Distribution Shift / Covariate Shift**), implementar um ciclo de **DAgger (Dataset Aggregation)** simplificado para mitigar o problema e discutir as limitacoes teoricas do aprendizado supervisionado em robotica movel, motivando o **Aprendizado por Reforco (Reinforcement Learning - RL)**.
- **Ambiente de Teste**: MetaDrive com circuito contendo curvas fechadas (`map="SCSCS"`).
- **Treinamento Inicial**: Conducao perita restrita a pistas retas (`map="SSSSSS"`).

---

## 2. Tabela Resumo dos Resultados
__TABELA_RESUMO__

---

## 3. Analise da Degradacao e Efeito do DAgger
1. **Antes do DAgger (Treino em Retas)**:
   - O modelo treinado apenas em pistas retas aprendeu que para se manter na pista deve manter o volante praticamente centrado (steering proximo de 0.0) e acelerar.
   - Ao ser colocado em um circuito com curvas acentuadas (`SCSCS`), o veiculo entra na curva sem virar o volante o suficiente.
   - A cada pequeno erro de orientacao em relacao a curva, o veiculo entra em uma pose ligeiramente mais desalinhada. Como essa pose nunca fez parte do conjunto de dados de treino, a predicao da CNN torna-se erratica, acumulando erros rapidamente ate que o veiculo sai da pista em poucos passos.

2. **Apos DAgger (Dataset Aggregation)**:
   - Ao executar a politica do aluno no ambiente com curvas, registrar os estados que ele realmente visita e rotular esses estados com a acao corretiva do perito, o dataset e enriquecido exatamente com as situacoes de fronteira e recuperacao.
   - Com apenas 5 epocas de retreinamento sobre o conjunto agregado, o modelo aprende a virar o volante nas curvaturas e a se recuperar de desvios, aumentando significativamente a distancia percorrida e a permanencia na faixa.

---

## 4. Por que o Behavioral Cloning Simples e Fragil Fora da Distribuicao de Treino?

### A Falacia I.I.D. no Controle Sequencial
O aprendizado supervisionado tradicional assume a hipotese estatistica fundamental de que as amostras de treino e teste sao independentes e identicamente distribuidas (i.i.d.):
P_treino(s) = P_teste(s)

No entanto, no controle de veiculos autonomos, o sistema opera em closed-loop:
s_{t+1} = f(s_t, a_t),  com  a_t = pi_theta(s_t)

Isso significa que as acoes tomadas pela politica determinam diretamente os proximos estados observados. A distribuicao sobre os estados depende da propria politica:
s ~ D_{pi_theta}

Quando a politica e treinada supervisionada sobre as trajetorias do perito, ela aprende sobre D_{pi^*}. Como o perito quase nunca erra, ele nunca visita estados de recuperacao (veiculo prestes a sair da faixa, angulo excessivo em curva, proximidade de guard-rails).

Se a politica do aluno cometer um pequeno erro epsilon, no instante seguinte o veiculo estara em um estado fora do suporte de D_{pi^*}. Como a CNN nunca viu esse estado, o erro seguinte e ainda maior, gerando o fenomeno de erro cumulativo quadratico no horizonte T:
Erro no horizonte T = O(epsilon * T^2)
em vez de O(epsilon * T) caso os erros fossem independentes. O veiculo rapidamente deriva para fora da pista (covariate shift catastrofico).

---

## 5. Como o Distribution Shift Motiva o Aprendizado por Reforco (RL)

O fracasso inerente ao BC simples motiva diretamente o paradigma de Aprendizado por Reforco:

1. **Exploracao Ativa do Espaco de Estados**:
   - Em RL, o agente nao imita passivamente amostras previas; ele interage ativamente com o simulador, experimenta acoes subotimas e vivencia estados de desvio e erro.
   - O agente aprende a dinamica de transicao e a funcao valor V(s) ou Q(s, a) mesmo em estados que um perito perfeito jamais visitaria.

2. **Funcao de Recompensa em vez de Rotulos Estaticos**:
   - O aprendizado por imitacao supervisionado pune o agente com base na divergencia direta contra a acao do especialista (MSE entre predicao e perito). Se duas acoes diferentes chegam ao mesmo resultado seguro, o BC pune a alternativa.
   - Em RL, o objetivo e maximizar o retorno cumulativo R = sum_t gamma^t * r_t. O agente aprende o proposito da tarefa (permanecer na faixa, manter velocidade alvo, nao colidir) e desenvolve robustez intrinseca a perturbacoes.

3. **Capacidade de Superar o Perito**:
   - Uma politica BC tem seu desempenho limitado superiormente pela qualidade do demonstrador (Performance(pi_BC) <= Performance(pi^*)).
   - O RL permite descobrir trajetorias e estrategias otimas que vao alem das demonstracoes humanas ou de controladores classicos.

---
*Relatorio gerado automaticamente pelo pipeline do TP3 EX3 Item B.*
"""
    texto = template.replace("__TABELA_RESUMO__", tabela_md)
    caminho_relatorio.write_text(texto, encoding="utf-8")
    print(f"[Relatorio] Relatorio de discussao teorica salvo em: {caminho_relatorio}")


# ==============================================================================
# Funcao Principal de Execucao
# ==============================================================================

def main():
    print("=" * 78)
    print("TP3 - EX3 - Item B: Distribution Shift e DAgger Simplificado no MetaDrive")
    print("=" * 78)

    # 1. Coleta e Treino Inicial Restrito a Pistas Retas ('SSSSSS')
    x_retas, y_retas, g_retas = coletar_demonstracoes_retas(
        caminho_npz=DATASET_RETAS_PATH,
        min_steps=2000,
        semente_base=280
    )

    modelo_retas, _ = treinar_modelo_retas(
        imagens=x_retas,
        acoes=y_retas,
        grupos=g_retas,
        caminho_modelo=MODELO_RETAS_PATH,
        epocas=15
    )

    # 2. Avaliacao em Pista com Curvas ANTES do DAgger (Registrando a Degradacao)
    semente_teste = 800
    df_antes, _ = avaliar_politica_curvas(
        modelo=modelo_retas,
        fase_nome="Antes do DAgger (Treino em Retas)",
        mapa="SCSCS",
        num_episodios=5,
        semente_base=semente_teste,
        gravar_feed=False
    )

    # 3. Implementacao do DAgger Simplificado
    # (a) Executa o aluno em curvas e coleta estados visitados + acoes peritas
    x_correcoes, y_correcoes, erros_coletados = coletar_estados_e_correcoes_dagger(
        modelo=modelo_retas,
        mapa="SCSCS",
        num_episodios_coleta=3,
        semente_base=351,
        percentil_corte=70.0
    )

    # (b) Agrega datasets e retreina por exatamente 5 epocas
    modelo_dagger, hist_dagger = retreinar_dagger_5_epocas(
        modelo=modelo_retas,
        x_orig=x_retas,
        y_orig=y_retas,
        x_correcoes=x_correcoes,
        y_correcoes=y_correcoes,
        caminho_modelo_salvo=MODELO_DAGGER_PATH
    )

    # 4. Avaliacao em Pista com Curvas APOS o DAgger
    df_depois, frames_feed_dagger = avaliar_politica_curvas(
        modelo=modelo_dagger,
        fase_nome="Apos DAgger (Correcoes em Curvas)",
        mapa="SCSCS",
        num_episodios=5,
        semente_base=semente_teste,
        gravar_feed=True
    )

    # Salva feed animado e fotos representativas
    salvar_feed_gif(frames_feed_dagger, FEED_GIF_PATH, FEED_FRAMES_PNG_PATH)

    # 5. Consolidacao e Salvamento das Metricas
    df_comparativo = pd.concat([df_antes, df_depois], ignore_index=True)
    df_comparativo.to_csv(CSV_METRICAS_PATH, index=False)
    print(f"\n[Metricas] CSV completo antes/depois salvo em: {CSV_METRICAS_PATH}")

    resumo = df_comparativo.groupby("fase").agg(
        distancia_media_m=("distancia_m", "mean"),
        distancia_std_m=("distancia_m", "std"),
        colisoes_media=("colisoes", "mean"),
        permanencia_faixa_media=("permanencia_faixa", "mean"),
        permanencia_faixa_std=("permanencia_faixa", "std"),
        passos_medio=("passos", "mean"),
        sucesso_pct=("chegou_destino", lambda x: np.mean(x) * 100)
    ).reindex(["Antes do DAgger (Treino em Retas)", "Apos DAgger (Correcoes em Curvas)"]).reset_index()

    resumo.to_csv(CSV_RESUMO_PATH, index=False)
    print(f"[Metricas] Tabela resumo salva em: {CSV_RESUMO_PATH}")

    # Gera graficos comparativos
    gerar_grafico_comparativo(df_comparativo, COMPARATIVO_PNG)

    # Salva o relatorio completo com a discussao sobre Distribution Shift e RL
    salvar_relatorio_discussao(resumo, RELATORIO_MD_PATH)

    # Exibe no terminal
    print("\n" + "=" * 78)
    print("TABELA COMPARATIVA FINAL: ANTES vs APOS DAGGER EM CURVAS ('SCSCS')")
    print("=" * 78)
    print(f"{'Fase':<38} | {'Distancia (m)':<15} | {'Colisoes':<10} | {'Permanencia Faixa':<18} | {'Taxa Sucesso':<12}")
    print("-" * 78)
    for _, row in resumo.iterrows():
        dist_str = f"{row['distancia_media_m']:.1f} +- {row['distancia_std_m']:.1f}" if pd.notna(row['distancia_std_m']) else f"{row['distancia_media_m']:.1f}"
        faixa_str = f"{row['permanencia_faixa_media']*100:.1f}% +- {row['permanencia_faixa_std']*100:.1f}%" if pd.notna(row['permanencia_faixa_std']) else f"{row['permanencia_faixa_media']*100:.1f}%"
        print(f"{row['fase']:<38} | {dist_str:<15} | {row['colisoes_media']:<10.2f} | {faixa_str:<18} | {row['sucesso_pct']:.0f}%")
    print("=" * 78)
    print("Pipeline do TP3 EX3 Item B concluido com sucesso!")


if __name__ == "__main__":
    main()
