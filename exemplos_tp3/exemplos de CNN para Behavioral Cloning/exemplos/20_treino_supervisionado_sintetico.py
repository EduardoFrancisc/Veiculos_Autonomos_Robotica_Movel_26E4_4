"""
EXEMPLO 20 — Treino supervisionado com dados de demonstração sintéticos

OBJETIVO DIDÁTICO
Entender o ciclo model.fit sem aguardar a simulação. O exemplo cria imagens aleatórias e rótulos artificiais; serve apenas para testar a API de treino, não para avaliar direção.

COMO FUNCIONA
Este arquivo é autônomo: contém as importações e as funções necessárias para
realizar o experimento. Leia os comentários de cada etapa, execute o programa
e observe as imagens, tabelas ou arquivos produzidos.

COMO EXECUTAR
    python exemplos/20_treino_supervisionado_sintetico.py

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
import tensorflow as tf

rng = np.random.default_rng(20)
x = rng.integers(0, 256, size=(128, 96, 160, 3), dtype=np.uint8)
y = rng.uniform(-1, 1, size=(128, 2)).astype(np.float32)
entrada = tf.keras.Input(shape=(96, 160, 3))
z = tf.keras.layers.Rescaling(1/255.0)(entrada)
z = tf.keras.layers.Conv2D(32, 3, padding="same", activation="relu")(z)
z = tf.keras.layers.BatchNormalization()(z)
z = tf.keras.layers.MaxPooling2D()(z)
z = tf.keras.layers.Conv2D(64, 3, padding="same", activation="relu")(z)
z = tf.keras.layers.BatchNormalization()(z)
z = tf.keras.layers.MaxPooling2D()(z)
z = tf.keras.layers.Conv2D(128, 3, padding="same", activation="relu")(z)
z = tf.keras.layers.BatchNormalization()(z)
z = tf.keras.layers.MaxPooling2D()(z)
z = tf.keras.layers.GlobalAveragePooling2D()(z)
z = tf.keras.layers.Dense(128, activation="relu")(z)
z = tf.keras.layers.Dropout(0.30)(z)
z = tf.keras.layers.Dense(64, activation="relu")(z)
z = tf.keras.layers.Dropout(0.50)(z)
saida = tf.keras.layers.Dense(2, activation="linear")(z)
modelo = tf.keras.Model(entrada, saida)
modelo.compile(optimizer="adam", loss="mse", metrics=["mae"])
modelo.fit(x, y, epochs=2, batch_size=16, validation_split=0.2, verbose=2)
