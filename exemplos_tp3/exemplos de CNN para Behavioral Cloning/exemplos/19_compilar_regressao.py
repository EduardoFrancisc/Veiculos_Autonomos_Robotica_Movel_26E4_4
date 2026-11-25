"""
EXEMPLO 19 — Compilar regressão com MSE e MAE

OBJETIVO DIDÁTICO
Definir a função de perda e a métrica para prever steering e throttle/brake. MSE penaliza erros maiores com mais intensidade; MAE expressa o erro absoluto médio.

COMO FUNCIONA
Este arquivo é autônomo: contém as importações e as funções necessárias para
realizar o experimento. Leia os comentários de cada etapa, execute o programa
e observe as imagens, tabelas ou arquivos produzidos.

COMO EXECUTAR
    python exemplos/19_compilar_regressao.py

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

import tensorflow as tf

entrada = tf.keras.Input(shape=(96, 160, 3))
x = tf.keras.layers.Rescaling(1/255.0)(entrada)
x = tf.keras.layers.Conv2D(32, 3, padding="same", activation="relu")(x)
x = tf.keras.layers.BatchNormalization()(x)
x = tf.keras.layers.MaxPooling2D()(x)
x = tf.keras.layers.Conv2D(64, 3, padding="same", activation="relu")(x)
x = tf.keras.layers.BatchNormalization()(x)
x = tf.keras.layers.MaxPooling2D()(x)
x = tf.keras.layers.Conv2D(128, 3, padding="same", activation="relu")(x)
x = tf.keras.layers.BatchNormalization()(x)
x = tf.keras.layers.MaxPooling2D()(x)
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dense(128, activation="relu")(x)
x = tf.keras.layers.Dropout(0.30)(x)
x = tf.keras.layers.Dense(64, activation="relu")(x)
x = tf.keras.layers.Dropout(0.50)(x)
saida = tf.keras.layers.Dense(2, activation="linear")(x)
modelo = tf.keras.Model(entrada, saida)
modelo.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
               loss="mse", metrics=["mae"])
print("Loss:", modelo.loss, "| Métricas:", modelo.metrics_names)
