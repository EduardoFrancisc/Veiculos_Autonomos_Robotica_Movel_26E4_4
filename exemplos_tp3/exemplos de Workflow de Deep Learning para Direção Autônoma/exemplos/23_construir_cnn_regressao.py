"""
EXEMPLO 23 — CONSTRUIR A CNN DE REGRESSÃO

OBJETIVO
Implementar a arquitetura convolucional exigida para prever steering contínuo.

COMO FUNCIONA
A rede possui três blocos Conv2D, BatchNormalization e MaxPooling2D. Depois utiliza GlobalAveragePooling, camadas Dense, Dropout de 0.3 e 0.5 e uma saída linear com um neurônio. Compila com MSE e MAE.

IMPORTÂNCIA NA DIREÇÃO AUTÔNOMA
Convoluções extraem padrões espaciais da pista. A saída linear produz um comando contínuo, portanto não se usa softmax.

COMO EXECUTAR
python exemplos/23_construir_cnn_regressao.py

DADOS UTILIZADOS
O programa lê frames e comandos de direção do dataset Udacity Self-Driving Car
Simulator. O steering é mantido na unidade original do CSV (comando normalizado),
não convertido artificialmente para graus. Se o dataset completo não estiver
presente, execute primeiro download_udacity_dataset.py.
"""

import tensorflow as tf

def build_model():
    inputs = tf.keras.Input(shape=(96, 160, 3))
    x = tf.keras.layers.Rescaling(1./255)(inputs)
    for filters in (32, 64, 128):
        x = tf.keras.layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.MaxPooling2D(pool_size=2)(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dropout(.30)(x)
    x = tf.keras.layers.Dense(64, activation="relu")(x)
    x = tf.keras.layers.Dropout(.50)(x)
    outputs = tf.keras.layers.Dense(1, activation="linear")(x)
    model = tf.keras.Model(inputs, outputs)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss="mse", metrics=["mae"])
    return model

def make_callbacks():
    return [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=10, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=.5, patience=4, min_lr=1e-6)
    ]
model=build_model()
model.summary()
