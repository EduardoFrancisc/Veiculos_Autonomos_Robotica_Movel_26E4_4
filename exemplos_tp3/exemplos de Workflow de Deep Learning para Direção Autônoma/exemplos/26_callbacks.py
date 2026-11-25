"""
EXEMPLO 26 — CONFIGURAR EARLYSTOPPING E REDUCELRONPLATEAU

OBJETIVO
Demonstrar os callbacks solicitados para controlar o treinamento.

COMO FUNCIONA
EarlyStopping monitora val_loss, espera até dez épocas sem melhora e restaura os melhores pesos. ReduceLROnPlateau reduz a taxa de aprendizado quando a validação estagna.

IMPORTÂNCIA NA DIREÇÃO AUTÔNOMA
Os callbacks reduzem treinamento desnecessário e permitem refinar a otimização. Eles dependem de um conjunto de validação representativo.

COMO EXECUTAR
python exemplos/26_callbacks.py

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
for callback in make_callbacks():
    print(type(callback).__name__,callback.get_config())
