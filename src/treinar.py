import json
import os
import random

import numpy as np
import tensorflow as tf
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             precision_recall_fscore_support)

from modelos import (criar_lenet, criar_minialexnet, criar_minivggnet,
                     criar_mlp)

SEMENTE = 42
EPOCAS = 3
BATCH = 256
PASTA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "resultados")


def fixar_semente():
    random.seed(SEMENTE)
    np.random.seed(SEMENTE)
    tf.random.set_seed(SEMENTE)


def carregar_dados():
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    print("Treino:", x_train.shape, y_train.shape)
    print("Teste:", x_test.shape, y_test.shape)
    x_train = x_train.astype("float32")[..., None] / 255.0
    x_test = x_test.astype("float32")[..., None] / 255.0
    # validação separada do treino (últimas 6000 imagens); o teste fica intocado
    x_val, y_val = x_train[-6000:], y_train[-6000:]
    x_train, y_train = x_train[:-6000], y_train[:-6000]
    return x_train, y_train, x_val, y_val, x_test, y_test


def para_3_canais(x):
    return np.repeat(x, 3, axis=-1)


def main():
    os.makedirs(PASTA, exist_ok=True)
    print("GPUs:", tf.config.list_physical_devices("GPU"))
    x_train, y_train, x_val, y_val, x_test, y_test = carregar_dados()
    print("Treino/Val/Teste:", len(x_train), len(x_val), len(x_test))

    modelos = [
        (criar_mlp, False),
        (criar_lenet, False),
        (criar_minivggnet, True),   # precisa de 3 canais
        (criar_minialexnet, False),
    ]
    resultados = {}
    for criar, tres_canais in modelos:
        fixar_semente()
        modelo = criar()
        nome = modelo.name
        print("\n=== ", nome, " ===")
        modelo.summary()

        xt, xv, xs = x_train, x_val, x_test
        if tres_canais:
            xt, xv, xs = para_3_canais(xt), para_3_canais(xv), para_3_canais(xs)

        modelo.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
                       loss="sparse_categorical_crossentropy",
                       metrics=["accuracy"])
        hist = modelo.fit(xt, y_train, epochs=EPOCAS, batch_size=BATCH,
                          validation_data=(xv, y_val), verbose=2)

        y_pred = np.argmax(modelo.predict(xs, batch_size=BATCH, verbose=0), axis=1)
        acc = accuracy_score(y_test, y_pred)
        prec, rec, f1, _ = precision_recall_fscore_support(
            y_test, y_pred, average="macro", zero_division=0)
        cm = confusion_matrix(y_test, y_pred, labels=list(range(10)))

        resultados[nome] = {
            "accuracy": float(acc),
            "precision_macro": float(prec),
            "recall_macro": float(rec),
            "f1_macro": float(f1),
            "parametros": int(modelo.count_params()),
            "val_accuracy_final": float(hist.history["val_accuracy"][-1]),
            "matriz_confusao": cm.tolist(),
        }
        print(f"{nome}: acc={acc:.4f} prec={prec:.4f} rec={rec:.4f} f1={f1:.4f}")

        with open(os.path.join(PASTA, f"sumario_{nome}.txt"), "w") as f:
            modelo.summary(print_fn=lambda s: f.write(s + "\n"))
        np.savetxt(os.path.join(PASTA, f"matriz_confusao_{nome}.csv"), cm,
                   fmt="%d", delimiter=",")

    with open(os.path.join(PASTA, "metricas.json"), "w") as f:
        json.dump(resultados, f, indent=2)
    print("\nResultados salvos em", os.path.abspath(PASTA))


if __name__ == "__main__":
    main()
