"""Utilidades compartidas por los cuadernos 03 a 10.

Reúnen la localización de rutas, la lectura del conjunto etiquetado por el
cuaderno 02, la partición fija, las métricas de evaluación y el guardado de
predicciones y figuras. Así todos los experimentos usan exactamente los mismos
datos, la misma partición y las mismas métricas.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

SEMILLA = 2026


def raiz_repositorio():
    """Devuelve la raíz del repositorio desde la raíz o desde notebooks/."""
    for candidata in (Path("."), Path("..")):
        if (candidata / "data").is_dir() and (candidata / "src").is_dir():
            return candidata.resolve()
    raise FileNotFoundError("Arranca el cuaderno desde la raíz del repositorio o desde notebooks/.")


RAIZ = raiz_repositorio()
PROCESADOS = RAIZ / "data" / "processed"
FIGURAS = RAIZ / "figures"
RESULTADOS = RAIZ / "results"
PREDICCIONES = RESULTADOS / "predicciones"
for carpeta in (PROCESADOS, FIGURAS, RESULTADOS, PREDICCIONES):
    carpeta.mkdir(parents=True, exist_ok=True)


def cargar_dataset():
    """Lee el conjunto supervisado exportado por el cuaderno 02."""
    ruta = PROCESADOS / "dataset_labeled.jsonl.gz"
    if not ruta.is_file():
        raise FileNotFoundError("Ejecuta antes el cuaderno 02 para generar data/processed/.")
    datos = pd.read_json(ruta, lines=True, compression="gzip", dtype=False)
    for columna in ("startDate", "endDate"):
        datos[columna] = pd.to_datetime(datos[columna].replace("", None))
    return datos.set_index("projectID", drop=False)


def cargar_particion():
    """Lee la asignación fija de cada projectID a train, val o test (cuaderno 03)."""
    ruta = RESULTADOS / "particion.csv"
    if not ruta.is_file():
        raise FileNotFoundError("Ejecuta antes el cuaderno 03 para generar results/particion.csv.")
    return pd.read_csv(ruta).set_index("projectID")["particion"]


def datos_particionados():
    """Devuelve el conjunto etiquetado y un diccionario con los projectID de cada partición."""
    datos = cargar_dataset()
    particion = cargar_particion().reindex(datos.index)
    assert particion.notna().all(), "Hay proyectos sin partición asignada."
    ids = {nombre: datos.index[particion.eq(nombre)].to_numpy() for nombre in ("train", "val", "test")}
    return datos, ids


def metricas(y_real, y_pred):
    """Exactitud, F1 macro y F1 ponderado."""
    return {
        "accuracy": accuracy_score(y_real, y_pred),
        "macro_f1": f1_score(y_real, y_pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_real, y_pred, average="weighted", zero_division=0),
    }


def bootstrap(y_real, y_pred, n=1000, semilla=SEMILLA, y_pred_b=None):
    """Remuestrea el conjunto de evaluación con reemplazo.

    Devuelve los valores de exactitud y F1 macro en cada réplica. Si se pasa
    y_pred_b, devuelve también los valores del segundo modelo sobre las mismas
    réplicas, lo que permite calcular intervalos de diferencias emparejadas.
    """
    rng = np.random.default_rng(semilla)
    y_real, y_pred = np.asarray(y_real), np.asarray(y_pred)
    filas = []
    for _ in range(n):
        idx = rng.integers(0, len(y_real), len(y_real))
        fila = {
            "accuracy": accuracy_score(y_real[idx], y_pred[idx]),
            "macro_f1": f1_score(y_real[idx], y_pred[idx], average="macro", zero_division=0),
        }
        if y_pred_b is not None:
            yb = np.asarray(y_pred_b)[idx]
            fila["accuracy_b"] = accuracy_score(y_real[idx], yb)
            fila["macro_f1_b"] = f1_score(y_real[idx], yb, average="macro", zero_division=0)
        filas.append(fila)
    return pd.DataFrame(filas)


def guardar_predicciones(nombre, ids, y_pred, particion, nivel=2):
    """Guarda las predicciones de un experimento con su projectID para la evaluación conjunta."""
    ruta = PREDICCIONES / f"{nombre}__nivel{nivel}__{particion}.csv"
    pd.DataFrame({"projectID": ids, "prediccion": y_pred}).to_csv(ruta, index=False)
    return ruta


def guardar_figura(fig, nombre):
    """Guarda la figura en figures/ para que el README pueda enlazarla."""
    ruta = FIGURAS / f"{nombre}.png"
    fig.savefig(ruta, dpi=130, bbox_inches="tight")
    return ruta
