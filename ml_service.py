"""Servicio de inferencia de Machine Learning para priorización de tickets SPIT."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).resolve().parent / "spit_random_forest.joblib"

FEATURE_COLUMNS: list[str] = [
    "tipo_incidencia",
    "usuarios_afectados",
    "criticidad_sistema",
    "alcance_incidencia",
    "solucion_alternativa",
    "recurrencia",
    "proceso_esencial_afectado",
]

VALID_OPTIONS: dict[str, list[str]] = {
    "tipo_incidencia": ["Hardware", "Software", "Redes", "Acceso a sistemas"],
    "criticidad_sistema": ["Baja", "Media", "Alta", "Crítica"],
    "alcance_incidencia": ["Individual", "Grupal", "Área", "Varias áreas"],
    "solucion_alternativa": ["Disponible", "Parcial", "No disponible"],
    "recurrencia": ["Primera vez", "Ocasional", "Frecuente"],
    "proceso_esencial_afectado": ["Sí", "No"],
}

PRIORIDADES_ORDEN: list[str] = ["Baja", "Media", "Alta", "Crítica"]


@st.cache_resource
def cargar_modelo(model_path: str | Path = MODEL_PATH) -> Any:
    """Carga y cachea el pipeline entrenado desde disco."""
    ruta = Path(model_path)
    if not ruta.exists():
        raise FileNotFoundError(
            f"No se encontró el archivo del modelo en: {ruta}"
        )
    return joblib.load(ruta)


def _validar_y_construir_dataframe(datos_dict: dict[str, Any]) -> pd.DataFrame:
    """Valida las 7 variables requeridas y construye un DataFrame de 1 fila."""
    faltantes = [col for col in FEATURE_COLUMNS if col not in datos_dict]
    if faltantes:
        raise ValueError(
            f"Faltan columnas requeridas para la predicción: {', '.join(faltantes)}"
        )

    try:
        usuarios_afectados = int(datos_dict["usuarios_afectados"])
    except (TypeError, ValueError) as exc:
        raise ValueError("'usuarios_afectados' debe ser un número entero.") from exc

    if usuarios_afectados < 1:
        raise ValueError("'usuarios_afectados' debe ser mayor o igual a 1.")

    fila: dict[str, Any] = {"usuarios_afectados": usuarios_afectados}
    for columna, opciones in VALID_OPTIONS.items():
        valor = str(datos_dict[columna])
        if valor not in opciones:
            raise ValueError(
                f"Valor inválido para '{columna}': '{valor}'. "
                f"Opciones permitidas: {opciones}"
            )
        fila[columna] = valor

    return pd.DataFrame([fila], columns=FEATURE_COLUMNS)


def predecir_prioridad(datos_dict: dict[str, Any]) -> tuple[str, dict[str, float]]:
    """Predice la prioridad sugerida y sus probabilidades por clase.

    Args:
        datos_dict: Diccionario con las 7 variables de entrada del modelo.

    Returns:
        Tupla `(prioridad_sugerida, dict_probabilidades)` donde las probabilidades
        son flotantes estándar de Python (serializables a JSON).
    """
    df_entrada = _validar_y_construir_dataframe(datos_dict)
    modelo = cargar_modelo()

    prioridad_sugerida = str(modelo.predict(df_entrada)[0])
    probabilidades_raw = modelo.predict_proba(df_entrada)[0]
    clases = [str(clase) for clase in modelo.classes_]

    probabilidades_por_clase = {
        clase: round(float(prob), 4)
        for clase, prob in zip(clases, probabilidades_raw)
    }

    # Ordenar según la escala de prioridades esperada si las clases coinciden
    dict_probabilidades: dict[str, float] = {
        prioridad: probabilidades_por_clase[prioridad]
        for prioridad in PRIORIDADES_ORDEN
        if prioridad in probabilidades_por_clase
    }
    for clase, prob in probabilidades_por_clase.items():
        if clase not in dict_probabilidades:
            dict_probabilidades[clase] = prob

    return prioridad_sugerida, dict_probabilidades
