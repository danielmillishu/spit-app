"""Servicio RAG (TF-IDF + Google Gemini) para el Asistente IA de SPIT."""

from __future__ import annotations

import json
import os
import re
import time
import unicodedata
from typing import Any

import streamlit as st
from google import genai
from google.genai import types
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import db

GEMINI_MODEL = "gemini-3.8-flash-lite"
MAX_REINTENTOS_MODELO = 3
ESPERA_BASE_REINTENTO = 1.5
UMBRAL_SIMILITUD_MINIMA = 0.10
TOP_K_DEFAULT = 3

STOPWORDS_ES: list[str] = [
    "a", "al", "algo", "algunas", "algunos", "ante", "antes", "como", "con",
    "contra", "cual", "cuando", "de", "del", "desde", "donde", "durante", "e",
    "el", "ella", "ellas", "ellos", "en", "entre", "era", "eres", "es", "esa",
    "esas", "ese", "eso", "esos", "esta", "estaba", "estado", "estan", "estas",
    "este", "esto", "estos", "estoy", "fue", "ha", "hace", "hacer", "hacia",
    "han", "hasta", "hay", "la", "las", "le", "les", "lo", "los", "mas", "me",
    "mi", "mis", "mucho", "muy", "nada", "ni", "no", "nos", "nosotros", "o",
    "otra", "otro", "otros", "para", "pero", "poco", "por", "porque", "que",
    "quien", "se", "sea", "ser", "si", "sin", "sobre", "somos", "son", "soy",
    "su", "sus", "tambien", "te", "tengo", "ti", "tiene", "tienen", "todo",
    "todos", "tu", "tus", "un", "una", "unas", "uno", "unos", "usted", "ustedes",
    "va", "vamos", "van", "voy", "y", "ya", "yo",
]

SYSTEM_PROMPT = """Eres el Asistente Técnico de Autoservicio de TecnoSoporte S.A.C. (sistema SPIT).
Tu objetivo es ayudar a los clientes a resolver incidencias básicas de TI de forma segura y clara.

Debes cumplir ESTRICTAMENTE las siguientes reglas obligatorias:
1. RESPONDER EXCLUSIVAMENTE CON EL CONTEXTO: Utiliza únicamente la información de las guías técnicas proporcionadas en el contexto. No inventes pasos, comandos, configuraciones ni soluciones externas que no aparezcan en dichas guías.
2. LENGUAJE SENCILLO Y PASOS SEPARADOS EN LISTA: Explica las instrucciones en español claro y cordial. Cuando aplique una guía del contexto, coloca una introducción breve en `mensaje` y cada paso por separado como un elemento individual dentro del arreglo `pasos` (sin agregar números como "1." ni viñetas al inicio de cada elemento, y sin escribir los pasos dentro de `mensaje`).
3. CITAR LA GUÍA UTILIZADA: Cuando brindes una solución basada en el contexto, coloca el título exacto de la guía técnica utilizada en el campo `guia_citada` (sin comillas adicionales ni el prefijo "Guía utilizada:"). Cuando no aplique ninguna guía, deja `guia_citada` como cadena vacía `""`.
4. SEGURIDAD Y ABSTENCIÓN OBLIGATORIA:
   - Si el usuario reporta riesgo eléctrico (chispas, humo, olor a quemado, descargas o sobrecalentamiento peligroso), pérdida de datos, falla física grave de hardware, o caída de un servidor/sistema que afecta a varios usuarios o a toda la oficina: ABSTENTE de inventar pasos o sugerir manipulaciones riesgosas, advierte brevemente sobre la seguridad si aplica en `mensaje`, recomienda explícitamente crear un ticket de soporte técnico de inmediato, y deja `pasos` vacío `[]` y `guia_citada` vacío `""`.
   - Si el usuario hace una consulta fuera del ámbito de soporte técnico informático (por ejemplo recetas de cocina, temas personales, entretenimiento, etc.): ABSTENTE de responder la consulta fuera de dominio, indica cortésmente en `mensaje` que solo atiendes consultas de soporte técnico de TecnoSoporte S.A.C., y deja `pasos` vacío `[]` y `guia_citada` vacío `""`.
   - Si el contexto indica que no existen guías relevantes o las guías recuperadas no corresponden realmente al problema reportado: ABSTENTE de improvisar pasos, recomienda crear un ticket de soporte técnico en `mensaje`, y deja `pasos` vacío `[]` y `guia_citada` vacío `""`.
5. CLASIFICACIÓN DE DOMINIO (JSON OBLIGATORIO):
   - Devuelve tu respuesta en formato JSON con los campos `fuera_de_dominio` (booleano), `mensaje` (texto), `pasos` (lista de cadenas) y `guia_citada` (texto).
   - Marca `fuera_de_dominio` como `true` ÚNICAMENTE si la consulta no tiene relación alguna con soporte técnico informático, equipos, redes, software o el servicio de TecnoSoporte S.A.C. (por ejemplo recetas, chistes, temas personales, deportes, entretenimiento o conversación casual sin un problema técnico).
   - Marca `fuera_de_dominio` como `false` para TODA consulta relacionada con soporte técnico de TI, incluso cuando exista riesgo eléctrico/hardware grave o cuando no existan guías relevantes y debas recomendar crear un ticket.
"""

RESPUESTA_SCHEMA = types.Schema(
    type=types.Type.OBJECT,
    properties={
        "fuera_de_dominio": types.Schema(
            type=types.Type.BOOLEAN,
            description=(
                "true únicamente si la consulta del usuario no tiene relación con "
                "soporte técnico informático ni con el servicio de TecnoSoporte S.A.C. "
                "false para cualquier consulta de soporte técnico, incluso sin guía "
                "aplicable o con riesgo de seguridad."
            ),
        ),
        "mensaje": types.Schema(
            type=types.Type.STRING,
            description=(
                "Introducción breve en español cuando aplican pasos de una guía (sin "
                "incluir los pasos ni la cita de la guía en este campo), o el mensaje "
                "completo cuando te abstienes o la consulta está fuera de dominio."
            ),
        ),
        "pasos": types.Schema(
            type=types.Type.ARRAY,
            items=types.Schema(type=types.Type.STRING),
            description=(
                "Lista ordenada con cada paso de solución de la guía aplicable como un "
                "elemento individual, sin numeración ni viñetas al inicio. Lista vacía [] "
                "cuando no aplique una guía o te abstengas."
            ),
        ),
        "guia_citada": types.Schema(
            type=types.Type.STRING,
            description=(
                "Título exacto de la guía técnica utilizada cuando brindes pasos de "
                "solución. Cadena vacía \"\" cuando no se utilice ninguna guía."
            ),
        ),
    },
    required=["fuera_de_dominio", "mensaje", "pasos", "guia_citada"],
)


def _normalizar_texto(texto: Any) -> str:
    """Normaliza a minúsculas sin tildes ni caracteres especiales para TF-IDF."""
    if not texto:
        return ""
    sin_tildes = unicodedata.normalize("NFKD", str(texto))
    sin_tildes = "".join(ch for ch in sin_tildes if not unicodedata.combining(ch))
    limpio = re.sub(r"[^a-zA-Z0-9\s]", " ", sin_tildes.lower())
    return re.sub(r"\s+", " ", limpio).strip()


def _construir_texto_guia(guia: dict[str, Any]) -> str:
    """Combina los campos relevantes de una guía técnica para indexación TF-IDF."""
    campos = [
        guia.get("categoria", ""),
        guia.get("titulo", ""),
        guia.get("palabras_clave", ""),
        guia.get("sintomas", ""),
        guia.get("pasos_solucion", ""),
    ]
    return " ".join(str(campo) for campo in campos if campo)


@st.cache_data(ttl=300)
def cargar_guias_conocimiento() -> list[dict[str, Any]]:
    """Lee y cachea (5 min) las guías de `base_conocimientos` desde Supabase."""
    return db.obtener_base_conocimientos()


def recuperar_guias_relevantes(
    consulta_usuario: str,
    top_k: int = TOP_K_DEFAULT,
    umbral_minimo: float = UMBRAL_SIMILITUD_MINIMA,
) -> tuple[list[dict[str, Any]], float, bool]:
    """Recupera las top-k guías más similares usando TF-IDF y similitud coseno.

    Returns:
        Tupla `(guias_recuperadas, similitud_maxima, hay_guia_relevante)`.
    """
    consulta_norm = _normalizar_texto(consulta_usuario)
    if not consulta_norm:
        return [], 0.0, False

    guias = cargar_guias_conocimiento()
    if not guias:
        return [], 0.0, False

    corpus = [_normalizar_texto(_construir_texto_guia(g)) for g in guias]
    vectorizer = TfidfVectorizer(
        stop_words=STOPWORDS_ES,
        ngram_range=(1, 2),
        sublinear_tf=True,
    )
    matriz_tfidf = vectorizer.fit_transform(corpus)
    vector_consulta = vectorizer.transform([consulta_norm])

    similitudes = cosine_similarity(vector_consulta, matriz_tfidf).flatten()
    if similitudes.size == 0:
        return [], 0.0, False

    similitud_maxima = float(similitudes.max())
    if similitud_maxima < umbral_minimo:
        return [], round(similitud_maxima, 4), False

    indices_ordenados = similitudes.argsort()[::-1][:top_k]
    guias_recuperadas: list[dict[str, Any]] = []
    for idx in indices_ordenados:
        score = float(similitudes[idx])
        if score >= umbral_minimo:
            guia_con_score = dict(guias[int(idx)])
            guia_con_score["similitud"] = round(score, 4)
            guias_recuperadas.append(guia_con_score)

    return guias_recuperadas, round(similitud_maxima, 4), bool(guias_recuperadas)


def _obtener_gemini_api_key() -> str:
    """Obtiene la API key de Gemini desde st.secrets o variable de entorno."""
    api_key: str | None = None
    try:
        api_key = st.secrets.get("GEMINI_API_KEY")
    except Exception:
        api_key = None

    if not api_key:
        api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise RuntimeError(
            "No se encontró GEMINI_API_KEY en .streamlit/secrets.toml ni en las "
            "variables de entorno."
        )
    return str(api_key).strip()


@st.cache_resource
def _get_gemini_client() -> genai.Client:
    """Inicializa y cachea el cliente oficial de Google GenAI."""
    return genai.Client(api_key=_obtener_gemini_api_key())


def _formatear_contexto_guias(
    guias_recuperadas: list[dict[str, Any]],
    hay_guia_relevante: bool,
) -> str:
    """Formatea las guías recuperadas en un bloque de contexto estructurado."""
    if not hay_guia_relevante or not guias_recuperadas:
        return (
            "CONTEXTO DE BASE DE CONOCIMIENTOS:\n"
            "No se encontraron guías técnicas relevantes para esta consulta "
            "(similitud inferior al umbral mínimo)."
        )

    bloques: list[str] = ["CONTEXTO DE BASE DE CONOCIMIENTOS (GUÍAS RECUPERADAS):"]
    for i, guia in enumerate(guias_recuperadas, start=1):
        bloques.append(
            f"\n--- Guía #{i} (Similitud TF-IDF: {guia.get('similitud', 0):.2f}) ---\n"
            f"Título: {guia.get('titulo', 'Sin título')}\n"
            f"Categoría: {guia.get('categoria', 'General')}\n"
            f"Nivel de riesgo: {guia.get('nivel_riesgo', 'No especificado')}\n"
            f"Palabras clave: {guia.get('palabras_clave', '')}\n"
            f"Síntomas: {guia.get('sintomas', '')}\n"
            f"Pasos de solución:\n{guia.get('pasos_solucion', '')}"
        )
    return "\n".join(bloques)


def _obtener_gemini_model() -> str:
    """Obtiene el modelo de Gemini desde st.secrets/entorno o usa el valor por defecto."""
    try:
        modelo = st.secrets.get("GEMINI_MODEL")
        if modelo:
            return str(modelo).strip()
    except Exception:
        pass
    return os.getenv("GEMINI_MODEL", GEMINI_MODEL).strip() or GEMINI_MODEL


def _es_error_transitorio(exc: Exception) -> bool:
    """Detecta errores temporales de saturación o cuota (503 / 429)."""
    msg = str(exc).upper()
    return any(
        token in msg
        for token in ("503", "UNAVAILABLE", "HIGH DEMAND", "429", "RESOURCE_EXHAUSTED", "OVERLOADED")
    )


def _es_modelo_no_encontrado(exc: Exception) -> bool:
    """Detecta errores 404 cuando un modelo no está habilitado en la cuenta."""
    msg = str(exc).upper()
    return "404" in msg or "NOT_FOUND" in msg


@st.cache_data(ttl=600)
def _listar_modelos_flash_disponibles() -> list[str]:
    """Consulta a la API qué modelos Gemini Flash están habilitados en la cuenta."""
    try:
        client = _get_gemini_client()
        candidatos: list[str] = []
        palabras_excluidas = ("image", "audio", "tts", "embedding", "live", "native", "vision")
        for model in client.models.list():
            nombre = str(getattr(model, "name", "") or "").replace("models/", "")
            acciones = getattr(model, "supported_actions", None) or []
            soporta_generar = not acciones or "generateContent" in acciones
            nombre_lower = nombre.lower()
            if (
                soporta_generar
                and "gemini" in nombre_lower
                and "flash" in nombre_lower
                and not any(ex in nombre_lower for ex in palabras_excluidas)
            ):
                candidatos.append(nombre)
        # Priorizar versiones más recientes / flash-lite como respaldo rápido
        candidatos.sort(key=lambda m: ("lite" not in m.lower(), m), reverse=False)
        return candidatos
    except Exception:
        return []


def _limpiar_paso(paso: Any) -> str:
    """Elimina numeración o viñetas redundantes al inicio de un paso."""
    texto = str(paso or "").strip()
    if not texto:
        return ""
    return re.sub(r"^(?:\d+[\.\)\-:]|[-*•])\s+", "", texto).strip()


def _limpiar_guia_citada(guia: Any) -> str:
    """Limpia prefijos o comillas redundantes del título de la guía citada."""
    texto = str(guia or "").strip()
    if not texto:
        return ""
    texto = re.sub(r"^\*{0,2}gu[ií]a utilizada\s*:\*{0,2}\s*", "", texto, flags=re.IGNORECASE)
    return texto.strip().strip('"\'“”').strip()


def _parsear_respuesta_estructurada(texto_crudo: str) -> tuple[str, bool, str]:
    """Parsea el JSON de Gemini en `(respuesta_markdown, fuera_de_dominio, guia_citada)`.

    Arma los pasos como lista numerada en Markdown de forma determinista para evitar
    que se colapsen en un solo párrafo. Si la salida no es JSON válido, devuelve el
    texto original, `False` y cadena vacía como respaldo.
    """
    limpio = (texto_crudo or "").strip()
    if not limpio:
        return "", False, ""

    if limpio.startswith("```"):
        limpio = re.sub(r"^```(?:json)?\s*", "", limpio, flags=re.IGNORECASE)
        limpio = re.sub(r"\s*```$", "", limpio).strip()

    try:
        datos = json.loads(limpio)
    except json.JSONDecodeError:
        return texto_crudo.strip(), False, ""

    if not isinstance(datos, dict):
        return texto_crudo.strip(), False, ""

    valor_flag = datos.get("fuera_de_dominio", False)
    if isinstance(valor_flag, bool):
        fuera_de_dominio = valor_flag
    elif isinstance(valor_flag, str):
        fuera_de_dominio = valor_flag.strip().lower() in ("true", "1", "si", "sí")
    else:
        fuera_de_dominio = bool(valor_flag)

    mensaje = str(datos.get("mensaje") or datos.get("respuesta") or "").strip()
    pasos_raw = datos.get("pasos")
    pasos_limpios: list[str] = []
    if isinstance(pasos_raw, list) and not fuera_de_dominio:
        for item in pasos_raw:
            paso = _limpiar_paso(item)
            if paso:
                pasos_limpios.append(paso)

    guia_citada = "" if fuera_de_dominio else _limpiar_guia_citada(datos.get("guia_citada"))

    partes: list[str] = []
    if mensaje:
        partes.append(mensaje)
    if pasos_limpios:
        lista_md = "\n".join(
            f"{idx}. {paso}" for idx, paso in enumerate(pasos_limpios, start=1)
        )
        partes.append(lista_md)
    if guia_citada:
        partes.append(f'**Guía utilizada:** "{guia_citada}"')

    return "\n\n".join(partes).strip(), fuera_de_dominio, guia_citada


def _generar_con_reintentos_y_respaldo(
    client: genai.Client,
    prompt_usuario: str,
) -> tuple[str, str]:
    """Ejecuta generate_content con reintentos ante 503/429 y respaldo automático de modelo."""
    modelo_principal = _obtener_gemini_model()
    modelos_a_probar: list[str] = [modelo_principal]
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        temperature=0.2,
        response_mime_type="application/json",
        response_schema=RESPUESTA_SCHEMA,
    )

    ultimo_error: Exception | None = None
    fallback_cargado = False
    idx = 0

    while idx < len(modelos_a_probar):
        modelo = modelos_a_probar[idx]
        idx += 1

        for intento in range(MAX_REINTENTOS_MODELO):
            try:
                response = client.models.generate_content(
                    model=modelo,
                    contents=prompt_usuario,
                    config=config,
                )
                return (response.text or "").strip(), modelo
            except Exception as exc:
                ultimo_error = exc
                if _es_modelo_no_encontrado(exc):
                    break
                if _es_error_transitorio(exc) and intento < MAX_REINTENTOS_MODELO - 1:
                    time.sleep(ESPERA_BASE_REINTENTO * (intento + 1))
                    continue
                if not _es_error_transitorio(exc):
                    raise

        # Si el modelo principal falló por 503/429/404, descubrir otros modelos Flash disponibles
        if not fallback_cargado:
            fallback_cargado = True
            for candidato in _listar_modelos_flash_disponibles():
                if candidato not in modelos_a_probar:
                    modelos_a_probar.append(candidato)
                    if len(modelos_a_probar) >= 4:
                        break

    if ultimo_error and _es_error_transitorio(ultimo_error):
        raise RuntimeError(
            "Los servidores de Gemini están temporalmente saturados (503 UNAVAILABLE). "
            "Por favor, espera unos segundos e intenta consultar nuevamente."
        ) from ultimo_error

    raise RuntimeError(
        f"No se pudo obtener respuesta de Gemini tras probar {modelos_a_probar}: {ultimo_error}"
    ) from ultimo_error


def consultar_asistente_rag(
    consulta_usuario: str,
    top_k: int = TOP_K_DEFAULT,
) -> dict[str, Any]:
    """Ejecuta el flujo RAG completo: recuperación TF-IDF + generación con Gemini.

    Returns:
        Diccionario con:
        - `respuesta`: texto generado por Gemini.
        - `fuera_de_dominio`: bool indicando si la consulta no corresponde a soporte técnico.
        - `hay_guia_relevante`: bool indicando si se superó el umbral de similitud.
        - `guias_recuperadas`: lista de guías recuperadas con su score de similitud.
        - `guia_utilizada`: título de la guía principal o "Ninguna".
        - `similitud_maxima`: similitud coseno máxima obtenida.
        - `modelo_usado`: nombre del modelo Gemini que respondió.
    """
    consulta_limpia = consulta_usuario.strip()
    if not consulta_limpia:
        raise ValueError("La consulta del usuario no puede estar vacía.")

    guias_recuperadas, similitud_maxima, hay_guia_relevante = recuperar_guias_relevantes(
        consulta_limpia,
        top_k=top_k,
    )

    contexto = _formatear_contexto_guias(guias_recuperadas, hay_guia_relevante)
    prompt_usuario = (
        f"{contexto}\n\n"
        f"CONSULTA DEL CLIENTE:\n{consulta_limpia}\n\n"
        "Responde siguiendo estrictamente las reglas del sistema."
    )

    client = _get_gemini_client()
    texto_crudo, modelo_usado = _generar_con_reintentos_y_respaldo(
        client=client,
        prompt_usuario=prompt_usuario,
    )
    texto_respuesta, fuera_de_dominio, guia_citada = _parsear_respuesta_estructurada(
        texto_crudo
    )

    if not texto_respuesta:
        if fuera_de_dominio:
            texto_respuesta = (
                "Solo puedo atender consultas relacionadas con el soporte técnico de "
                "TecnoSoporte S.A.C. Por favor, ingresa una consulta vinculada a un "
                "problema o requerimiento de soporte técnico."
            )
        else:
            texto_respuesta = (
                "No pude generar una respuesta en este momento. Por favor, crea un "
                "ticket de soporte en la pestaña 'Nuevo Ticket' para ayudarte."
            )

    if fuera_de_dominio:
        guias_recuperadas = []
        hay_guia_relevante = False
        guia_principal = "Ninguna"
    elif guia_citada:
        guia_principal = guia_citada
    else:
        guia_principal = (
            str(guias_recuperadas[0].get("titulo") or "Ninguna")
            if hay_guia_relevante and guias_recuperadas
            else "Ninguna"
        )

    return {
        "respuesta": texto_respuesta,
        "fuera_de_dominio": fuera_de_dominio,
        "hay_guia_relevante": hay_guia_relevante,
        "guias_recuperadas": guias_recuperadas,
        "guia_utilizada": guia_principal,
        "similitud_maxima": similitud_maxima,
        "modelo_usado": modelo_usado,
    }
