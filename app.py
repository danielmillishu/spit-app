"""Aplicación principal Streamlit - SPIT (Fases 1 y 2) para TecnoSoporte S.A.C."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import html
import json
from typing import Any

import pandas as pd
import streamlit as st

import db
import rag_service
from ml_service import PRIORIDADES_ORDEN, VALID_OPTIONS, predecir_prioridad

ESTADOS_TICKET: list[str] = ["Abierto", "En proceso", "Resuelto"]
PESTANAS_CLIENTE: list[str] = ["Asistente IA", "Nuevo Ticket", "Mis Tickets"]
META_CONCORDANCIA_ML = 80.0
META_AUTOSERVICIO = 30.0
TZ_UTC_MENOS_5 = timezone(timedelta(hours=-5))

COLORES_PRIORIDAD: dict[str, str] = {
    "Baja": "🟢",
    "Media": "🟡",
    "Alta": "🟠",
    "Crítica": "🔴",
}

st.set_page_config(
    page_title="SPIT - TecnoSoporte S.A.C.",
    page_icon="🎫",
    layout="wide",
)


# ---------------------------------------------------------------------------
# Utilidades de formato
# ---------------------------------------------------------------------------


def _parsear_fecha_utc_menos_5(valor: Any) -> datetime | None:
    """Convierte un timestamp ISO de Supabase a zona horaria UTC-5 (hora Perú)."""
    if not valor:
        return None
    texto = str(valor).strip()
    try:
        dt = datetime.fromisoformat(texto.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(TZ_UTC_MENOS_5)
    except ValueError:
        return None


def _formatear_fecha(valor: Any) -> str:
    """Formatea timestamps ISO provenientes de Supabase en hora UTC-5."""
    if not valor:
        return "—"
    dt = _parsear_fecha_utc_menos_5(valor)
    if dt is None:
        return str(valor)
    return dt.strftime("%Y-%m-%d %H:%M")


def _etiqueta_prioridad(prioridad: str | None) -> str:
    """Devuelve la prioridad con un indicador visual."""
    if not prioridad:
        return "—"
    icono = COLORES_PRIORIDAD.get(prioridad, "⚪")
    return f"{icono} {prioridad}"


def _etiqueta_tecnico(tecnico: dict[str, Any]) -> str:
    """Construye una etiqueta legible para mostrar un técnico en selectores."""
    nombre = (
        tecnico.get("nombre")
        or tecnico.get("nombre_completo")
        or tecnico.get("email")
        or f"Técnico #{tecnico.get('id')}"
    )
    especialidad = tecnico.get("especialidad")
    if especialidad:
        return f"{nombre} ({especialidad})"
    return str(nombre)


def _prioridad_efectiva(ticket: dict[str, Any]) -> str:
    """Devuelve la prioridad validada si existe, o en su defecto la sugerida por ML."""
    return str(ticket.get("prioridad_validada") or ticket.get("prioridad_sugerida") or "—")


def _mostrar_resultado_ml(
    prioridad_sugerida: str,
    dict_probabilidades: dict[str, float],
    ticket_id: Any = None,
) -> None:
    """Renderiza el resultado de la clasificación ML y su gráfico de barras."""
    st.subheader("Resultado de Priorización Inteligente")

    mensaje_id = f" (Ticket #{ticket_id})" if ticket_id is not None else ""
    etiqueta = _etiqueta_prioridad(prioridad_sugerida)

    if prioridad_sugerida == "Crítica":
        st.error(f"Prioridad recomendada{mensaje_id}: **{etiqueta}**")
    elif prioridad_sugerida == "Alta":
        st.warning(f"Prioridad recomendada{mensaje_id}: **{etiqueta}**")
    elif prioridad_sugerida == "Media":
        st.info(f"Prioridad recomendada{mensaje_id}: **{etiqueta}**")
    else:
        st.success(f"Prioridad recomendada{mensaje_id}: **{etiqueta}**")

    df_probas = pd.DataFrame(
        {
            "Prioridad": list(dict_probabilidades.keys()),
            "Probabilidad (%)": [round(p * 100, 2) for p in dict_probabilidades.values()],
        }
    ).set_index("Prioridad")

    col_chart, col_table = st.columns([2, 1])
    with col_chart:
        st.bar_chart(df_probas, y="Probabilidad (%)")
    with col_table:
        st.dataframe(df_probas, use_container_width=True)


# ---------------------------------------------------------------------------
# Vista Cliente
# ---------------------------------------------------------------------------


def _render_tab_nuevo_ticket() -> None:
    st.subheader("Registrar nueva incidencia")
    st.caption(
        "Complete los datos del incidente. El modelo de Machine Learning estimará "
        "automáticamente la prioridad sugerida."
    )

    prefill_activado = False
    if "prefill_cliente_ticket" in st.session_state:
        st.session_state["nuevo_ticket_cliente"] = st.session_state.pop(
            "prefill_cliente_ticket"
        )
        prefill_activado = True
    elif (
        not st.session_state.get("nuevo_ticket_cliente")
        and st.session_state.get("cliente_nombre_ia")
    ):
        st.session_state["nuevo_ticket_cliente"] = st.session_state["cliente_nombre_ia"]

    if "prefill_empresa_ticket" in st.session_state:
        st.session_state["nuevo_ticket_empresa"] = st.session_state.pop(
            "prefill_empresa_ticket"
        )
        prefill_activado = True
    elif (
        not st.session_state.get("nuevo_ticket_empresa")
        and st.session_state.get("cliente_empresa_ia")
    ):
        st.session_state["nuevo_ticket_empresa"] = st.session_state["cliente_empresa_ia"]

    if "prefill_descripcion_ticket" in st.session_state:
        st.session_state["nuevo_ticket_descripcion"] = st.session_state.pop(
            "prefill_descripcion_ticket"
        )
        prefill_activado = True

    if prefill_activado:
        st.session_state["mostrar_aviso_prefill"] = True

    if st.session_state.get("mostrar_aviso_prefill"):
        st.info(
            "Te hemos redirigido desde el Asistente IA. Ya prellenamos tu nombre, empresa y la "
            "descripción de tu incidencia; completa las variables restantes para registrar el ticket."
        )

    with st.form("form_nuevo_ticket"):
        id_col1, id_col2 = st.columns(2)
        with id_col1:
            cliente = st.text_input(
                "Nombre del cliente *",
                placeholder="Ej. Ana Torres",
                key="nuevo_ticket_cliente",
            )
        with id_col2:
            empresa = st.text_input(
                "Empresa *",
                placeholder="Ej. Comercial Andina S.A.C.",
                key="nuevo_ticket_empresa",
            )
        descripcion = st.text_area(
            "Descripción de la incidencia *",
            placeholder="Describe el problema presentado, mensajes de error y contexto...",
            height=110,
            key="nuevo_ticket_descripcion",
        )

        st.markdown("#### Variables de evaluación")
        col1, col2 = st.columns(2)

        with col1:
            tipo_incidencia = st.selectbox(
                "Tipo de incidencia",
                options=VALID_OPTIONS["tipo_incidencia"],
            )
            usuarios_afectados = st.number_input(
                "Usuarios afectados",
                min_value=1,
                value=1,
                step=1,
            )
            criticidad_sistema = st.selectbox(
                "Criticidad del sistema",
                options=VALID_OPTIONS["criticidad_sistema"],
            )
            alcance_incidencia = st.selectbox(
                "Alcance de la incidencia",
                options=VALID_OPTIONS["alcance_incidencia"],
            )

        with col2:
            solucion_alternativa = st.selectbox(
                "Solución alternativa",
                options=VALID_OPTIONS["solucion_alternativa"],
            )
            recurrencia = st.selectbox(
                "Recurrencia",
                options=VALID_OPTIONS["recurrencia"],
            )
            proceso_esencial_afectado = st.selectbox(
                "¿Proceso esencial afectado?",
                options=VALID_OPTIONS["proceso_esencial_afectado"],
            )

        enviado = st.form_submit_button(
            "Enviar ticket y calcular prioridad",
            type="primary",
            use_container_width=True,
        )

    if enviado:
        if not cliente.strip() or not empresa.strip() or not descripcion.strip():
            st.warning(
                "Por favor, complete el nombre del cliente, la empresa y la descripción de la incidencia."
            )
            return

        datos_ml: dict[str, Any] = {
            "tipo_incidencia": tipo_incidencia,
            "usuarios_afectados": int(usuarios_afectados),
            "criticidad_sistema": criticidad_sistema,
            "alcance_incidencia": alcance_incidencia,
            "solucion_alternativa": solucion_alternativa,
            "recurrencia": recurrencia,
            "proceso_esencial_afectado": proceso_esencial_afectado,
        }

        try:
            prioridad_sugerida, dict_probabilidades = predecir_prioridad(datos_ml)
        except Exception as exc:
            st.error(f"Error al ejecutar el modelo de Machine Learning: {exc}")
            return

        ticket_payload: dict[str, Any] = {
            "cliente": cliente.strip(),
            "empresa": empresa.strip(),
            "descripcion": descripcion.strip(),
            **datos_ml,
            "prioridad_sugerida": prioridad_sugerida,
            "probabilidades_ml": dict_probabilidades,
            "estado": "Abierto",
        }

        ticket_id: Any = None
        try:
            ticket_creado = db.crear_ticket(ticket_payload)
            ticket_id = ticket_creado.get("id")
            st.session_state["mostrar_aviso_prefill"] = False
            st.toast(f"Ticket #{ticket_id} registrado correctamente en Supabase.", icon="✅")
        except Exception as exc:
            st.error(f"No se pudo guardar el ticket en Supabase: {exc}")

        st.session_state["ultimo_ticket_resultado"] = {
            "prioridad_sugerida": prioridad_sugerida,
            "dict_probabilidades": dict_probabilidades,
            "ticket_id": ticket_id,
        }

    ultimo_resultado = st.session_state.get("ultimo_ticket_resultado")
    if ultimo_resultado:
        _mostrar_resultado_ml(
            ultimo_resultado["prioridad_sugerida"],
            ultimo_resultado["dict_probabilidades"],
            ticket_id=ultimo_resultado.get("ticket_id"),
        )
        if st.button(
            "📋 Ir a Mis Tickets",
            type="primary",
            use_container_width=True,
            key="btn_ir_mis_tickets_post_creacion",
        ):
            st.session_state.pop("ultimo_ticket_resultado", None)
            st.session_state["cliente_tab_destino"] = "Mis Tickets"
            st.rerun()


MESES_ES: dict[int, str] = {
    1: "enero",
    2: "febrero",
    3: "marzo",
    4: "abril",
    5: "mayo",
    6: "junio",
    7: "julio",
    8: "agosto",
    9: "septiembre",
    10: "octubre",
    11: "noviembre",
    12: "diciembre",
}


def _formatear_fecha_timeline(valor: Any) -> str:
    """Formatea fechas en hora UTC-5 para la línea de tiempo (ej. '26 noviembre • 12:15 pm')."""
    if not valor:
        return "Fecha no registrada"
    dt = _parsear_fecha_utc_menos_5(valor)
    if dt is None:
        return str(valor)
    mes = MESES_ES.get(dt.month, str(dt.month))
    hora_12 = dt.strftime("%I:%M %p").lstrip("0").lower()
    return f"{dt.day} {mes} • {hora_12}"


def _render_timeline_ticket_horizontal(
    ticket: dict[str, Any],
    nombre_tecnico: str | None = None,
) -> None:
    """Renderiza una línea de tiempo horizontal del progreso de un ticket."""
    estado_actual = str(ticket.get("estado") or "Abierto")
    paso_actual = (
        ESTADOS_TICKET.index(estado_actual)
        if estado_actual in ESTADOS_TICKET
        else 0
    )

    fecha_creacion = _formatear_fecha_timeline(
        ticket.get("created_at") or ticket.get("fecha_creacion") or ticket.get("fecha")
    )
    prioridad_efectiva = _prioridad_efectiva(ticket)
    tiene_validada = bool(ticket.get("prioridad_validada"))

    desc_abierto = (
        f"Recibimos tu ticket. Prioridad validada por soporte: {prioridad_efectiva}."
        if tiene_validada
        else f"Recibimos tu ticket. Prioridad inicial estimada por ML: {prioridad_efectiva}."
    )

    if paso_actual == 0:
        desc_proceso = (
            "Técnico asignado; pronto iniciará la revisión de tu incidencia."
            if nombre_tecnico
            else "Pendiente de asignación y diagnóstico por el equipo de soporte."
        )
        meta_proceso = f"Técnico: {nombre_tecnico}" if nombre_tecnico else "En espera de asignación"
    elif paso_actual == 1:
        desc_proceso = "Nuestro equipo de soporte está trabajando en la solución de tu incidencia."
        meta_proceso = f"Técnico: {nombre_tecnico}" if nombre_tecnico else "En atención técnica"
    else:
        desc_proceso = "El diagnóstico y la atención técnica fueron completados."
        meta_proceso = f"Atendido por: {nombre_tecnico}" if nombre_tecnico else "Atención completada"

    if paso_actual == 2:
        desc_resuelto = "Tu incidencia fue solucionada y el ticket quedó cerrado satisfactoriamente."
        fecha_cierre = ticket.get("updated_at") or ticket.get("fecha_cierre")
        meta_resuelto = (
            _formatear_fecha_timeline(fecha_cierre) if fecha_cierre else "Incidencia resuelta"
        )
    else:
        desc_resuelto = "Te mostraremos la confirmación aquí cuando el ticket sea resuelto."
        meta_resuelto = "Pendiente"

    pasos = [
        {
            "titulo": "Abierto",
            "descripcion": desc_abierto,
            "meta": fecha_creacion,
        },
        {
            "titulo": "En proceso",
            "descripcion": desc_proceso,
            "meta": meta_proceso,
        },
        {
            "titulo": "Resuelto",
            "descripcion": desc_resuelto,
            "meta": meta_resuelto,
        },
    ]

    bloques_pasos: list[str] = []
    for idx, paso in enumerate(pasos):
        es_completado = idx < paso_actual
        es_actual = idx == paso_actual
        es_pendiente = idx > paso_actual

        if es_actual and paso_actual == 2:
            dot_class = "spit-dot spit-dot-resolved"
            dot_icon = "✓"
            badge_html = '<span class="spit-badge spit-badge-resolved">Completado</span>'
        elif es_actual:
            dot_class = "spit-dot spit-dot-current"
            dot_icon = ""
            badge_html = '<span class="spit-badge spit-badge-current">Estado actual</span>'
        elif es_completado:
            dot_class = "spit-dot spit-dot-done"
            dot_icon = "✓"
            badge_html = ""
        else:
            dot_class = "spit-dot spit-dot-pending"
            dot_icon = ""
            badge_html = ""

        if idx < len(pasos) - 1:
            line_class = "spit-line spit-line-done" if idx < paso_actual else "spit-line spit-line-pending"
            line_html = f'<div class="{line_class}"></div>'
        else:
            line_html = ""

        content_class = "spit-step-body spit-step-pending" if es_pendiente else "spit-step-body"

        bloques_pasos.append(
            f'<div class="spit-step">'
            f'<div class="spit-step-track">'
            f'<div class="{dot_class}">{dot_icon}</div>'
            f'{line_html}'
            f'</div>'
            f'<div class="{content_class}">'
            f'<div class="spit-step-title">{html.escape(paso["titulo"])}{badge_html}</div>'
            f'<div class="spit-step-desc">{html.escape(paso["descripcion"])}</div>'
            f'<div class="spit-step-meta">{html.escape(paso["meta"])}</div>'
            f'</div>'
            f'</div>'
        )

    timeline_html = (
        "<style>"
        ".spit-timeline{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:0;margin:0.75rem 0 0.25rem 0;}"
        ".spit-step{position:relative;padding-right:1.25rem;}"
        ".spit-step:last-child{padding-right:0;}"
        ".spit-step-track{display:flex;align-items:center;margin-bottom:0.75rem;}"
        ".spit-dot{width:22px;height:22px;border-radius:50%;flex-shrink:0;display:flex;align-items:center;justify-content:center;font-size:12px;font-weight:700;color:#ffffff;box-sizing:border-box;}"
        ".spit-dot-done{background-color:#0b74de;}"
        ".spit-dot-current{background-color:#0b74de;box-shadow:0 0 0 5px rgba(11,116,222,0.22);}"
        ".spit-dot-resolved{background-color:#16a34a;box-shadow:0 0 0 5px rgba(22,163,74,0.22);}"
        ".spit-dot-pending{background-color:transparent;border:2.5px solid rgba(148,163,184,0.65);}"
        ".spit-line{height:3px;flex-grow:1;margin-left:10px;margin-right:-10px;border-radius:2px;}"
        ".spit-line-done{background-color:#0b74de;}"
        ".spit-line-pending{background-color:rgba(148,163,184,0.35);}"
        ".spit-step-body{padding-right:0.25rem;}"
        ".spit-step-pending{opacity:0.52;}"
        ".spit-step-title{font-weight:700;font-size:1rem;margin-bottom:0.35rem;display:flex;align-items:center;gap:0.45rem;flex-wrap:wrap;}"
        ".spit-step-desc{font-size:0.88rem;line-height:1.45;margin-bottom:0.35rem;opacity:0.9;}"
        ".spit-step-meta{font-size:0.8rem;opacity:0.65;}"
        ".spit-badge{font-size:0.7rem;font-weight:600;padding:0.12rem 0.5rem;border-radius:999px;}"
        ".spit-badge-current{background:rgba(11,116,222,0.14);color:#0b74de;}"
        ".spit-badge-resolved{background:rgba(22,163,74,0.15);color:#16a34a;}"
        "@media (max-width: 720px){.spit-timeline{grid-template-columns:1fr;gap:1rem;}.spit-step{padding-right:0;}.spit-line{display:none;}}"
        "</style>"
        f'<div class="spit-timeline">{"".join(bloques_pasos)}</div>'
    )

    with st.container(border=True):
        c_head, c_prio = st.columns([4, 1])
        with c_head:
            st.markdown(f"#### Seguimiento del Ticket #{ticket.get('id')}")
            st.caption(
                f"**Cliente:** {ticket.get('cliente') or ticket.get('nombre_cliente') or '—'}  ·  "
                f"**Empresa:** {ticket.get('empresa') or '—'}  ·  "
                f"**Tipo:** {ticket.get('tipo_incidencia') or '—'}"
            )
        with c_prio:
            st.markdown(
                f"<div style='text-align:right;padding-top:0.25rem;'>"
                f"<small style='opacity:0.7;'>Prioridad</small><br>"
                f"<strong>{html.escape(_etiqueta_prioridad(prioridad_efectiva))}</strong>"
                f"</div>",
                unsafe_allow_html=True,
            )

        st.markdown(f"**Descripción:** {ticket.get('descripcion') or '—'}")
        st.divider()
        st.markdown(timeline_html, unsafe_allow_html=True)


def _render_tab_mis_tickets() -> None:
    col_title, col_btn = st.columns([5, 1])
    with col_title:
        st.subheader("Mis Tickets registrados")
    with col_btn:
        if st.button("Actualizar", key="refresh_cliente", use_container_width=True):
            st.rerun()

    try:
        tickets = db.obtener_tickets()
    except Exception as exc:
        st.error(f"Error al consultar los tickets en Supabase: {exc}")
        return

    if not tickets:
        st.info("Aún no existen tickets registrados.")
        return

    mapa_tecnicos: dict[Any, str] = {}
    try:
        tecnicos = db.obtener_tecnicos()
        mapa_tecnicos = {
            tec["id"]: _etiqueta_tecnico(tec) for tec in tecnicos if "id" in tec
        }
    except Exception:
        mapa_tecnicos = {}

    st.caption(
        "Haz clic en la casilla o fila de cualquier ticket para ver su línea de tiempo de seguimiento."
    )

    filas = [
        {
            "ID": t.get("id"),
            "Fecha": _formatear_fecha(t.get("created_at") or t.get("fecha_creacion") or t.get("fecha")),
            "Cliente": t.get("cliente") or t.get("nombre_cliente") or "—",
            "Empresa": t.get("empresa") or "—",
            "Descripción": t.get("descripcion") or "—",
            "Prioridad": _etiqueta_prioridad(_prioridad_efectiva(t)),
            "Estado": t.get("estado") or "Abierto",
        }
        for t in tickets
    ]

    seleccion = st.dataframe(
        pd.DataFrame(filas),
        use_container_width=True,
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
        key="tabla_mis_tickets",
    )

    filas_seleccionadas = seleccion.selection.rows if seleccion and seleccion.selection else []
    if filas_seleccionadas:
        ticket_sel = tickets[filas_seleccionadas[0]]
        nombre_tecnico = mapa_tecnicos.get(ticket_sel.get("tecnico_id"))
        _render_timeline_ticket_horizontal(ticket_sel, nombre_tecnico=nombre_tecnico)
    else:
        st.info("👆 Selecciona un ticket de la tabla para desplegar su línea de tiempo.")


def _render_tab_asistente_ia() -> None:
    st.subheader("🤖 Asistente IA de Autoservicio — TecnoSoporte S.A.C.")
    st.caption(
        "Describe tu problema técnico en lenguaje natural. El asistente buscará "
        "en la base de conocimientos oficial y te guiará paso a paso."
    )

    cliente_nombre = str(st.session_state.get("cliente_nombre_ia") or "").strip()
    cliente_empresa = str(st.session_state.get("cliente_empresa_ia") or "").strip()
    if not cliente_nombre or not cliente_empresa:
        with st.container(border=True):
            st.markdown("#### Identificación del cliente")
            st.caption(
                "Antes de consultar con el Asistente IA, indícanos tu nombre y empresa. "
                "Si luego necesitas crear un ticket, los usaremos para prellenar tu solicitud."
            )
            with st.form("form_identificar_cliente_ia"):
                id_col1, id_col2 = st.columns(2)
                with id_col1:
                    nombre_input = st.text_input(
                        "Nombre del cliente *",
                        value=cliente_nombre,
                        placeholder="Ej. Ana Torres",
                    )
                with id_col2:
                    empresa_input = st.text_input(
                        "Empresa *",
                        value=cliente_empresa,
                        placeholder="Ej. Comercial Andina S.A.C.",
                    )
                continuar = st.form_submit_button(
                    "Continuar al Asistente IA",
                    type="primary",
                    use_container_width=True,
                )

            if continuar:
                if not nombre_input.strip() or not empresa_input.strip():
                    st.warning(
                        "Por favor, ingresa tu nombre y empresa antes de usar el Asistente IA."
                    )
                else:
                    st.session_state["cliente_nombre_ia"] = nombre_input.strip()
                    st.session_state["cliente_empresa_ia"] = empresa_input.strip()
                    st.rerun()
        return

    col_user, col_change = st.columns([5, 1])
    with col_user:
        st.markdown(f"👤 **Cliente:** {cliente_nombre}  ·  🏢 **Empresa:** {cliente_empresa}")
    with col_change:
        if st.button("Cambiar datos", key="btn_cambiar_nombre_ia", use_container_width=True):
            st.session_state.pop("cliente_nombre_ia", None)
            st.session_state.pop("cliente_empresa_ia", None)
            st.rerun()

    with st.form("form_asistente_ia"):
        consulta = st.text_area(
            "¿En qué podemos ayudarte?",
            placeholder="Ej. Mi impresora está en pausa y no imprime boletas...",
            height=100,
        )
        consultar = st.form_submit_button(
            "Consultar al Asistente IA",
            type="primary",
            use_container_width=True,
        )

    if consultar:
        if not consulta.strip():
            st.warning("Por favor, describe tu problema antes de consultar.")
        else:
            with st.spinner("Consultando base de conocimientos y generando respuesta..."):
                try:
                    resultado = rag_service.consultar_asistente_rag(consulta)
                    st.session_state["rag_consulta_actual"] = consulta.strip()
                    st.session_state["rag_resultado_actual"] = resultado
                    st.session_state["rag_feedback_estado"] = None
                except Exception as exc:
                    st.error(f"Error al consultar el Asistente IA: {exc}")

    resultado_actual: dict[str, Any] | None = st.session_state.get("rag_resultado_actual")
    consulta_actual: str = st.session_state.get("rag_consulta_actual", "")

    if not resultado_actual:
        return

    st.divider()
    st.markdown("### Respuesta del Asistente IA")
    with st.container(border=True):
        st.markdown(resultado_actual["respuesta"])

    fuera_de_dominio = bool(resultado_actual.get("fuera_de_dominio", False))
    if fuera_de_dominio:
        st.warning(
            "**Uso adecuado del sistema:** El Asistente IA de SPIT está destinado "
            "exclusivamente a consultas e incidencias de soporte técnico de TecnoSoporte S.A.C. "
            "Por favor, utiliza esta herramienta únicamente para temas relacionados con el "
            "servicio de soporte.",
            icon="⚠️",
        )
        return

    guias_recuperadas = resultado_actual.get("guias_recuperadas") or []
    similitud_maxima = float(resultado_actual.get("similitud_maxima") or 0.0)
    modelo_usado = resultado_actual.get("modelo_usado") or rag_service.GEMINI_MODEL
    with st.expander("Ver guías técnicas consultadas (TF-IDF)", expanded=False):
        st.caption(f"Modelo Gemini utilizado: `{modelo_usado}`")
        if guias_recuperadas:
            filas_guias = [
                {
                    "Título": g.get("titulo", "—"),
                    "Categoría": g.get("categoria", "—"),
                    "Nivel de riesgo": g.get("nivel_riesgo", "—"),
                    "Similitud": f"{float(g.get('similitud', 0)) * 100:.1f}%",
                }
                for g in guias_recuperadas
            ]
            st.dataframe(pd.DataFrame(filas_guias), use_container_width=True, hide_index=True)
        else:
            st.info(
                f"No se encontraron guías con relevancia suficiente en la base de "
                f"conocimientos (similitud máxima: {similitud_maxima * 100:.1f}%)."
            )

    feedback_estado = st.session_state.get("rag_feedback_estado")
    if feedback_estado == "resuelto":
        st.success(
            "¡Excelente! Hemos registrado que tu consulta fue resuelta por autoservicio."
        )
    elif feedback_estado == "ticket":
        st.info(
            "Registramos tu consulta y prellenamos el formulario en **Nuevo Ticket**."
        )
    else:
        st.markdown("#### ¿Esta respuesta resolvió tu problema?")
        btn_col1, btn_col2 = st.columns(2)
        with btn_col1:
            if st.button(
                "✅ Sí, resolvió mi problema",
                type="primary",
                use_container_width=True,
                key="btn_rag_resuelto",
            ):
                try:
                    db.registrar_consulta_autoservicio(
                        consulta_usuario=consulta_actual,
                        guia_utilizada=resultado_actual.get("guia_utilizada"),
                        resuelto=True,
                    )
                    st.session_state["rag_feedback_estado"] = "resuelto"
                    st.rerun()
                except Exception as exc:
                    st.error(f"No se pudo registrar la confirmación en Supabase: {exc}")

        with btn_col2:
            if st.button(
                "🎫 No, necesito crear un ticket",
                use_container_width=True,
                key="btn_rag_crear_ticket",
            ):
                try:
                    db.registrar_consulta_autoservicio(
                        consulta_usuario=consulta_actual,
                        guia_utilizada=resultado_actual.get("guia_utilizada"),
                        resuelto=False,
                    )
                    st.session_state["prefill_cliente_ticket"] = cliente_nombre
                    st.session_state["prefill_empresa_ticket"] = cliente_empresa
                    st.session_state["prefill_descripcion_ticket"] = consulta_actual
                    st.session_state["rag_feedback_estado"] = "ticket"
                    st.session_state["cliente_tab_destino"] = "Nuevo Ticket"
                    st.rerun()
                except Exception as exc:
                    st.error(f"No se pudo registrar la consulta en Supabase: {exc}")


def _render_bienvenida_cliente() -> None:
    """Pantalla inicial que pregunta al usuario si desea consultar primero al Asistente IA."""
    with st.container(border=True):
        st.subheader("¿Deseas consultar primero con el Asistente IA antes de generar un ticket?")
        st.write(
            "Nuestro **Asistente IA de Autoservicio** puede ayudarte a resolver incidencias "
            "frecuentes en segundos usando las guías técnicas oficiales de TecnoSoporte S.A.C. "
            "Si el problema persiste, te redirigiremos automáticamente a **Nuevo Ticket** con "
            "tus datos ya prellenados."
        )

        col_si, col_no, col_mis = st.columns(3)
        with col_si:
            if st.button(
                "🤖 Sí, consultar con el Asistente IA",
                type="primary",
                use_container_width=True,
                key="btn_bienvenida_ia",
            ):
                st.session_state["cliente_bienvenida_respondida"] = True
                st.session_state["cliente_tab_destino"] = "Asistente IA"
                st.rerun()
        with col_no:
            if st.button(
                "📝 No, generar un ticket",
                use_container_width=True,
                key="btn_bienvenida_ticket",
            ):
                st.session_state["cliente_bienvenida_respondida"] = True
                st.session_state["cliente_tab_destino"] = "Nuevo Ticket"
                st.rerun()
        with col_mis:
            if st.button(
                "📋 Ver Mis Tickets",
                use_container_width=True,
                key="btn_bienvenida_mis_tickets",
            ):
                st.session_state["cliente_bienvenida_respondida"] = True
                st.session_state["cliente_tab_destino"] = "Mis Tickets"
                st.rerun()


def render_vista_cliente() -> None:
    st.title("🎫 Portal de Cliente — SPIT")

    if not st.session_state.get("cliente_bienvenida_respondida", False):
        _render_bienvenida_cliente()
        return

    if "cliente_tab_destino" in st.session_state:
        st.session_state["cliente_tab"] = st.session_state.pop("cliente_tab_destino")
    elif "cliente_tab" not in st.session_state:
        st.session_state["cliente_tab"] = "Asistente IA"

    pestana_activa = st.radio(
        "Navegación del portal de cliente",
        options=PESTANAS_CLIENTE,
        horizontal=True,
        key="cliente_tab",
        label_visibility="collapsed",
    )
    st.divider()

    if pestana_activa == "Asistente IA":
        _render_tab_asistente_ia()
    elif pestana_activa == "Nuevo Ticket":
        _render_tab_nuevo_ticket()
    else:
        _render_tab_mis_tickets()


# ---------------------------------------------------------------------------
# Vista Soporte
# ---------------------------------------------------------------------------


def _extraer_confianza_ml(ticket: dict[str, Any]) -> float | None:
    """Extrae la probabilidad (%) asociada a la prioridad sugerida por ML si existe."""
    prioridad = ticket.get("prioridad_sugerida")
    probas = ticket.get("probabilidades_ml")
    if not prioridad or not probas:
        return None
    if isinstance(probas, str):
        try:
            probas = json.loads(probas)
        except Exception:
            return None
    if isinstance(probas, dict) and prioridad in probas:
        try:
            return round(float(probas[prioridad]) * 100, 1)
        except (TypeError, ValueError):
            return None
    return None


def _render_tarjeta_prioridad_ml(ticket: dict[str, Any]) -> None:
    """Destaca visualmente la prioridad sugerida por el modelo ML en los detalles del ticket."""
    prioridad = str(ticket.get("prioridad_sugerida") or "Sin estimación")
    confianza = _extraer_confianza_ml(ticket)

    estilos_prioridad: dict[str, tuple[str, str, str]] = {
        "Crítica": ("rgba(239, 68, 68, 0.16)", "#ef4444", "#dc2626"),
        "Alta": ("rgba(249, 115, 22, 0.16)", "#f97316", "#ea580c"),
        "Media": ("rgba(234, 179, 8, 0.18)", "#eab308", "#ca8a04"),
        "Baja": ("rgba(34, 197, 94, 0.16)", "#22c55e", "#16a34a"),
    }
    bg_color, border_color, text_color = estilos_prioridad.get(
        prioridad, ("rgba(148, 163, 184, 0.15)", "#94a3b8", "#64748b")
    )
    etiqueta = html.escape(_etiqueta_prioridad(prioridad))
    confianza_html = (
        f'<div style="font-size:0.82rem;opacity:0.82;margin-top:0.2rem;">'
        f'Confianza del modelo Random Forest: <strong>{confianza:.1f}%</strong>'
        f'</div>'
        if confianza is not None
        else '<div style="font-size:0.82rem;opacity:0.75;margin-top:0.2rem;">Estimación automática del modelo ML</div>'
    )

    st.markdown(
        f'<div style="background:{bg_color};border:1px solid {border_color};'
        f'border-left:6px solid {border_color};border-radius:10px;padding:0.85rem 1rem;margin-bottom:0.85rem;">'
        f'<div style="font-size:0.75rem;font-weight:700;letter-spacing:0.04em;text-transform:uppercase;opacity:0.8;">'
        f'Prioridad sugerida por Machine Learning</div>'
        f'<div style="font-size:1.35rem;font-weight:800;color:{text_color};margin-top:0.15rem;">{etiqueta}</div>'
        f'{confianza_html}'
        f'</div>',
        unsafe_allow_html=True,
    )


def _calcular_carga_tecnicos(
    tickets: list[dict[str, Any]],
) -> dict[Any, dict[str, Any]]:
    """Calcula qué tickets activos (no resueltos) está atendiendo cada técnico."""
    carga: dict[Any, dict[str, Any]] = {}
    for t in tickets:
        tec_id = t.get("tecnico_id")
        estado = str(t.get("estado") or "Abierto")
        if tec_id is None or estado == "Resuelto":
            continue
        info = carga.setdefault(
            tec_id,
            {"tickets": [], "tiene_critico": False},
        )
        info["tickets"].append(t)
        if _prioridad_efectiva(t) == "Crítica":
            info["tiene_critico"] = True
    return carga


def _render_carga_tecnicos_sombreada(
    tecnicos: list[dict[str, Any]],
    carga_tecnicos: dict[Any, dict[str, Any]],
    tecnico_asignado_actual: Any,
    categoria_ticket: str | None = None,
) -> None:
    """Muestra la carga de técnicos con sombreado amarillo (ocupado) o rojo (en ticket crítico)."""
    if not tecnicos:
        st.info("No hay técnicos registrados para mostrar.")
        return

    st.caption(
        "Leyenda: 🟢 Disponible · 🟡 Sombreado amarillo: atendiendo ticket activo · "
        "🔴 Sombreado rojo: atendiendo ticket crítico."
    )

    # Mostrar primero los técnicos cuya especialidad coincide con la categoría del ticket
    tecnicos_ordenados = sorted(
        tecnicos,
        key=lambda tec: (
            0
            if categoria_ticket
            and str(tec.get("especialidad") or "").strip().lower()
            == str(categoria_ticket).strip().lower()
            else 1,
            str(tec.get("nombre") or ""),
        ),
    )

    tarjetas_html: list[str] = []
    for tec in tecnicos_ordenados:
        tec_id = tec.get("id")
        info = carga_tecnicos.get(tec_id, {"tickets": [], "tiene_critico": False})
        activos: list[dict[str, Any]] = info["tickets"]
        tiene_critico: bool = bool(info["tiene_critico"])

        if tiene_critico:
            clase_card = "spit-tec-card spit-tec-red"
            estado_txt = "🔴 Atendiendo ticket CRÍTICO"
        elif activos:
            clase_card = "spit-tec-card spit-tec-yellow"
            estado_txt = f"🟡 Atendiendo {len(activos)} ticket(s)"
        else:
            clase_card = "spit-tec-card spit-tec-free"
            estado_txt = "🟢 Disponible"

        badge_actual = (
            '<span class="spit-tec-pill">Asignado aquí</span>'
            if tec_id == tecnico_asignado_actual
            else ""
        )
        detalle_ids = (
            ", ".join(
                f"#{t.get('id')} ({_prioridad_efectiva(t)})"
                for t in activos
            )
            if activos
            else "Sin tickets activos"
        )

        tarjetas_html.append(
            f'<div class="{clase_card}">'
            f'<div class="spit-tec-name">{html.escape(_etiqueta_tecnico(tec))}{badge_actual}</div>'
            f'<div class="spit-tec-status">{html.escape(estado_txt)}</div>'
            f'<div class="spit-tec-meta">{html.escape(detalle_ids)}</div>'
            f'</div>'
        )

    grid_html = (
        "<style>"
        ".spit-tec-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(230px,1fr));gap:0.6rem;margin-top:0.35rem;}"
        ".spit-tec-card{border-radius:8px;padding:0.65rem 0.8rem;border:1px solid rgba(148,163,184,0.28);}"
        ".spit-tec-free{background:rgba(34,197,94,0.10);border-left:5px solid #22c55e;}"
        ".spit-tec-yellow{background:rgba(234,179,8,0.22);border-left:5px solid #eab308;}"
        ".spit-tec-red{background:rgba(239,68,68,0.22);border-left:5px solid #ef4444;}"
        ".spit-tec-name{font-weight:700;font-size:0.9rem;display:flex;align-items:center;gap:0.4rem;flex-wrap:wrap;}"
        ".spit-tec-status{font-size:0.82rem;font-weight:600;margin-top:0.2rem;}"
        ".spit-tec-meta{font-size:0.78rem;opacity:0.75;margin-top:0.15rem;}"
        ".spit-tec-pill{font-size:0.68rem;font-weight:700;padding:0.1rem 0.45rem;border-radius:999px;background:rgba(11,116,222,0.18);color:#0b74de;}"
        "</style>"
        f'<div class="spit-tec-grid">{"".join(tarjetas_html)}</div>'
    )
    st.markdown(grid_html, unsafe_allow_html=True)


def _render_tab_gestion_tickets() -> None:
    col_title, col_btn = st.columns([5, 1])
    with col_title:
        st.subheader("Gestión y validación de tickets")
    with col_btn:
        if st.button("Actualizar", key="refresh_soporte", use_container_width=True):
            st.rerun()

    try:
        tickets = db.obtener_tickets()
        tecnicos = db.obtener_tecnicos()
    except Exception as exc:
        st.error(f"Error al cargar datos desde Supabase: {exc}")
        return

    if not tickets:
        st.info("No hay tickets disponibles para gestionar.")
        return

    mapa_tecnicos: dict[Any, str] = {
        tec["id"]: _etiqueta_tecnico(tec) for tec in tecnicos if "id" in tec
    }
    carga_tecnicos = _calcular_carga_tecnicos(tickets)

    filas = [
        {
            "ID": t.get("id"),
            "Fecha": _formatear_fecha(t.get("created_at") or t.get("fecha_creacion") or t.get("fecha")),
            "Cliente": t.get("cliente") or t.get("nombre_cliente") or "—",
            "Empresa": t.get("empresa") or "—",
            "Descripción": t.get("descripcion") or "—",
            "Prioridad Sugerida (ML)": _etiqueta_prioridad(t.get("prioridad_sugerida")),
            "Prioridad Validada": _etiqueta_prioridad(t.get("prioridad_validada")),
            "Técnico Asignado": mapa_tecnicos.get(t.get("tecnico_id"), "Sin asignar"),
            "Estado": t.get("estado") or "Abierto",
        }
        for t in tickets
    ]
    st.dataframe(pd.DataFrame(filas), use_container_width=True, hide_index=True)

    st.divider()
    st.markdown("### Actualizar ticket")

    sel_col1, sel_col2 = st.columns([1, 2])
    with sel_col1:
        estado_filtro = st.selectbox(
            "Filtrar por estado",
            options=["Todos"] + ESTADOS_TICKET,
            index=0,
            key="soporte_filtro_estado",
        )

    tickets_filtrados = (
        tickets
        if estado_filtro == "Todos"
        else [t for t in tickets if (t.get("estado") or "Abierto") == estado_filtro]
    )

    if not tickets_filtrados:
        st.info(f"No hay tickets registrados en el estado '{estado_filtro}'.")
        return

    tickets_por_id = {t["id"]: t for t in tickets_filtrados if "id" in t}
    ticket_ids = list(tickets_por_id.keys())

    with sel_col2:
        ticket_id_sel = st.selectbox(
            "Seleccionar ticket por ID",
            options=ticket_ids,
            format_func=lambda tid: (
                f"Ticket #{tid} — {tickets_por_id[tid].get('cliente', 'Sin cliente')} "
                f"[{tickets_por_id[tid].get('estado', 'Abierto')}]"
            ),
        )

    ticket_sel = tickets_por_id[ticket_id_sel]
    categoria_ticket = str(ticket_sel.get("tipo_incidencia") or "").strip()

    tecnicos_especializados = [
        tec
        for tec in tecnicos
        if "id" in tec
        and str(tec.get("especialidad") or "").strip().lower() == categoria_ticket.lower()
    ]

    with st.expander("Ver detalles del ticket seleccionado", expanded=True):
        _render_tarjeta_prioridad_ml(ticket_sel)

        det_col1, det_col2 = st.columns(2)
        with det_col1:
            st.markdown(f"**Cliente:** {ticket_sel.get('cliente', '—')}")
            st.markdown(f"**Empresa:** {ticket_sel.get('empresa') or '—'}")
            st.markdown(f"**Descripción:** {ticket_sel.get('descripcion', '—')}")
            st.markdown(
                f"**Prioridad validada actual:** "
                f"{_etiqueta_prioridad(ticket_sel.get('prioridad_validada'))}"
            )
            st.markdown(f"**Estado actual:** {ticket_sel.get('estado') or 'Abierto'}")
        with det_col2:
            st.markdown(f"**Tipo:** {ticket_sel.get('tipo_incidencia', '—')}")
            st.markdown(f"**Usuarios afectados:** {ticket_sel.get('usuarios_afectados', '—')}")
            st.markdown(f"**Criticidad sistema:** {ticket_sel.get('criticidad_sistema', '—')}")
            st.markdown(f"**Alcance:** {ticket_sel.get('alcance_incidencia', '—')}")

    with st.expander("Disponibilidad y carga de técnicos", expanded=False):
        solo_especialistas = st.checkbox(
            f"Mostrar solo especialistas en {categoria_ticket or 'esta categoría'}",
            value=True,
            key="chk_solo_especialistas_carga",
        )
        tecnicos_a_mostrar = (
            tecnicos_especializados
            if solo_especialistas and tecnicos_especializados
            else tecnicos
        )
        if solo_especialistas and not tecnicos_especializados and categoria_ticket:
            st.warning(
                f"No se encontraron técnicos con especialidad '{categoria_ticket}'. "
                "Mostrando todos los técnicos."
            )
        _render_carga_tecnicos_sombreada(
            tecnicos=tecnicos_a_mostrar,
            carga_tecnicos=carga_tecnicos,
            tecnico_asignado_actual=ticket_sel.get("tecnico_id"),
            categoria_ticket=categoria_ticket,
        )

    prioridad_actual = (
        ticket_sel.get("prioridad_validada")
        or ticket_sel.get("prioridad_sugerida")
        or "Media"
    )
    idx_prioridad = (
        PRIORIDADES_ORDEN.index(prioridad_actual)
        if prioridad_actual in PRIORIDADES_ORDEN
        else 1
    )

    ids_especializados = [tec["id"] for tec in tecnicos_especializados]
    ids_disponibles_asignacion = (
        ids_especializados if ids_especializados else list(mapa_tecnicos.keys())
    )
    tecnico_actual = ticket_sel.get("tecnico_id")
    if tecnico_actual is not None and tecnico_actual in mapa_tecnicos and tecnico_actual not in ids_disponibles_asignacion:
        ids_disponibles_asignacion = [tecnico_actual] + ids_disponibles_asignacion

    opciones_tecnico: list[Any] = [None] + ids_disponibles_asignacion
    idx_tecnico = (
        opciones_tecnico.index(tecnico_actual)
        if tecnico_actual in opciones_tecnico
        else 0
    )

    def _formato_opcion_tecnico(tid: Any) -> str:
        if tid is None:
            return "Sin asignar"
        base = mapa_tecnicos[tid]
        info = carga_tecnicos.get(tid)
        if info and info["tiene_critico"]:
            return f"🔴 {base} — En ticket crítico ({len(info['tickets'])})"
        if info and info["tickets"]:
            return f"🟡 {base} — Atendiendo {len(info['tickets'])} ticket(s)"
        return f"🟢 {base} — Disponible"

    estado_actual = ticket_sel.get("estado") or "Abierto"
    idx_estado = (
        ESTADOS_TICKET.index(estado_actual)
        if estado_actual in ESTADOS_TICKET
        else 0
    )

    etiqueta_select_tecnico = (
        f"Técnico asignado ({categoria_ticket})"
        if categoria_ticket and ids_especializados
        else "Técnico asignado"
    )

    with st.form(f"form_editar_ticket_{ticket_id_sel}"):
        f_col1, f_col2, f_col3 = st.columns(3)

        with f_col1:
            nueva_prioridad = st.selectbox(
                "Prioridad validada",
                options=PRIORIDADES_ORDEN,
                index=idx_prioridad,
            )

        with f_col2:
            nuevo_tecnico_id = st.selectbox(
                etiqueta_select_tecnico,
                options=opciones_tecnico,
                index=idx_tecnico,
                format_func=_formato_opcion_tecnico,
            )

        with f_col3:
            nuevo_estado = st.selectbox(
                "Estado del ticket",
                options=ESTADOS_TICKET,
                index=idx_estado,
            )

        guardar = st.form_submit_button(
            "Guardar cambios",
            type="primary",
            use_container_width=True,
        )

    if guardar:
        cambios = {
            "prioridad_validada": nueva_prioridad,
            "tecnico_id": nuevo_tecnico_id,
            "estado": nuevo_estado,
        }
        try:
            db.actualizar_ticket(ticket_id_sel, cambios)
            st.success(f"Ticket #{ticket_id_sel} actualizado correctamente.")
            st.rerun()
        except Exception as exc:
            st.error(f"Error al actualizar el ticket #{ticket_id_sel}: {exc}")


def _render_tab_dashboard() -> None:
    col_title, col_btn = st.columns([5, 1])
    with col_title:
        st.subheader("Dashboard de Indicadores SPIT")
    with col_btn:
        if st.button("Actualizar", key="refresh_dashboard", use_container_width=True):
            st.rerun()

    try:
        tickets = db.obtener_tickets()
        consultas = db.obtener_consultas_autoservicio()
    except Exception as exc:
        st.error(f"Error al cargar las métricas desde Supabase: {exc}")
        return

    total_tickets = len(tickets)
    tickets_abiertos = sum(1 for t in tickets if t.get("estado") == "Abierto")
    tickets_criticos = sum(
        1 for t in tickets if _prioridad_efectiva(t) == "Crítica"
    )

    tickets_validados = [
        t
        for t in tickets
        if t.get("prioridad_sugerida") and t.get("prioridad_validada")
    ]
    if tickets_validados:
        coincidencias = sum(
            1
            for t in tickets_validados
            if t.get("prioridad_sugerida") == t.get("prioridad_validada")
        )
        concordancia_pct = (coincidencias / len(tickets_validados)) * 100
        concordancia_str = f"{concordancia_pct:.1f}%"
        concordancia_delta = f"{concordancia_pct - META_CONCORDANCIA_ML:+.1f}% vs meta {META_CONCORDANCIA_ML:.0f}%"
        concordancia_help = f"OE1.2: {coincidencias} de {len(tickets_validados)} tickets validados coinciden con el modelo ML"
    else:
        concordancia_str = "N/A"
        concordancia_delta = None
        concordancia_help = "OE1.2 (Meta ≥ 80%): aún no existen tickets con prioridad validada"

    total_consultas = len(consultas)
    consultas_resueltas = sum(1 for c in consultas if bool(c.get("resuelto")))
    if total_consultas > 0:
        autoservicio_pct = (consultas_resueltas / total_consultas) * 100
        autoservicio_str = f"{autoservicio_pct:.1f}%"
        autoservicio_delta = f"{autoservicio_pct - META_AUTOSERVICIO:+.1f}% vs meta {META_AUTOSERVICIO:.0f}%"
        autoservicio_help = f"OE3.1: {consultas_resueltas} de {total_consultas} consultas resueltas sin crear ticket"
    else:
        autoservicio_str = "N/A"
        autoservicio_delta = None
        autoservicio_help = "OE3.1 (Meta ≥ 30%): aún no hay consultas registradas en el Asistente IA"

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Total de tickets", total_tickets)
    m2.metric("Tickets abiertos", tickets_abiertos)
    m3.metric("Tickets críticos", tickets_criticos)
    m4.metric(
        "Concordancia ML (OE1.2)",
        concordancia_str,
        delta=concordancia_delta,
        help=concordancia_help,
    )
    m5.metric(
        "Autoservicio IA (OE3.1)",
        autoservicio_str,
        delta=autoservicio_delta,
        help=autoservicio_help,
    )

    if not tickets and not consultas:
        st.info("No hay tickets ni consultas registradas todavía para graficar distribuciones.")
        return

    st.divider()
    g_col1, g_col2 = st.columns(2)

    with g_col1:
        st.markdown("#### Tickets por prioridad")
        if tickets:
            conteo_prioridad = {
                p: sum(1 for t in tickets if _prioridad_efectiva(t) == p)
                for p in PRIORIDADES_ORDEN
            }
            df_prio = pd.DataFrame(
                {"Cantidad": list(conteo_prioridad.values())},
                index=list(conteo_prioridad.keys()),
            )
            st.bar_chart(df_prio)
        else:
            st.info("Sin tickets registrados.")

    with g_col2:
        st.markdown("#### Tickets por estado")
        if tickets:
            conteo_estado = {
                e: sum(1 for t in tickets if (t.get("estado") or "Abierto") == e)
                for e in ESTADOS_TICKET
            }
            df_est = pd.DataFrame(
                {"Cantidad": list(conteo_estado.values())},
                index=list(conteo_estado.keys()),
            )
            st.bar_chart(df_est)
        else:
            st.info("Sin tickets registrados.")

    if consultas:
        st.divider()
        st.markdown("#### Desempeño del Asistente IA (Autoservicio)")
        c_col1, c_col2 = st.columns(2)
        with c_col1:
            df_auto = pd.DataFrame(
                {
                    "Consultas": [
                        consultas_resueltas,
                        total_consultas - consultas_resueltas,
                    ]
                },
                index=["Resueltas por IA", "Derivadas a ticket"],
            )
            st.bar_chart(df_auto)
        with c_col2:
            filas_consultas = [
                {
                    "Fecha": _formatear_fecha(c.get("created_at")),
                    "Consulta": c.get("consulta_usuario", "—"),
                    "Guía utilizada": c.get("guia_utilizada") or "Ninguna",
                    "Resultado": "✅ Resuelto" if c.get("resuelto") else "🎫 Ticket",
                }
                for c in consultas[:10]
            ]
            st.dataframe(pd.DataFrame(filas_consultas), use_container_width=True, hide_index=True)


def render_vista_soporte() -> None:
    st.title("🛠️ Panel de Soporte — SPIT")
    tab_gestion, tab_dashboard = st.tabs(["Gestión de Tickets", "Dashboard"])
    with tab_gestion:
        _render_tab_gestion_tickets()
    with tab_dashboard:
        _render_tab_dashboard()


# ---------------------------------------------------------------------------
# Navegación principal
# ---------------------------------------------------------------------------


def main() -> None:
    with st.sidebar:
        st.header("SPIT — TecnoSoporte S.A.C.")
        st.caption("Sistema de Priorización Inteligente de Tickets · Fases 1 y 2")
        vista = st.radio(
            "Seleccionar vista",
            options=["Vista Cliente", "Vista Soporte"],
            index=0,
        )
        st.divider()
        st.caption("ML: Random Forest (`spit_random_forest.joblib`)")
        st.caption(f"IA: RAG TF-IDF + Gemini (`{rag_service.GEMINI_MODEL}`)")

    if vista == "Vista Cliente":
        render_vista_cliente()
    else:
        render_vista_soporte()


if __name__ == "__main__":
    main()
