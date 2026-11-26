"""Módulo de acceso a datos para SPIT usando Supabase."""

from __future__ import annotations

from typing import Any

import streamlit as st
from supabase import Client, create_client

TABLA_TICKETS = "tickets"
TABLA_TECNICOS = "tecnicos"
TABLA_BASE_CONOCIMIENTOS = "base_conocimientos"
TABLA_CONSULTAS_AUTOSERVICIO = "consultas_autoservicio"


@st.cache_resource
def get_supabase_client() -> Client:
    """Inicializa y cachea el cliente de Supabase con las credenciales de Streamlit."""
    url = st.secrets["SUPABASE_URL"]
    key = st.secrets["SUPABASE_KEY"]
    return create_client(url, key)


# ---------------------------------------------------------------------------
# CRUD: Tabla `tickets`
# ---------------------------------------------------------------------------


def obtener_tickets(orden_desc: bool = True) -> list[dict[str, Any]]:
    """Obtiene todos los tickets registrados en Supabase."""
    client = get_supabase_client()
    response = (
        client.table(TABLA_TICKETS)
        .select("*")
        .order("id", desc=orden_desc)
        .execute()
    )
    return response.data or []


def obtener_ticket_por_id(ticket_id: int) -> dict[str, Any] | None:
    """Obtiene un ticket específico por su ID."""
    client = get_supabase_client()
    response = (
        client.table(TABLA_TICKETS)
        .select("*")
        .eq("id", ticket_id)
        .limit(1)
        .execute()
    )
    return response.data[0] if response.data else None


def crear_ticket(ticket_data: dict[str, Any]) -> dict[str, Any]:
    """Inserta un nuevo ticket en Supabase y devuelve el registro creado."""
    client = get_supabase_client()
    response = client.table(TABLA_TICKETS).insert(ticket_data).execute()
    if not response.data:
        raise RuntimeError("Supabase no devolvió el ticket recién insertado.")
    return response.data[0]


def actualizar_ticket(ticket_id: int, cambios: dict[str, Any]) -> dict[str, Any]:
    """Actualiza campos de un ticket existente (prioridad_validada, tecnico_id, estado, etc.)."""
    client = get_supabase_client()
    response = (
        client.table(TABLA_TICKETS)
        .update(cambios)
        .eq("id", ticket_id)
        .execute()
    )
    if not response.data:
        raise RuntimeError(f"No se encontró o no se pudo actualizar el ticket #{ticket_id}.")
    return response.data[0]


def eliminar_ticket(ticket_id: int) -> bool:
    """Elimina un ticket por su ID. Devuelve True si se eliminó algún registro."""
    client = get_supabase_client()
    response = (
        client.table(TABLA_TICKETS)
        .delete()
        .eq("id", ticket_id)
        .execute()
    )
    return bool(response.data)


# ---------------------------------------------------------------------------
# CRUD: Tabla `tecnicos`
# ---------------------------------------------------------------------------


def obtener_tecnicos() -> list[dict[str, Any]]:
    """Obtiene la lista de técnicos registrados en Supabase."""
    client = get_supabase_client()
    response = (
        client.table(TABLA_TECNICOS)
        .select("*")
        .order("id", desc=False)
        .execute()
    )
    return response.data or []


def obtener_tecnico_por_id(tecnico_id: int) -> dict[str, Any] | None:
    """Obtiene un técnico específico por su ID."""
    client = get_supabase_client()
    response = (
        client.table(TABLA_TECNICOS)
        .select("*")
        .eq("id", tecnico_id)
        .limit(1)
        .execute()
    )
    return response.data[0] if response.data else None


def crear_tecnico(tecnico_data: dict[str, Any]) -> dict[str, Any]:
    """Inserta un nuevo técnico en Supabase y devuelve el registro creado."""
    client = get_supabase_client()
    response = client.table(TABLA_TECNICOS).insert(tecnico_data).execute()
    if not response.data:
        raise RuntimeError("Supabase no devolvió el técnico recién insertado.")
    return response.data[0]


def actualizar_tecnico(tecnico_id: int, cambios: dict[str, Any]) -> dict[str, Any]:
    """Actualiza los datos de un técnico existente."""
    client = get_supabase_client()
    response = (
        client.table(TABLA_TECNICOS)
        .update(cambios)
        .eq("id", tecnico_id)
        .execute()
    )
    if not response.data:
        raise RuntimeError(f"No se encontró o no se pudo actualizar el técnico #{tecnico_id}.")
    return response.data[0]


def eliminar_tecnico(tecnico_id: int) -> bool:
    """Elimina un técnico por su ID. Devuelve True si se eliminó algún registro."""
    client = get_supabase_client()
    response = (
        client.table(TABLA_TECNICOS)
        .delete()
        .eq("id", tecnico_id)
        .execute()
    )
    return bool(response.data)


# ---------------------------------------------------------------------------
# Lectura: Tabla `base_conocimientos`
# ---------------------------------------------------------------------------


def obtener_base_conocimientos() -> list[dict[str, Any]]:
    """Obtiene todas las guías técnicas de la base de conocimientos."""
    client = get_supabase_client()
    response = (
        client.table(TABLA_BASE_CONOCIMIENTOS)
        .select("*")
        .order("id", desc=False)
        .execute()
    )
    return response.data or []


# ---------------------------------------------------------------------------
# Lectura / Inserción: Tabla `consultas_autoservicio`
# ---------------------------------------------------------------------------


def registrar_consulta_autoservicio(
    consulta_usuario: str,
    guia_utilizada: str | None,
    resuelto: bool,
) -> dict[str, Any]:
    """Registra una interacción del cliente con el Asistente IA."""
    client = get_supabase_client()
    payload = {
        "consulta_usuario": consulta_usuario,
        "guia_utilizada": guia_utilizada or "Ninguna",
        "resuelto": bool(resuelto),
    }
    response = (
        client.table(TABLA_CONSULTAS_AUTOSERVICIO)
        .insert(payload)
        .execute()
    )
    if not response.data:
        raise RuntimeError(
            "Supabase no devolvió el registro de consulta de autoservicio insertado."
        )
    return response.data[0]


def obtener_consultas_autoservicio(orden_desc: bool = True) -> list[dict[str, Any]]:
    """Obtiene el historial de consultas de autoservicio para métricas del Dashboard."""
    client = get_supabase_client()
    response = (
        client.table(TABLA_CONSULTAS_AUTOSERVICIO)
        .select("*")
        .order("id", desc=orden_desc)
        .execute()
    )
    return response.data or []
