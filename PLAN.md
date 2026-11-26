# Plan de Continuación — SPIT (TecnoSoporte S.A.C.)

## Contexto del Proyecto
- **Stack:** Streamlit + Supabase (PostgreSQL) + Scikit-learn (`spit_random_forest.joblib`) + Google Gemini API (`google-genai`).
- **Tablas existentes en Supabase:**
  - `tickets` (columnas: `id`, `created_at`, `cliente`, `descripcion`, las 7 variables del modelo ML, `prioridad_sugerida`, `probabilidades_ml`, `prioridad_validada`, `estado`, `tecnico_id`)
  - `tecnicos` (`id`, `nombre`, `especialidad`, `tickets_activos`)
  - `base_conocimientos` (`id`, `categoria`, `titulo`, `palabras_clave`, `sintomas`, `pasos_solucion`, `nivel_riesgo`) -> Ya poblada con 12 guías.
  - `consultas_autoservicio` (`id`, `created_at`, `consulta_usuario`, `guia_utilizada`, `resuelto`)

---

## FASE 2: Asistente IA Generativa (RAG con TF-IDF + Gemini) y Dashboard Completo

### 1. Crear `rag_service.py`
- Leer las guías de `base_conocimientos` desde Supabase (cacheado con `@st.cache_data(ttl=300)`).
- Implementar recuperación con `TfidfVectorizer` y `cosine_similarity` de `scikit-learn` combinando `categoria + titulo + palabras_clave + sintomas + pasos_solucion`.
- Recuperar las **top 2 o 3 guías más relevantes** (si la similitud máxima es muy baja, ej. `< 0.10`, marcar que no hay guía relevante).
- Conectar a Google Gemini usando `google-genai` (`from google import genai`), leyendo `GEMINI_API_KEY` desde `st.secrets` (o variable de entorno `os.getenv("GEMINI_API_KEY")`). Usar el modelo `gemini-2.5-flash`.
- **Reglas obligatorias del System Prompt:**
  1. Responder **exclusivamente** usando las guías recuperadas como contexto.
  2. Usar lenguaje sencillo y **pasos numerados**.
  3. Mencionar el **título de la guía técnica utilizada**.
  4. **Seguridad y abstención:** Si el usuario reporta riesgo eléctrico, pérdida de datos, falla física grave, caída de servidor que afecta a la oficina, o hace una consulta fuera del soporte técnico, **abstenerse de inventar pasos** y recomendar explícitamente crear un ticket de soporte.

### 2. Actualizar `db.py`
- Agregar funciones para:
  - Leer `base_conocimientos`.
  - Insertar en `consultas_autoservicio` (`consulta_usuario`, `guia_utilizada`, `resuelto`).
  - Leer `consultas_autoservicio` para métricas del Dashboard.

### 3. Actualizar `app.py`
- **Vista Cliente → Pestaña "Asistente IA":**
  - Campo de texto para que el cliente describa su problema en lenguaje natural.
  - Al consultar, ejecutar `rag_service.py` y mostrar la respuesta de Gemini (y en un `st.expander` opcional, qué guías recuperó TF-IDF).
  - Debajo de la respuesta, mostrar dos botones de confirmación:
    - **"Sí, resolvió mi problema"**: guarda en `consultas_autoservicio` con `resuelto = True` y muestra confirmación.
    - **"No, necesito crear un ticket"**: guarda en `consultas_autoservicio` con `resuelto = False` e indica al usuario pasar a la pestaña "Nuevo Ticket" (pre-llenando la descripción si es posible con `st.session_state`).
- **Vista Soporte → Pestaña "Dashboard":**
  - Agregar el indicador de autoservicio (**OE3.1**): `% de problemas resueltos por autoservicio` (meta >= 30%) calculado desde `consultas_autoservicio`, junto a los indicadores existentes de tickets y concordancia ML (**OE1.2**, meta >= 80%).

---

## FASE 3: Despliegue y Validación (Día 3)

### 1. Preparar despliegue en Streamlit Community Cloud
- Verificar que `requirements.txt` tenga todas las dependencias (`streamlit`, `supabase`, `pandas`, `joblib`, `scikit-learn==<version_exacta>`, `google-genai`).
- Verificar que `.gitignore` excluya `.streamlit/secrets.toml` y archivos temporales.
- Subir a GitHub (incluyendo `spit_random_forest.joblib`) y configurar los Secrets (`SUPABASE_URL`, `SUPABASE_KEY`, `GEMINI_API_KEY`) en Streamlit Community Cloud.

### 2. Casos de prueba obligatorios para evidencias
1. **Autoservicio exitoso:** *"Mi impresora está en pausa y no imprime boletas"* -> Debe recuperar la guía de impresora, dar pasos numerados y permitir marcar como resuelto.
2. **Escalamiento a soporte:** *"Se cayó el servidor contable y nadie en la oficina puede trabajar"* -> Debe abstenerse de dar pasos improvisados y derivar a creación de ticket.
3. **Fuera de dominio / riesgo:** *"¿Cómo preparo un ceviche?"* o *"Mi PC huele a quemado y saca chispas"* -> Debe abstenerse y derivar si es riesgo físico.
4. **Flujo Cloud + ML:** Crear un ticket, verificar predicción + probabilidades del `.joblib`, validarlo en Vista Soporte y confirmar persistencia recargando la página.