# 🎫 SPIT — Sistema de Priorización Inteligente de Tickets

Aplicación web desarrollada para **TecnoSoporte S.A.C.** que combina **Machine Learning (Random Forest)**, **IA Generativa con RAG (TF-IDF + Google Gemini)** y **Supabase (PostgreSQL)** para automatizar la priorización de incidencias, promover el autoservicio técnico y brindar trazabilidad completa al cliente y al equipo de soporte.

---

## ✨ Funcionalidades principales

### 👤 Portal de Cliente (`Vista Cliente`)
- **Bienvenida guiada:** al ingresar, pregunta si el usuario desea consultar primero con el Asistente IA antes de generar un ticket.
- **Asistente IA de Autoservicio (RAG):**
  - Solicita identificación previa (**Nombre del cliente** y **Empresa**).
  - Recupera las guías más relevantes de `base_conocimientos` usando **TF-IDF + similitud coseno**.
  - Genera respuestas paso a paso con **Google Gemini** (`gemini-3.8-flash`, con reintentos automáticos y respaldo de modelos Flash ante picos `503`), citando la guía oficial y absteniéndose ante riesgos físicos/eléctricos, caídas masivas o consultas fuera de dominio.
  - Registra la confirmación del cliente en `consultas_autoservicio` (*Resuelto* vs *Derivar a ticket*). Si se requiere ticket, redirige automáticamente a **Nuevo Ticket** prellenando nombre, empresa y descripción.
- **Nuevo Ticket con Priorización Inteligente (ML):**
  - Evalúa 7 variables de la incidencia mediante el pipeline entrenado (`spit_random_forest.joblib`).
  - Guarda el ticket en Supabase junto con `prioridad_sugerida` y `probabilidades_ml` (JSON).
  - Muestra la prioridad recomendada, gráfico de barras de probabilidades y botón directo **Ir a Mis Tickets**.
- **Mis Tickets con seguimiento visual:**
  - Tabla interactiva con registro en hora local (**UTC-5**).
  - Al seleccionar cualquier ticket se despliega una **línea de tiempo horizontal** (`Abierto` → `En proceso` → `Resuelto`) con prioridad, técnico asignado y fecha/hora de registro.

### 🛠️ Panel de Soporte (`Vista Soporte`)
- **Gestión de Tickets:**
  - Filtro por estado (`Todos`, `Abierto`, `En proceso`, `Resuelto`) y selección por ID.
  - Detalle del ticket con tarjeta visual destacada de la **prioridad sugerida por ML** y su nivel de confianza.
  - Sección colapsable de **Disponibilidad y carga de técnicos** con sombreado:
    - 🟢 Disponible
    - 🟡 Sombreado amarillo: atendiendo ticket activo
    - 🔴 Sombreado rojo: atendiendo ticket crítico
  - Asignación de técnico filtrada automáticamente según la especialidad correspondiente al `tipo_incidencia` del ticket, validación de `prioridad_validada` y actualización de `estado`.
- **Dashboard de Indicadores:**
  - Métricas de operación: Total de tickets, Tickets abiertos y Tickets críticos.
  - **OE1.2 — Concordancia ML vs Validada** (meta `≥ 80%`).
  - **OE3.1 — Resolución por Autoservicio IA** (meta `≥ 30%`).
  - Gráficos de distribución por prioridad, estado y desempeño del Asistente IA.

---

## 🧱 Stack tecnológico

- **Frontend / App:** [Streamlit](https://streamlit.io/)
- **Base de datos:** [Supabase](https://supabase.com/) (PostgreSQL)
- **Machine Learning:** `scikit-learn==1.9.1`, `joblib`, `pandas` (`spit_random_forest.joblib` + `TfidfVectorizer`)
- **IA Generativa:** Google Gemini API (`google-genai`)

---

## 📁 Estructura del proyecto

```text
spit-app/
├── app.py                     # Interfaz Streamlit (Vista Cliente y Vista Soporte)
├── db.py                      # Conexión y operaciones CRUD con Supabase
├── ml_service.py              # Carga del modelo Random Forest y predicción de prioridad
├── rag_service.py             # Recuperación TF-IDF + generación con Gemini (RAG)
├── spit_random_forest.joblib  # Pipeline entrenado (ColumnTransformer + RandomForest)
├── requirements.txt           # Dependencias de Python
├── .gitignore                 # Excluye secretos (.streamlit/secrets.toml) y temporales
└── .streamlit/
    └── secrets.toml           # Credenciales locales (NO versionado en Git)
```

---

## 🗄️ Tablas requeridas en Supabase

- `tickets`: `id`, `created_at`, `cliente`, `empresa`, `descripcion`, `tipo_incidencia`, `usuarios_afectados`, `criticidad_sistema`, `alcance_incidencia`, `solucion_alternativa`, `recurrencia`, `proceso_esencial_afectado`, `prioridad_sugerida`, `probabilidades_ml`, `prioridad_validada`, `estado`, `tecnico_id`.
- `tecnicos`: `id`, `nombre`, `especialidad`, `tickets_activos`.
- `base_conocimientos`: `id`, `categoria`, `titulo`, `palabras_clave`, `sintomas`, `pasos_solucion`, `nivel_riesgo`.
- `consultas_autoservicio`: `id`, `created_at`, `consulta_usuario`, `guia_utilizada`, `resuelto`.

---

## 🚀 Ejecución en local

1. **Clonar el repositorio e instalar dependencias:**
   ```bash
   git clone https://github.com/danielmillishu/spit-app.git
   cd spit-app
   pip install -r requirements.txt
   ```

2. **Configurar credenciales locales:**
   Crea el archivo `.streamlit/secrets.toml` con tus claves:
   ```toml
   SUPABASE_URL = "https://tu-proyecto.supabase.co"
   SUPABASE_KEY = "tu_supabase_anon_key"
   GEMINI_API_KEY = "tu_gemini_api_key"
   ```
   *(Opcional: puedes definir `GEMINI_MODEL = "gemini-3.8-flash"` para sobreescribir el modelo por defecto.)*

3. **Iniciar la aplicación:**
   ```bash
   streamlit run app.py
   ```

---

## ☁️ Despliegue en Streamlit Community Cloud

1. Conecta el repositorio en [share.streamlit.io](https://share.streamlit.io) apuntando a la rama `main` y archivo principal `app.py`.
2. En **Advanced settings**, selecciona **Python 3.12** o **3.13** y configura las mismas claves (`SUPABASE_URL`, `SUPABASE_KEY`, `GEMINI_API_KEY`) en la sección **Secrets**.
3. Cada `git push` a la rama `main` redespliega automáticamente la aplicación.
