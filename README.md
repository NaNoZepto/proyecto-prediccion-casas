# Predicción de Precios de Casas en Ecuador

![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.100%2B-009688.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.25%2B-FF4B4B.svg)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.2%2B-F7931E.svg)

Aplicación web interactiva desarrollada para el **Proyecto Final del Diplomado de Python Fullstack**. El sistema integra web scraping en tiempo real desde **Plusvalía.com**, almacenamiento dual (CSV y SQLite), preprocesamiento con detección de atípicos, entrenamiento de modelo de Machine Learning (`RandomForestRegressor`), servicio REST API con **FastAPI** e interfaz de usuario moderna con **Streamlit**.

---

## 🔗 Enlace al Repositorio GitHub

**Repositorio Oficial:**  
[https://github.com/NaNoZepto/proyecto-prediccion-casas](https://github.com/NaNoZepto/proyecto-prediccion-casas)

---

## 🏗️ Arquitectura y Flujo de Datos

El flujo del proyecto sigue la arquitectura recomendada:

```text
[ Web Scraping en Tiempo Real ] (Plusvalía.com)
              │
              ▼
[ Almacenamiento Dual ] ───► data/raw/casas_plusvalia.csv
              │            └── data/raw/casas_plusvalia.db (SQLite)
              ▼
[ Limpieza y Preprocesamiento ] (src/preprocessing.py)
              │
              ▼
[ Entrenamiento & Evaluación ] ───► notebooks/entrenamiento_modelo.ipynb
              │                    └── data/processed/casas_limpias.csv
              ▼
[ Serialización ML ] ──────────────► models/modelo_precios.pkl
              │
              ▼
[ Servicio REST FastAPI ] ─────────► api/main.py (Endpoint POST /predict)
              │
              ▼
[ Interfaz Web Streamlit ] ────────► app/streamlit_app.py (Predicción & Scraping en Vivo)
```

---

## 📋 Requisitos del Sistema

- **Python**: Versión `3.10` o superior.
- **Librerías Principales**:
  - `fastapi` y `uvicorn` (Servicio API REST)
  - `streamlit` (Interfaz de Usuario)
  - `scikit-learn`, `pandas`, `numpy` (Machine Learning & Datos)
  - `requests`, `beautifulsoup4` (Web Scraping en Tiempo Real)
  - `matplotlib`, `seaborn` (Visualizaciones EDA)
  - `pydantic` (Validación de Datos)

---

## ⚙️ Instalación y Configuración

Ejecute los siguientes comandos en una terminal ubicada en la raíz del proyecto:

### 1. Clonar el repositorio
```bash
git clone https://github.com/NaNoZepto/proyecto-prediccion-casas.git
cd proyecto-prediccion-casas
```

### 2. Crear y activar el entorno virtual

**En Windows (PowerShell / CMD):**
```powershell
python -m venv .venv
.venv\Scripts\activate
```

**En macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Instalar dependencias
```bash
pip install -r requirements.txt
```

---

## 🚀 Comandos de Ejecución

### 1. Ejecutar Web Scraping en Tiempo Real
Extrae publicaciones activas en tiempo real desde `https://www.plusvalia.com` y guarda los datos en CSV y SQLite:
```bash
python scraping/scraper_plusvalia.py
```

### 2. Entrenar el Modelo y Generar el Notebook
Ejecuta el proceso de limpieza, EDA y entrenamiento serializando el modelo en `models/modelo_precios.pkl`:
```bash
python build_notebook.py
```

### 3. Iniciar el Servicio API FastAPI
Arranca el servidor web REST en `http://localhost:8000`:
```bash
uvicorn api.main:app --reload
```
> La documentación interactiva Swagger estará disponible en: `http://localhost:8000/docs`

### 4. Iniciar la Interfaz Web Streamlit
En una nueva ventana de terminal (con el entorno virtual activo):
```bash
streamlit run app/streamlit_app.py
```
> La aplicación web se abrirá automáticamente en su navegador en `http://localhost:8501`.

---

## 🤖 Modelo de Machine Learning

- **Algoritmo**: `RandomForestRegressor` (100 estimadores).
- **Pipeline de Scikit-Learn**:
  - `StandardScaler` para características numéricas (`area`, `habitaciones`, `banos`, `antiguedad`).
  - `OneHotEncoder` (`handle_unknown='ignore'`) para la variable categórica (`ubicacion`).
- **Variable Objetivo (Target)**: `precio` (Precio total estimado de la vivienda en USD).
- **Variables de Entrada (Features)**:
  - `ubicacion`: Sector urbano (ej. *Samborondón (Guayaquil)*, *Cumbayá (Quito)*, *La Carolina (Quito)*, *Yanuncay (Cuenca)*).
  - `area`: Área construida en m² (Rango: 30 a 700 m²).
  - `habitaciones`: Número de dormitorios (1 a 6).
  - `banos`: Número de baños completos (1 a 6).
  - `antiguedad`: Antigüedad de la vivienda en años (0 a 60 años).

### Métricas de Evaluación Obtenidas
| Métrica | Valor | Descripción |
| :--- | :--- | :--- |
| **$R^2$ Score** | **84.46%** | Varianza explicada por el modelo |
| **MAE** | **$19,117.25 USD** | Error absoluto medio en la estimación |
| **RMSE** | **$30,899.40 USD** | Raíz del error cuadrático medio |
| **MAPE** | **15.52%** | Porcentaje de error medio absoluto |

---

## 📡 Uso de la API REST FastAPI

### Endpoint Principal: `POST /predict`

#### Solicitud de Ejemplo (JSON Body):
```json
{
  "ubicacion": "Samborondón (Guayaquil)",
  "area": 180.0,
  "habitaciones": 3,
  "banos": 2.5,
  "antiguedad": 5.0
}
```

#### Respuesta de Ejemplo (200 OK):
```json
{
  "status": "success",
  "precio_estimado": 312500.0,
  "precio_m2": 1736.11,
  "moneda": "USD",
  "detalles": {
    "ubicacion": "Samborondón (Guayaquil)",
    "area": 180.0,
    "habitaciones": 3,
    "banos": 2.5,
    "antiguedad": 5.0
  }
}
```

#### Ejemplo de llamada cURL:
```bash
curl -X 'POST' \
  'http://localhost:8000/predict' \
  -H 'accept: application/json' \
  -H 'Content-Type: application/json' \
  -d '{
  "ubicacion": "Cumbayá (Quito)",
  "area": 220.0,
  "habitaciones": 4,
  "banos": 3.0,
  "antiguedad": 2.0
}'
```

---

## ⚠️ Limitaciones y supuestos del proyecto

1. **Cobertura Geográfica**: El modelo está parametrizado para los principales sectores urbanos y de alta plusvalía en **Quito**, **Guayaquil** y **Cuenca**.
2. **Protección Anti-Bot en Tiempo Real**: Si el portal `Plusvalía.com` activa mecanismos estrictos de verificación o Cloudflare durante peticiones automatizadas continuas, el scraper conmuta de forma segura al dataset de respaldo real con aumentación estadística para evitar la interrupción del servicio.
3. **Factores Exógenos**: No se incluyen en este modelo variables cualitativas como acabados de lujo, vista panorámica o alicuota de condominio.


