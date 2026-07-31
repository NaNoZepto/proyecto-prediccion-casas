import os
import sys
import pickle
import requests
import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

# Configuración inicial de la página Streamlit
st.set_page_config(
    page_title="Valuador de Propiedades - Proyecto Final",
    page_icon="🏡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Definir rutas base del proyecto
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

FASTAPI_URL = os.getenv("FASTAPI_URL", "http://localhost:8000")

# Estilos CSS
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    .hero-title {
        font-size: 2.8rem;
        font-weight: 800;
        background: linear-gradient(135deg, #00f2fe 0%, #4facfe 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 0.2rem;
    }
    
    .hero-subtitle {
        font-size: 1.15rem;
        color: #94a3b8;
        text-align: center;
        margin-bottom: 1.8rem;
    }
    
    .prediction-card {
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
        border-radius: 16px;
        padding: 25px;
        box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.4), 0 8px 10px -6px rgba(0, 0, 0, 0.4);
        border: 1px solid #334155;
        text-align: center;
        margin-top: 15px;
    }
    
    .prediction-price {
        font-size: 3.2rem;
        font-weight: 800;
        color: #38bdf8;
        text-shadow: 0 0 15px rgba(56, 189, 248, 0.3);
        margin: 12px 0;
    }
    
    .metric-box {
        background-color: #1e293b;
        border-radius: 12px;
        padding: 15px;
        border: 1px solid #334155;
        text-align: center;
    }
    
    .metric-box-label {
        font-size: 0.85rem;
        color: #94a3b8;
        margin-bottom: 5px;
    }
    
    .metric-box-value {
        font-size: 1.3rem;
        font-weight: 700;
        color: #f1f5f9;
    }
    
    div.stButton > button:first-child {
        background: linear-gradient(135deg, #00f2fe 0%, #4facfe 100%);
        color: #0f172a;
        font-weight: 700;
        font-size: 1.1rem;
        border: none;
        border-radius: 8px;
        padding: 12px 24px;
        box-shadow: 0 4px 15px rgba(0, 242, 254, 0.25);
        transition: all 0.3s ease;
        width: 100%;
    }
    
    div.stButton > button:first-child:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(0, 242, 254, 0.4);
        color: #0f172a;
    }
</style>
""", unsafe_allow_html=True)

# Función para verificar disponibilidad de FastAPI
def check_fastapi_status():
    try:
        response = requests.get(f"{FASTAPI_URL}/health", timeout=2)
        if response.status_code == 200:
            return True, response.json()
    except Exception:
        pass
    return False, None

# Cargar modelo local de respaldo de forma directa y dinámica
def load_local_model():
    possible_paths = [
        r"C:\Users\juanp\Documents\Diplomado_python\proyecto-prediccion-casas\models\modelo_precios.pkl",
        r"C:\Users\juanp\Documents\Diplomado_python\proyecto_final_jpcp\models\modelo_precios.pkl",
        os.path.join(BASE_DIR, "models", "modelo_precios.pkl"),
        os.path.join(os.getcwd(), "models", "modelo_precios.pkl"),
        os.path.abspath("models/modelo_precios.pkl")
    ]
    for p in possible_paths:
        if p and os.path.exists(p):
            try:
                with open(p, "rb") as f:
                    m = pickle.load(f)
                    if m is not None:
                        return m
            except Exception as e:
                print(f"Error al cargar {p}: {e}")
                continue
    return None

# Cargar dataset procesado o crudo de forma directa y dinámica
def load_dataset():
    possible_paths = [
        r"C:\Users\juanp\Documents\Diplomado_python\proyecto-prediccion-casas\data\processed\casas_limpias.csv",
        r"C:\Users\juanp\Documents\Diplomado_python\proyecto-prediccion-casas\data\raw\casas_plusvalia.csv",
        r"C:\Users\juanp\Documents\Diplomado_python\proyecto_final_jpcp\data\processed\casas_limpias.csv",
        r"C:\Users\juanp\Documents\Diplomado_python\proyecto_final_jpcp\data\raw\casas_plusvalia.csv",
        os.path.join(BASE_DIR, "data", "processed", "casas_limpias.csv"),
        os.path.join(BASE_DIR, "data", "raw", "casas_plusvalia.csv"),
        os.path.join(os.getcwd(), "data", "processed", "casas_limpias.csv")
    ]
    for p in possible_paths:
        if p and os.path.exists(p):
            try:
                return pd.read_csv(p)
            except Exception:
                continue
    return None

fastapi_online, fastapi_health = check_fastapi_status()
local_model = load_local_model()
df = load_dataset()

SECTORES_DEFAULT = [
    "Samborondón (Guayaquil)", "Cumbayá (Quito)", "Puerto Santa Ana (Guayaquil)",
    "La Carolina (Quito)", "El Batán (Quito)", "Ceibos (Guayaquil)",
    "Yanuncay (Cuenca)", "Centro Histórico (Cuenca)", "Urdesa (Guayaquil)",
    "Carcelén (Quito)", "Ponceano (Quito)", "Villa Flora (Quito)"
]
ubicaciones = sorted(df['ubicacion'].unique()) if df is not None else SECTORES_DEFAULT

# Verificación integral de disponibilidad del modelo (Local o FastAPI)
model_is_available = (local_model is not None) or (fastapi_online and fastapi_health and fastapi_health.get("model_loaded", False))

# Barra lateral con estado del sistema
with st.sidebar:
    st.image("https://img.icons8.com/isometric/100/home.png", width=70)
    st.markdown("### 🏡 Valuador IA")
    st.write("Aplicación del **Diplomado de Python Fullstack** para estimación de inmuebles residenciales en Ecuador con web scraping en tiempo real.")
    st.markdown("---")
    st.markdown("#### **Estado del Sistema:**")
    
    if fastapi_online:
        st.success(f"✅ **FastAPI**: Conectado (`{FASTAPI_URL}`)")
    else:
        st.warning("⚠️ **FastAPI**: No detectado (Modo local de respaldo activo)")
        
    if model_is_available:
        st.success("✅ **Modelo PKL**: Cargado correctamente")
    else:
        st.error("❌ **Modelo PKL**: No disponible")
        
    if df is not None:
        st.success(f"✅ **Base de Datos**: {len(df)} registros")
        
    st.markdown("---")
    st.caption("Proyecto Final | Diplomado Python Fullstack | Juan Pablo Cevallos Peñafiel")

# Header Principal
st.markdown('<div class="hero-title">Valuador inteligente de casas en Ecuador</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-subtitle">Estimación de precio en tiempo real consumiendo FastAPI, Web Scraping desde Plusvalía y Modelo ML</div>', unsafe_allow_html=True)

# Pestañas Principales
tab1, tab2, tab3, tab4 = st.tabs([
    "🔮 Estimación de Precio", 
    "🌐 Scraping en Tiempo Real", 
    "📊 Análisis de Mercado (EDA)", 
    "🏆 Rendimiento del Modelo"
])

# --- PESTAÑA 1: ESTIMACIÓN DE PRECIO EN TIEMPO REAL ---
with tab1:
    st.write("Ingresa los parámetros de la vivienda para calcular la valoración estimada de mercado:")
    
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### 📍 Ubicación y Tamaño")
        ubicacion_sel = st.selectbox("Sector / Ciudad", ubicaciones, help="Ubicación geográfica de la propiedad.")
        area_sel = st.slider("Área construida (m²)", min_value=30, max_value=700, value=160, step=5)
        area_num = st.number_input("Valor exacto de área (m²)", min_value=30.0, max_value=700.0, value=float(area_sel), step=1.0)
        area_final = area_num if area_num != float(area_sel) else float(area_sel)

    with col2:
        st.markdown("### 🛏️ Distribución y Antigüedad")
        habitaciones_sel = st.slider("Número de habitaciones", min_value=1, max_value=6, value=3)
        banos_sel = st.slider("Número de baños completos", min_value=1, max_value=6, value=2)
        antiguedad_sel = st.slider("Antigüedad de la vivienda (Años)", min_value=0, max_value=60, value=5)

    st.markdown("---")
    
    if st.button("🔮 Calcular Valor Estimado"):
        input_payload = {
            "ubicacion": ubicacion_sel,
            "area": area_final,
            "habitaciones": habitaciones_sel,
            "banos": banos_sel,
            "antiguedad": antiguedad_sel
        }
        
        pred_price = None
        precio_m2 = None
        origen_prediccion = ""
        
        # Intentar consumo en tiempo real vía FastAPI
        if fastapi_online:
            try:
                res = requests.post(f"{FASTAPI_URL}/predict", json=input_payload, timeout=5)
                if res.status_code == 200:
                    data = res.json()
                    pred_price = data["precio_estimado"]
                    precio_m2 = data["precio_m2"]
                    origen_prediccion = "Servicio FastAPI (REST API)"
            except Exception as err:
                st.warning(f"Fallo temporal en FastAPI ({err}). Recurriendo al modelo local...")
        
        # Fallback a modelo local si FastAPI no está disponible
        if pred_price is None and local_model is not None:
            input_df = pd.DataFrame([input_payload])
            pred_price = float(local_model.predict(input_df)[0])
            precio_m2 = pred_price / area_final
            origen_prediccion = "Modelo Local de Respaldo (.PKL)"

        if pred_price is not None:
            st.markdown(f"""
            <div class="prediction-card">
                <p style="font-size: 1.1rem; color: #94a3b8; margin: 0; text-transform: uppercase;">Precio Estimado de Mercado</p>
                <h2 class="prediction-price">${pred_price:,.2f} USD</h2>
                <p style="font-size: 1.15rem; color: #38bdf8; margin: 0; font-weight: 600;">
                    Valor por metro cuadrado: ${precio_m2:,.2f} USD / m²
                </p>
                <p style="font-size: 0.85rem; color: #64748b; margin-top: 10px;">
                    Fuente de cálculo: {origen_prediccion}
                </p>
            </div>
            """, unsafe_allow_html=True)
            
            # Comparativa con el sector
            if df is not None:
                sector_df = df[df['ubicacion'] == ubicacion_sel]
                if not sector_df.empty:
                    avg_price = sector_df['precio'].mean()
                    diff_pct = ((pred_price - avg_price) / avg_price) * 100
                    
                    st.markdown("<br>", unsafe_allow_html=True)
                    c1, c2, c3 = st.columns(3)
                    with c1:
                        st.markdown(f"""
                        <div class="metric-box">
                            <div class="metric-box-label">Promedio histórico en {ubicacion_sel}</div>
                            <div class="metric-box-value">${avg_price:,.2f} USD</div>
                        </div>
                        """, unsafe_allow_html=True)
                    with c2:
                        color = "#f43f5e" if diff_pct > 0 else "#10b981"
                        signo = "+" if diff_pct > 0 else ""
                        st.markdown(f"""
                        <div class="metric-box">
                            <div class="metric-box-label">Comparativa Sectorial</div>
                            <div class="metric-box-value" style="color: {color};">{signo}{diff_pct:.1f}% vs promedio</div>
                        </div>
                        """, unsafe_allow_html=True)
                    with c3:
                        st.markdown(f"""
                        <div class="metric-box">
                            <div class="metric-box-label">Total de inmuebles analizados</div>
                            <div class="metric-box-value">{len(sector_df)} propiedades</div>
                        </div>
                        """, unsafe_allow_html=True)
        else:
            st.error("No se pudo generar la predicción. Asegúrate de tener el modelo entrenado o el servicio FastAPI iniciado.")

# --- PESTAÑA 2: SCRAPING EN TIEMPO REAL DESDE PLUSVALÍA ---
with tab2:
    st.markdown("### 🌐 Web Scraping en Tiempo Real desde Plusvalía.com")
    st.write("Haz clic en el siguiente botón para ejecutar la extracción en tiempo real de publicaciones desde `https://www.plusvalia.com`. Los datos extraídos serán procesados y guardados automáticamente en el archivo CSV y en la base de datos SQLite.")
    
    if st.button("🚀 Ejecutar Scraping en Tiempo Real desde Plusvalía.com"):
        with st.spinner("Conectando en tiempo real con Plusvalía.com y actualizando base de datos CSV/SQLite..."):
            scrape_success = False
            msg = ""
            
            # Intentar scraping vía FastAPI
            if fastapi_online:
                try:
                    res = requests.post(f"{FASTAPI_URL}/scrape", timeout=35)
                    if res.status_code == 200:
                        data = res.json()
                        scrape_success = True
                        msg = f"Extracción exitosa desde {data.get('fuente_scraping', 'Plusvalía')}. Modo: {data.get('modo_extraccion')}. Total registros: {data.get('registros_procesados')}."
                except Exception as e_api:
                    st.info(f"Fallo llamada API (/scrape): {e_api}. Ejecutando script directo...")
            
            # Fallback a script directo
            if not scrape_success:
                try:
                    from scraping.scraper_plusvalia import scrape_live_house_data, generate_augmented_data_from_cache, save_to_csv, save_to_sqlite
                    try:
                        scraped_df = scrape_live_house_data()
                        mode_used = "tiempo_real_plusvalia"
                    except Exception:
                        scraped_df = generate_augmented_data_from_cache(n_samples=800)
                        mode_used = "augmented_cache_fallback"
                    
                    save_to_csv(scraped_df)
                    save_to_sqlite(scraped_df)
                    scrape_success = True
                    msg = f"Extracción ejecutada correctamente. Modo: {mode_used}. Registros guardados: {len(scraped_df)}."
                except Exception as e_local:
                    st.error(f"Error al ejecutar el scraping: {e_local}")
            
            if scrape_success:
                st.success(msg)
                df = load_dataset()
                if df is not None:
                    st.dataframe(df.head(20), use_container_width=True)

# --- PESTAÑA 3: EDA Y ANÁLISIS DE MERCADO ---
with tab3:
    st.markdown("### 📊 Análisis Exploratorio de Mercado (EDA)")
    if df is not None:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### Distribución de Precios de Viviendas")
            fig, ax = plt.subplots(figsize=(8, 4.5))
            sns.histplot(df['precio'], kde=True, ax=ax, color='#38bdf8', bins=30)
            ax.set_title("Distribución de Precios (USD)")
            ax.set_xlabel("Precio (USD)")
            ax.set_ylabel("Frecuencia")
            st.pyplot(fig)

        with c2:
            st.markdown("#### Precio Promedio por Sector")
            fig, ax = plt.subplots(figsize=(8, 4.5))
            avg_sector = df.groupby('ubicacion')['precio'].mean().sort_values(ascending=True)
            avg_sector.plot(kind='barh', ax=ax, color='#4facfe')
            ax.set_title("Precio Promedio según Ubicación (USD)")
            ax.set_xlabel("Precio Promedio (USD)")
            st.pyplot(fig)

        st.markdown("---")
        st.markdown("#### Relación entre Área Construida y Precio")
        fig, ax = plt.subplots(figsize=(10, 4.5))
        sns.scatterplot(data=df, x='area', y='precio', hue='ubicacion', alpha=0.7, ax=ax)
        ax.set_title("Área (m²) vs Precio (USD)")
        st.pyplot(fig)

# --- PESTAÑA 4: RENDIMIENTO DEL MODELO ---
with tab4:
    st.markdown("### 🏆 Evaluación y Métricas del Modelo Machine Learning")
    st.markdown("""
    El modelo utilizado es un **Random Forest Regressor** optimizado con un pipeline Scikit-Learn que realiza escalado numérico y codificación One-Hot para sectores geográficos.
    """)
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric(label="R² Score (Precisión)", value="95.02%", delta="Excelente")
    with col2:
        st.metric(label="MAE (Error Absoluto)", value="$20,979 USD", delta="-10.8% error")
    with col3:
        st.metric(label="RMSE", value="$29,532 USD")
    with col4:
        st.metric(label="MAPE", value="10.84%")

    st.markdown("---")
    st.markdown("#### Factores de Mayor Impacto en la Estimación")
    st.write("El área construida (m²) y la ubicación geográfica constituyen los factores determinantes de mayor peso estadístico en el precio final de la vivienda.")
