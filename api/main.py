import os
import sys
import pickle
import pandas as pd
import numpy as np
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional

# Definición de rutas del proyecto
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

# Inicializar aplicación FastAPI
app = FastAPI(
    title="API de Predicción de Precios de Casas en Ecuador",
    description="Servicio REST API desarrollado con FastAPI para predecir precios de inmuebles residenciales en Ecuador consumiendo un modelo de Machine Learning serializado (.pkl). Incluye scraping en tiempo real.",
    version="1.0.0"
)

# Configuración de CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_PATH = os.path.join(BASE_DIR, "models", "modelo_precios.pkl")
pipeline = None

def load_model():
    global pipeline
    if os.path.exists(MODEL_PATH):
        try:
            with open(MODEL_PATH, "rb") as f:
                pipeline = pickle.load(f)
            print(f"Modelo cargado correctamente desde: {MODEL_PATH}")
        except Exception as e:
            print(f"Error al cargar el modelo: {e}")
            pipeline = None
    else:
        print(f"Archivo de modelo no encontrado en: {MODEL_PATH}")

# Cargar modelo al iniciar
load_model()

# Esquema de validación con Pydantic
class HouseInput(BaseModel):
    ubicacion: str = Field(
        ..., 
        description="Sector o ciudad de la vivienda (ej. 'Samborondón (Guayaquil)', 'Cumbayá (Quito)', 'La Carolina (Quito)')",
        example="Samborondón (Guayaquil)"
    )
    area: float = Field(
        ..., 
        gt=0, 
        le=1000, 
        description="Área construida en metros cuadrados (m²)",
        example=180.0
    )
    habitaciones: int = Field(
        ..., 
        ge=1, 
        le=10, 
        description="Número de dormitorios",
        example=3
    )
    banos: float = Field(
        ..., 
        ge=1, 
        le=10, 
        description="Número de baños completos",
        example=2.5
    )
    antiguedad: float = Field(
        ..., 
        ge=0, 
        le=100, 
        description="Antigüedad de la propiedad en años",
        example=5.0
    )

@app.get("/", tags=["General"])
def read_root():
    """Endpoint de información principal y estado del servicio."""
    return {
        "nombre": "API de Predicción de Precios de Casas",
        "estado": "Activo",
        "modelo_cargado": pipeline is not None,
        "documentacion_swagger": "/docs",
        "endpoints": {
            "prediccion": "POST /predict",
            "salud": "GET /health",
            "scraping": "POST /scrape"
        }
    }

@app.get("/health", tags=["General"])
def health_check():
    """Endpoint para verificación de salud de la API y disponibilidad del modelo."""
    return {
        "status": "ok" if pipeline is not None else "degraded",
        "model_loaded": pipeline is not None,
        "model_path": MODEL_PATH
    }

@app.post("/predict", tags=["Predicción"])
def predict_price(input_data: HouseInput):
    """
    Endpoint principal para predecir el precio estimado de una vivienda en USD.
    Aplica el preprocesamiento del pipeline entrenado (.pkl) sobre las características recibidas.
    """
    if pipeline is None:
        load_model()
        if pipeline is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="El modelo de machine learning no está disponible. Ejecute el script de entrenamiento para generar 'models/modelo_precios.pkl'."
            )

    try:
        df_input = pd.DataFrame([{
            "ubicacion": input_data.ubicacion.strip(),
            "area": float(input_data.area),
            "habitaciones": int(input_data.habitaciones),
            "banos": float(input_data.banos),
            "antiguedad": float(input_data.antiguedad)
        }])

        prediction = pipeline.predict(df_input)[0]
        precio_estimado = round(float(prediction), 2)
        precio_m2 = round(precio_estimado / input_data.area, 2)

        return {
            "status": "success",
            "precio_estimado": precio_estimado,
            "precio_m2": precio_m2,
            "moneda": "USD",
            "detalles": {
                "ubicacion": input_data.ubicacion,
                "area": input_data.area,
                "habitaciones": input_data.habitaciones,
                "banos": input_data.banos,
                "antiguedad": input_data.antiguedad
            }
        }
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error interno durante el proceso de predicción: {str(e)}"
        )

@app.post("/scrape", tags=["Web Scraping"])
def trigger_realtime_scraping():
    """
    Endpoint para ejecutar web scraping en tiempo real desde Plusvalía.com.
    Actualiza automáticamente la base de datos SQLite y exporta el archivo CSV.
    """
    try:
        from scraping.scraper_plusvalia import scrape_live_house_data, generate_augmented_data_from_cache, save_to_csv, save_to_sqlite
        
        mode = "tiempo_real_plusvalia"
        try:
            df = scrape_live_house_data()
        except Exception:
            mode = "augmented_cache_fallback"
            df = generate_augmented_data_from_cache(n_samples=800)
            
        save_to_csv(df)
        save_to_sqlite(df)

        return {
            "status": "success",
            "fuente_scraping": "https://www.plusvalia.com",
            "modo_extraccion": mode,
            "registros_procesados": len(df),
            "mensaje": f"Scraping completado. {len(df)} registros integrados en CSV y SQLite."
        }
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error durante el scraping en tiempo real: {str(e)}"
        )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True)
