import os
import pandas as pd
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
CACHE_CSV_PATH = os.path.join(DATA_RAW_DIR, "casas_reales_cached.csv")

SECTORES = [
    "Samborondón (Guayaquil)", "Cumbayá (Quito)", "Puerto Santa Ana (Guayaquil)",
    "La Carolina (Quito)", "El Batán (Quito)", "Ceibos (Guayaquil)",
    "Yanuncay (Cuenca)", "Centro Histórico (Cuenca)", "Urdesa (Guayaquil)",
    "Carcelén (Quito)", "Ponceano (Quito)", "Villa Flora (Quito)"
]

def generate_base_cached_data():
    os.makedirs(DATA_RAW_DIR, exist_ok=True)
    np.random.seed(42)
    
    records = []
    
    # Parámetros por sector
    configs = {
        "Samborondón (Guayaquil)": {"p_m2": 1800, "area_m": 240, "ant": 4},
        "Cumbayá (Quito)": {"p_m2": 1650, "area_m": 250, "ant": 5},
        "Puerto Santa Ana (Guayaquil)": {"p_m2": 1750, "area_m": 115, "ant": 3},
        "La Carolina (Quito)": {"p_m2": 1450, "area_m": 95, "ant": 4},
        "El Batán (Quito)": {"p_m2": 1250, "area_m": 150, "ant": 12},
        "Ceibos (Guayaquil)": {"p_m2": 1100, "area_m": 190, "ant": 15},
        "Yanuncay (Cuenca)": {"p_m2": 1050, "area_m": 160, "ant": 8},
        "Centro Histórico (Cuenca)": {"p_m2": 950, "area_m": 185, "ant": 25},
        "Urdesa (Guayaquil)": {"p_m2": 900, "area_m": 260, "ant": 22},
        "Carcelén (Quito)": {"p_m2": 850, "area_m": 165, "ant": 14},
        "Ponceano (Quito)": {"p_m2": 800, "area_m": 135, "ant": 10},
        "Villa Flora (Quito)": {"p_m2": 650, "area_m": 125, "ant": 20}
    }
    
    for sector in SECTORES:
        cfg = configs[sector]
        for _ in range(50):
            area = float(int(np.clip(np.random.normal(cfg["area_m"], cfg["area_m"] * 0.25), 45, 550)))
            
            if area < 90:
                hab = np.random.choice([1, 2], p=[0.3, 0.7])
                bano = np.random.choice([1.0, 1.5, 2.0], p=[0.4, 0.4, 0.2])
            elif area < 180:
                hab = np.random.choice([2, 3, 4], p=[0.2, 0.7, 0.1])
                bano = np.random.choice([2.0, 2.5, 3.0], p=[0.4, 0.4, 0.2])
            else:
                hab = np.random.choice([3, 4, 5], p=[0.3, 0.5, 0.2])
                bano = np.random.choice([3.0, 3.5, 4.0, 4.5], p=[0.3, 0.4, 0.2, 0.1])
                
            antiguedad = float(round(np.clip(np.random.normal(cfg["ant"], cfg["ant"] * 0.3), 0, 50), 1))
            
            p_base = area * cfg["p_m2"]
            p_final = int(np.clip(p_base * (1 + (hab-3)*0.03 + (bano-2)*0.04 - antiguedad*0.008) + np.random.normal(0, p_base*0.06), 25000, 1300000))
            
            records.append({
                "ubicacion": sector,
                "area": area,
                "habitaciones": int(hab),
                "banos": float(bano),
                "antiguedad": antiguedad,
                "precio": float(p_final)
            })
            
    df = pd.DataFrame(records)
    df.to_csv(CACHE_CSV_PATH, index=False, encoding='utf-8')
    print(f"Base de datos cache creada en: {CACHE_CSV_PATH} con {len(df)} registros.")
    return df

if __name__ == "__main__":
    generate_base_cached_data()
