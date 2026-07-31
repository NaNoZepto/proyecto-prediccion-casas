import os
import pandas as pd
import numpy as np

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Realiza la limpieza y filtrado de atípicos (outliers) del conjunto de datos de viviendas.
    1. Elimina duplicados.
    2. Maneja valores nulos.
    3. Filtra atípicos dentro de rangos físicos y económicos razonables en Ecuador.
    4. Aplica filtro IQR para precio por metro cuadrado.
    """
    df_clean = df.copy()
    
    # 1. Eliminar duplicados
    df_clean = df_clean.drop_duplicates()
    
    # 2. Rellenar o eliminar nulos
    df_clean = df_clean.dropna()
    
    # 3. Eliminar valores atípicos por rango
    df_clean = df_clean[(df_clean['area'] >= 30) & (df_clean['area'] <= 700)]
    df_clean = df_clean[(df_clean['habitaciones'] >= 1) & (df_clean['habitaciones'] <= 6)]
    df_clean = df_clean[(df_clean['banos'] >= 1) & (df_clean['banos'] <= 6)]
    df_clean = df_clean[(df_clean['antiguedad'] >= 0) & (df_clean['antiguedad'] <= 60)]
    df_clean = df_clean[(df_clean['precio'] >= 20000) & (df_clean['precio'] <= 1500000)]
    
    # 4. Usar IQR para filtrar outliers en precio por metro cuadrado
    df_clean['precio_m2'] = df_clean['precio'] / df_clean['area']
    Q1 = df_clean['precio_m2'].quantile(0.25)
    Q3 = df_clean['precio_m2'].quantile(0.75)
    IQR = Q3 - Q1
    
    filtro_m2 = (df_clean['precio_m2'] >= (Q1 - 1.5 * IQR)) & (df_clean['precio_m2'] <= (Q3 + 1.5 * IQR))
    df_clean = df_clean[filtro_m2].drop(columns=['precio_m2'])
    
    print(f"Limpieza completa. Filas originales: {len(df)}, Filas limpias: {len(df_clean)}")
    return df_clean

def prepare_data_splits(df_clean: pd.DataFrame, target_col='precio'):
    """
    Divide los datos en variables independientes (X) y variable objetivo (y).
    """
    X = df_clean.drop(columns=[target_col])
    y = df_clean[target_col]
    return X, y
