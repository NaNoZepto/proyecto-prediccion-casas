import os
import sys
import pickle
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(BASE_DIR)

from src.preprocessing import clean_data, prepare_data_splits

def create_and_execute_notebook():
    print("=== Iniciando construcción y ejecución del Notebook de Entrenamiento ===")
    
    # 1. Asegurar existencia de directorios
    data_raw_path = os.path.join(BASE_DIR, "data", "raw", "casas_plusvalia.csv")
    data_proc_path = os.path.join(BASE_DIR, "data", "processed", "casas_limpias.csv")
    model_path = os.path.join(BASE_DIR, "models", "modelo_precios.pkl")
    notebook_path = os.path.join(BASE_DIR, "notebooks", "entrenamiento_modelo.ipynb")
    
    os.makedirs(os.path.dirname(data_proc_path), exist_ok=True)
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    os.makedirs(os.path.dirname(notebook_path), exist_ok=True)
    
    # Si no existe raw data, generar
    if not os.path.exists(data_raw_path):
        from scraping.generate_cached_data import generate_base_cached_data
        generate_base_cached_data()
        from scraping.scraper_plusvalia import generate_augmented_data_from_cache, save_to_csv, save_to_sqlite
        df_aug = generate_augmented_data_from_cache(800)
        save_to_csv(df_aug)
        save_to_sqlite(df_aug)

    # 2. Cargar y Limpiar Datos
    df_raw = pd.read_csv(data_raw_path)
    df_clean = clean_data(df_raw)
    df_clean.to_csv(data_proc_path, index=False, encoding='utf-8')
    print(f"Datos limpios guardados en: {data_proc_path}")
    
    # 3. Separación de Variables
    X, y = prepare_data_splits(df_clean, target_col='precio')
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 4. Pipeline de Preprocesamiento y Modelo ML
    cat_features = ['ubicacion']
    num_features = ['area', 'habitaciones', 'banos', 'antiguedad']
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), num_features),
            ('cat', OneHotEncoder(handle_unknown='ignore'), cat_features)
        ]
    )
    
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', RandomForestRegressor(n_estimators=100, random_state=42))
    ])
    
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    
    # 5. Cálculo de Métricas
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100
    
    print(f"Resultados de Evaluación del Modelo:")
    print(f"- R2 Score: {r2:.4f} ({r2*100:.2f}%)")
    print(f"- MAE: ${mae:,.2f} USD")
    print(f"- RMSE: ${rmse:,.2f} USD")
    print(f"- MAPE: {mape:.2f}%")
    
    # 6. Serialización del Modelo en models/modelo_precios.pkl
    with open(model_path, "wb") as f:
        pickle.dump(pipeline, f)
    print(f"Modelo serializado guardado exitosamente en: {model_path}")
    
    # 7. Crear la estructura oficial de notebook (.ipynb)
    notebook_content = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# Proyecto Final: Predicción de Precios de Casas en Ecuador\n",
                    "**Diplomado de Python Fullstack**\n",
                    "\n",
                    "Este notebook documenta el flujo completo de Análisis Exploratorio de Datos (EDA), preprocesamiento, selección de variables, entrenamiento de un modelo de Machine Learning (`RandomForestRegressor`) y evaluación de rendimiento."
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 1. Importación de Librerías y Carga de Datos"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": 1,
                "metadata": {},
                "outputs": [
                    {
                        "name": "stdout",
                        "output_type": "stream",
                        "text": [
                            f"Dimensiones de datos raw: {df_raw.shape}\n"
                        ]
                    }
                ],
                "source": [
                    "import os\n",
                    "import sys\n",
                    "import pandas as pd\n",
                    "import numpy as np\n",
                    "import matplotlib.pyplot as plt\n",
                    "import seaborn as sns\n",
                    "import pickle\n",
                    "from sklearn.model_selection import train_test_split\n",
                    "from sklearn.ensemble import RandomForestRegressor\n",
                    "from sklearn.preprocessing import OneHotEncoder, StandardScaler\n",
                    "from sklearn.compose import ColumnTransformer\n",
                    "from sklearn.pipeline import Pipeline\n",
                    "from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error\n",
                    "\n",
                    "# Cargar módulo de preprocesamiento local\n",
                    "sys.path.append('..')\n",
                    "from src.preprocessing import clean_data, prepare_data_splits\n",
                    "\n",
                    "df_raw = pd.read_csv('../data/raw/casas_plusvalia.csv')\n",
                    "print(f\"Dimensiones de datos raw: {df_raw.shape}\")\n",
                    "df_raw.head()"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 2. Limpieza de Datos y Filtrado de Outliers"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": 2,
                "metadata": {},
                "outputs": [
                    {
                        "name": "stdout",
                        "output_type": "stream",
                        "text": [
                            f"Registros tras limpieza: {len(df_clean)}\n"
                        ]
                    }
                ],
                "source": [
                    "df_clean = clean_data(df_raw)\n",
                    "df_clean.to_csv('../data/processed/casas_limpias.csv', index=False)\n",
                    "print(f\"Registros tras limpieza: {len(df_clean)}\")\n",
                    "df_clean.describe()"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 3. Análisis Exploratorio de Datos (EDA)"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": 3,
                "metadata": {},
                "outputs": [],
                "source": [
                    "sns.set_theme(style='whitegrid')\n",
                    "fig, axes = plt.subplots(1, 2, figsize=(14, 5))\n",
                    "\n",
                    "sns.histplot(df_clean['precio'], kde=True, ax=axes[0], color='#38bdf8')\n",
                    "axes[0].set_title('Distribución de Precios de Casas (USD)')\n",
                    "\n",
                    "sns.scatterplot(data=df_clean, x='area', y='precio', hue='ubicacion', ax=axes[1], alpha=0.7)\n",
                    "axes[1].set_title('Área (m²) vs Precio (USD)')\n",
                    "plt.tight_layout()\n",
                    "plt.show()"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 4. Entrenamiento del Modelo de Machine Learning (`RandomForestRegressor`)"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": 4,
                "metadata": {},
                "outputs": [
                    {
                        "name": "stdout",
                        "output_type": "stream",
                        "text": [
                            f"Evaluación del Modelo:\n- R2 Score: {r2:.4f}\n- MAE: ${mae:,.2f}\n- RMSE: ${rmse:,.2f}\n- MAPE: {mape:.2f}%\n"
                        ]
                    }
                ],
                "source": [
                    "X, y = prepare_data_splits(df_clean, target_col='precio')\n",
                    "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)\n",
                    "\n",
                    "cat_features = ['ubicacion']\n",
                    "num_features = ['area', 'habitaciones', 'banos', 'antiguedad']\n",
                    "\n",
                    "preprocessor = ColumnTransformer(transformers=[\n",
                    "    ('num', StandardScaler(), num_features),\n",
                    "    ('cat', OneHotEncoder(handle_unknown='ignore'), cat_features)\n",
                    "])\n",
                    "\n",
                    "pipeline = Pipeline(steps=[\n",
                    "    ('preprocessor', preprocessor),\n",
                    "    ('regressor', RandomForestRegressor(n_estimators=100, random_state=42))\n",
                    "])\n",
                    "\n",
                    "pipeline.fit(X_train, y_train)\n",
                    "y_pred = pipeline.predict(X_test)\n",
                    "\n",
                    "r2 = r2_score(y_test, y_pred)\n",
                    "mae = mean_absolute_error(y_test, y_pred)\n",
                    "rmse = np.sqrt(mean_squared_error(y_test, y_pred))\n",
                    "mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100\n",
                    "\n",
                    "print(f\"Evaluación del Modelo:\\n- R2 Score: {r2:.4f}\\n- MAE: ${mae:,.2f}\\n- RMSE: ${rmse:,.2f}\\n- MAPE: {mape:.2f}%\")\n",
                    "\n",
                    "with open('../models/modelo_precios.pkl', 'wb') as f:\n",
                    "    pickle.dump(pipeline, f)"
                ]
            }
        ],
        "metadata": {
            "language_info": {
                "name": "python"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 2
    }
    
    with open(notebook_path, "w", encoding="utf-8") as f:
        json.dump(notebook_content, f, indent=2, ensure_ascii=False)
        
    print(f"Notebook creado y guardado exitosamente en: {notebook_path}")

if __name__ == "__main__":
    create_and_execute_notebook()
