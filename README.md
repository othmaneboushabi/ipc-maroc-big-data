# Processus Décisionnel Big Data — Analyse et Prévision de l'IPC Maroc

Mini-projet réalisé dans le cadre du module **Processus décisionnel Big Data** (5e année IA & Data — EMSI).

## 1. Source des données
- **Jeu de données :** Indice des Prix à la Consommation (IPC Maroc, Base 100 = 2017, Janv-2017 à Août-2026)
- **Organisme producteur :** Haut-Commissariat au Plan (HCP) — Portail Open Data `data.gov.ma`
- **Fichiers bruts :** `data/raw/i_i4166_data.xlsx` et `data/raw/i_i4166_metadata.xlsx`

## 2. Architecture du projet
- `src/sql/preprocess.py` : Conversion du format large (*wide*) au format long (*long*) et nettoyage PySpark (`data/processed/ipc_clean.parquet`).
- `src/sql/analytics_sql.py` : Calcul des variations mensuelles ($\text{MoM}$), en glissement annuel ($\text{YoY}$), moyennes mobiles et requêtes décisionnelles Spark SQL (`data/processed/sql_outputs/`).
- `src/streaming/stream_ipc.py` : Simulation d'ingestion temps réel par micro-lots mensuels avec Spark Structured Streaming et détection d'alertes (`data/processed/streaming/`).
- `src/ml/train_model.py` : Entraînement et évaluation d'un modèle `GBTRegressor` (Spark MLlib) pour prédire l'indice du mois $t+1$ (`data/processed/ml_outputs/`).
- `src/app/app.py` : Application décisionnelle interactive (Streamlit + backend PySpark).
- `notebooks/pipeline_ipc_maroc.ipynb` : Notebook commenté et exécutable de bout en bout.

## 3. Installation et exécution (Local)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python src\sql\preprocess.py
python src\sql\analytics_sql.py
python src\streaming\stream_ipc.py
python src\ml\train_model.py
streamlit run src\app\app.py
```

## 4. Exécution sur Databricks (Bonus)
Importer notebooks/pipeline_ipc_maroc.ipynb dans le Workspace Databricks.

Charger i_i4166_data.xlsx dans DBFS ou Unity Catalog Volumes et adapter BASE_DIR.

Exécuter les cellules séquentiellement sur un cluster Databricks Runtime (Spark intégré).