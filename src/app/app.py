import os
import streamlit as st
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

st.set_page_config(
    page_title="IPC Maroc — Processus Décisionnel Big Data",
    layout="wide",
)

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SQL_OUT_DIR = os.path.join(PROJECT_ROOT, "data", "processed", "sql_outputs")
STREAM_OUT_DIR = os.path.join(PROJECT_ROOT, "data", "processed", "streaming", "general_par_ville")
ML_OUT_DIR = os.path.join(PROJECT_ROOT, "data", "processed", "ml_outputs")


@st.cache_resource
def get_spark() -> SparkSession:
  return (
      SparkSession.builder.master("local[*]")
      .appName("IPC_Decision_App")
      .config("spark.sql.shuffle.partitions", "4")
      .config("spark.driver.memory", "2g")
      .getOrCreate()
  )


@st.cache_data
def load_sql_data():
  spark = get_spark()
  enriched_path = os.path.join(SQL_OUT_DIR, "ipc_enriched.parquet")
  cities_path = os.path.join(SQL_OUT_DIR, "sql_cities_latest.parquet")
  top_cat_path = os.path.join(SQL_OUT_DIR, "sql_top_categories_latest.parquet")

  enriched_pdf = (
      spark.read.parquet(enriched_path).orderBy("Date").toPandas()
      if os.path.exists(enriched_path)
      else None
  )
  cities_pdf = (
      spark.read.parquet(cities_path).toPandas()
      if os.path.exists(cities_path)
      else None
  )
  top_cat_pdf = (
      spark.read.parquet(top_cat_path).toPandas()
      if os.path.exists(top_cat_path)
      else None
  )
  return enriched_pdf, cities_pdf, top_cat_pdf


@st.cache_data
def load_streaming_data():
  spark = get_spark()
  if not os.path.exists(STREAM_OUT_DIR):
    return None
  return spark.read.parquet(STREAM_OUT_DIR).orderBy("Date", "Ville").toPandas()


@st.cache_data
def load_ml_data():
  spark = get_spark()
  preds_path = os.path.join(ML_OUT_DIR, "predictions_test.parquet")
  metrics_path = os.path.join(ML_OUT_DIR, "model_metrics.parquet")

  preds_pdf = (
      spark.read.parquet(preds_path).orderBy("Date").toPandas()
      if os.path.exists(preds_path)
      else None
  )
  metrics_pdf = (
      spark.read.parquet(metrics_path).toPandas()
      if os.path.exists(metrics_path)
      else None
  )
  return preds_pdf, metrics_pdf


st.title("Tableau de Bord Décisionnel — IPC Maroc (Apache Spark)")
st.caption(
    "Pipeline Big Data : Prétraitement & Spark SQL · Spark Structured Streaming · Spark MLlib"
)

enriched_pdf, cities_pdf, top_cat_pdf = load_sql_data()
stream_pdf = load_streaming_data()
preds_pdf, metrics_pdf = load_ml_data()

if enriched_pdf is None or enriched_pdf.empty:
  st.error("Données enrichies introuvables. Exécutez d'abord src/sql/analytics_sql.py.")
  st.stop()

# Filtres latéraux communs
st.sidebar.header("Filtres d'analyse")
villes = sorted(enriched_pdf["Ville"].dropna().unique().tolist())
default_ville_idx = villes.index("National") if "National" in villes else 0
selected_ville = st.sidebar.selectbox("Ville / Périmètre", villes, index=default_ville_idx)

categories = sorted(enriched_pdf["Categorie"].dropna().unique().tolist())
default_cat_idx = (
    categories.index("(GR) GENERAL") if "(GR) GENERAL" in categories else 0
)
selected_cat = st.sidebar.selectbox("Catégorie IPC", categories, index=default_cat_idx)

filtered_pdf = enriched_pdf[
    (enriched_pdf["Ville"] == selected_ville)
    & (enriched_pdf["Categorie"] == selected_cat)
].copy()

# KPIs principaux sur la série sélectionnée
latest_row = filtered_pdf.sort_values("Date").iloc[-1] if not filtered_pdf.empty else None
col1, col2, col3, col4 = st.columns(4)
if latest_row is not None:
  col1.metric("Dernière date", str(latest_row["Date"]))
  col2.metric("Indice IPC", f"{latest_row['Indice']:.2f}")
  mom_val = latest_row.get("inflation_mom_pct")
  col3.metric(
      "Variation MoM (%)",
      f"{mom_val:.2f}%" if mom_val is not None and mom_val == mom_val else "N/A",
  )
  yoy_val = latest_row.get("inflation_yoy_pct")
  col4.metric(
      "Glissement YoY (%)",
      f"{yoy_val:.2f}%" if yoy_val is not None and yoy_val == yoy_val else "N/A",
  )

tab1, tab2, tab3, tab4 = st.tabs([
    "Vue d'ensemble & Villes",
    "Catégories & Inflation",
    "Suivi Temps Réel (Streaming)",
    "Prévisions MLlib",
])

with tab1:
  st.subheader(f"Évolution de l'indice : {selected_cat} ({selected_ville})")
  if not filtered_pdf.empty:
    chart_df = filtered_pdf.set_index("Date")[["Indice", "moy_mobile_3m"]].dropna(how="all")
    st.line_chart(chart_df)

  st.subheader("Comparaison des villes sur '(GR) GENERAL' (dernier mois SQL)")
  if cities_pdf is not None and not cities_pdf.empty:
    st.dataframe(cities_pdf, use_container_width=True)
  else:
    st.info("Table sql_cities_latest.parquet non disponible.")

with tab2:
  st.subheader("Top catégories nationales par glissement annuel YoY (dernier mois SQL)")
  if top_cat_pdf is not None and not top_cat_pdf.empty:
    st.dataframe(top_cat_pdf, use_container_width=True)

  st.subheader(f"Historique des variations MoM & YoY — {selected_ville}")
  ville_hist = enriched_pdf[enriched_pdf["Ville"] == selected_ville].copy()
  if not ville_hist.empty:
    latest_date = ville_hist["Date"].max()
    snap = (
        ville_hist[ville_hist["Date"] == latest_date][
            [
                "Date",
                "Categorie",
                "Indice",
                "inflation_mom_pct",
                "inflation_yoy_pct",
                "moy_mobile_3m",
            ]
        ]
        .sort_values("inflation_yoy_pct", ascending=False)
        .head(15)
    )
    st.dataframe(snap, use_container_width=True)

with tab3:
  st.subheader("Résultats Spark Structured Streaming (Indice Général par ville)")
  if stream_pdf is not None and not stream_pdf.empty:
    alerts_only = st.checkbox("Afficher uniquement les alertes (ALERTE_HAUSSE)", value=False)
    view_stream = (
        stream_pdf[stream_pdf["alerte_hausse"] == "ALERTE_HAUSSE"]
        if alerts_only
        else stream_pdf
    )
    st.dataframe(view_stream, use_container_width=True)
  else:
    st.info(
        "Aucune donnée de streaming trouvée dans data/processed/streaming/general_par_ville. "
        "Exécutez d'abord src/streaming/stream_ipc.py."
    )

with tab4:
  st.subheader("Évaluation du modèle Spark MLlib (période de test)")
  if metrics_pdf is not None and not metrics_pdf.empty:
    st.dataframe(metrics_pdf, use_container_width=True)

  if preds_pdf is not None and not preds_pdf.empty:
    ml_sub = preds_pdf[
        (preds_pdf["Ville"] == selected_ville)
        & (preds_pdf["Categorie"] == selected_cat)
    ].sort_values("Date")
    if not ml_sub.empty:
      st.subheader(f"Réel vs Prédit (t+1) : {selected_cat} ({selected_ville})")
      st.line_chart(
          ml_sub.set_index("Date")[["target_next_indice", "prediction"]]
      )
      st.dataframe(
          ml_sub[
              [
                  "Date",
                  "Ville",
                  "Categorie",
                  "Indice",
                  "target_next_indice",
                  "prediction",
              ]
          ],
          use_container_width=True,
      )
  else:
    st.info("Prédictions MLlib introuvables. Exécutez d'abord src/ml/train_model.py.")