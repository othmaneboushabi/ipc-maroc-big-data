import os
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window


def run_analytics_sql(
    parquet_in_path: str, out_dir: str
) -> None:
  """Calcule les indicateurs d'inflation (MoM, YoY, moyenne mobile) et exécute des requêtes SQL décisionnelles."""
  spark = (
      SparkSession.builder.master("local[*]")
      .appName("IPC_Analytics_SQL")
      .getOrCreate()
  )

  df = spark.read.parquet(parquet_in_path)

  # Fenêtre chronologique par (Ville, Categorie) triée par Date
  w_chrono = Window.partitionBy("Ville", "Categorie").orderBy("Date")
  w_roll3 = w_chrono.rowsBetween(-2, 0)

  df_enriched = (
      df.withColumn("prev_1m", F.lag("Indice", 1).over(w_chrono))
      .withColumn("prev_12m", F.lag("Indice", 12).over(w_chrono))
      .withColumn(
          "inflation_mom_pct",
          F.round(
              ((F.col("Indice") - F.col("prev_1m")) / F.col("prev_1m")) * 100, 2
          ),
      )
      .withColumn(
          "inflation_yoy_pct",
          F.round(
              ((F.col("Indice") - F.col("prev_12m")) / F.col("prev_12m")) * 100, 2
          ),
      )
      .withColumn("moy_mobile_3m", F.round(F.avg("Indice").over(w_roll3), 2))
  )

  df_enriched.createOrReplaceTempView("ipc_enrichi")

  # 1. Top 10 catégories les plus inflationnistes (YoY) au niveau National sur le dernier mois disponible
  top_cat_sql = spark.sql("""
        SELECT
            Date,
            Categorie,
            Indice,
            inflation_mom_pct,
            inflation_yoy_pct,
            moy_mobile_3m
        FROM ipc_enrichi
        WHERE Ville = 'National'
          AND Date = (SELECT MAX(Date) FROM ipc_enrichi WHERE Ville = 'National')
          AND inflation_yoy_pct IS NOT NULL
        ORDER BY inflation_yoy_pct DESC
        LIMIT 10
    """)

  print("=== 1. Top 10 catégories (National - glissement annuel YoY) ===")
  top_cat_sql.show(truncate=False)

  # 2. Comparaison des villes sur l'indice général '(GR) GENERAL' au dernier mois disponible
  cities_sql = spark.sql("""
        WITH dernier_mois AS (
            SELECT MAX(Date) AS max_date FROM ipc_enrichi
        ),
        ref_national AS (
            SELECT e.Date, e.Indice AS indice_national
            FROM ipc_enrichi e
            JOIN dernier_mois d ON e.Date = d.max_date
            WHERE e.Ville = 'National' AND e.Categorie = '(GR) GENERAL'
        )
        SELECT
            e.Date,
            e.Ville,
            e.Indice,
            r.indice_national,
            ROUND(e.Indice - r.indice_national, 2) AS ecart_vs_national,
            e.inflation_mom_pct,
            e.inflation_yoy_pct
        FROM ipc_enrichi e
        JOIN dernier_mois d ON e.Date = d.max_date
        CROSS JOIN ref_national r
        WHERE e.Categorie = '(GR) GENERAL'
        ORDER BY e.Indice DESC
    """)

  print("=== 2. Indice général '(GR) GENERAL' par ville (dernier mois) ===")
  cities_sql.show(truncate=False)

  # 3. Plus fortes hausses mensuelles (MoM) observées sur la série
  spikes_sql = spark.sql("""
        SELECT
            Date,
            Ville,
            Categorie,
            prev_1m,
            Indice,
            inflation_mom_pct
        FROM ipc_enrichi
        WHERE inflation_mom_pct IS NOT NULL
        ORDER BY inflation_mom_pct DESC
        LIMIT 10
    """)

  print("=== 3. Plus fortes variations mensuelles (MoM) historiques ===")
  spikes_sql.show(truncate=False)

  # Sauvegarde de la table enrichie et d'un résumé décisionnel pour la suite du projet
  os.makedirs(out_dir, exist_ok=True)
  df_enriched.write.mode("overwrite").parquet(
      os.path.join(out_dir, "ipc_enriched.parquet")
  )
  cities_sql.write.mode("overwrite").parquet(
      os.path.join(out_dir, "sql_cities_latest.parquet")
  )
  top_cat_sql.write.mode("overwrite").parquet(
      os.path.join(out_dir, "sql_top_categories_latest.parquet")
  )

  print("Exports Spark SQL enregistrés dans :", out_dir)
  spark.stop()


if __name__ == "__main__":
  in_parquet = os.path.join("data", "processed", "ipc_clean.parquet")
  out_folder = os.path.join("data", "processed", "sql_outputs")
  run_analytics_sql(in_parquet, out_folder)