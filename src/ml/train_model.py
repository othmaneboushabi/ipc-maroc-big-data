import os
from pyspark.ml import Pipeline
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.feature import OneHotEncoder, StringIndexer, VectorAssembler
from pyspark.ml.regression import GBTRegressor
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window


def train_and_evaluate_model(
    enriched_parquet_path: str,
    fallback_parquet_path: str,
    out_dir: str,
    cutoff_date: str = "2025-01-01",
) -> None:
  """Construit les variables temporelles, entraîne un modèle GBTRegressor avec Spark MLlib et sauvegarde les prédictions."""
  spark = (
      SparkSession.builder.master("local[*]")
      .appName("IPC_MLlib_Forecasting")
      .config("spark.sql.shuffle.partitions", "4")
      .config("spark.driver.memory", "2g")
      .getOrCreate()
  )

  source_path = (
      enriched_parquet_path
      if os.path.exists(enriched_parquet_path)
      else fallback_parquet_path
  )
  df = spark.read.parquet(source_path).select("Ville", "Categorie", "Date", "Indice")

  w_spec = Window.partitionBy("Ville", "Categorie").orderBy("Date")
  w_prev3 = w_spec.rowsBetween(-3, -1)

  # Création des variables retardées (lags), moyenne glissante et cible (mois t+1)
  ml_df = (
      df.withColumn("lag_1", F.lag("Indice", 1).over(w_spec))
      .withColumn("lag_2", F.lag("Indice", 2).over(w_spec))
      .withColumn("lag_3", F.lag("Indice", 3).over(w_spec))
      .withColumn("lag_12", F.lag("Indice", 12).over(w_spec))
      .withColumn("roll_mean_3", F.round(F.avg("Indice").over(w_prev3), 4))
      .withColumn("mois_num", F.month("Date"))
      .withColumn("target_next_indice", F.lead("Indice", 1).over(w_spec))
      .dropna()
  )

  # Découpage chronologique strict (pas de fuite de données du futur vers le passé)
  train_df = ml_df.filter(F.col("Date") < F.lit(cutoff_date))
  test_df = ml_df.filter(F.col("Date") >= F.lit(cutoff_date))

  print(f"Taille Train (< {cutoff_date}) : {train_df.count()} lignes")
  print(f"Taille Test  (>= {cutoff_date}) : {test_df.count()} lignes")

  # Encodage des variables catégorielles et assemblage des features
  ville_indexer = StringIndexer(
      inputCol="Ville", outputCol="ville_idx", handleInvalid="keep"
  )
  cat_indexer = StringIndexer(
      inputCol="Categorie", outputCol="cat_idx", handleInvalid="keep"
  )
  encoder = OneHotEncoder(
      inputCols=["ville_idx", "cat_idx"], outputCols=["ville_vec", "cat_vec"]
  )

  assembler = VectorAssembler(
      inputCols=[
          "Indice",
          "lag_1",
          "lag_2",
          "lag_3",
          "lag_12",
          "roll_mean_3",
          "mois_num",
          "ville_vec",
          "cat_vec",
      ],
      outputCol="features",
      handleInvalid="keep",
  )

  gbt = GBTRegressor(
      featuresCol="features",
      labelCol="target_next_indice",
      predictionCol="prediction",
      maxIter=40,
      maxDepth=5,
      stepSize=0.1,
      seed=42,
  )

  pipeline = Pipeline(
      stages=[ville_indexer, cat_indexer, encoder, assembler, gbt]
  )
  model = pipeline.fit(train_df)
  predictions = model.transform(test_df)

  # Évaluation sur l'ensemble de test
  rmse = RegressionEvaluator(
      labelCol="target_next_indice", predictionCol="prediction", metricName="rmse"
  ).evaluate(predictions)
  mae = RegressionEvaluator(
      labelCol="target_next_indice", predictionCol="prediction", metricName="mae"
  ).evaluate(predictions)
  r2 = RegressionEvaluator(
      labelCol="target_next_indice", predictionCol="prediction", metricName="r2"
  ).evaluate(predictions)

  print("\n=== Résultats d'évaluation Spark MLlib (GBTRegressor) sur le Test ===")
  print(f"  RMSE : {rmse:.4f}")
  print(f"  MAE  : {mae:.4f}")
  print(f"  R²   : {r2:.4f}")

  print("\n=== Aperçu de prédictions (Indice Général National) ===")
  predictions.filter(
      (F.col("Ville") == "National") & (F.col("Categorie") == "(GR) GENERAL")
  ).select(
      "Date",
      "Ville",
      "Categorie",
      "Indice",
      F.round("target_next_indice", 2).alias("reel_t_plus_1"),
      F.round("prediction", 2).alias("pred_t_plus_1"),
  ).orderBy("Date").show(20, truncate=False)

  # Sauvegarde des prédictions et des métriques pour l'application et le rapport
  os.makedirs(out_dir, exist_ok=True)
  preds_out = predictions.select(
      "Date",
      "Ville",
      "Categorie",
      "Indice",
      "inflation_mom_pct" if "inflation_mom_pct" in predictions.columns else F.lit(None).cast("double").alias("inflation_mom_pct"),
      F.round("target_next_indice", 4).alias("target_next_indice"),
      F.round("prediction", 4).alias("prediction"),
  )
  preds_out.write.mode("overwrite").parquet(
      os.path.join(out_dir, "predictions_test.parquet")
  )

  metrics_df = spark.createDataFrame(
      [("GBTRegressor", cutoff_date, float(rmse), float(mae), float(r2))],
      ["modele", "cutoff_date", "rmse", "mae", "r2"],
  )
  metrics_df.write.mode("overwrite").parquet(
      os.path.join(out_dir, "model_metrics.parquet")
  )

  print("Prédictions et métriques enregistrées dans :", out_dir)
  spark.stop()


if __name__ == "__main__":
  enriched_pq = os.path.join(
      "data", "processed", "sql_outputs", "ipc_enriched.parquet"
  )
  clean_pq = os.path.join("data", "processed", "ipc_clean.parquet")
  ml_out = os.path.join("data", "processed", "ml_outputs")

  train_and_evaluate_model(
      enriched_parquet_path=enriched_pq,
      fallback_parquet_path=clean_pq,
      out_dir=ml_out,
      cutoff_date="2025-01-01",
  )