import json
import os
import shutil
import time
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import DateType, DoubleType, StringType, StructField, StructType


def run_streaming_simulation(
    enriched_parquet_path: str,
    stream_in_dir: str,
    stream_out_dir: str,
    checkpoint_dir: str,
    nb_mois_simules: int = 8,
    delai_secondes: float = 2.5,
) -> None:
  """Simule l'arrivée progressive de lots mensuels et traite le flux avec Spark Structured Streaming."""
  spark = (
      SparkSession.builder.master("local[*]")
      .appName("IPC_Structured_Streaming")
      .config("spark.sql.shuffle.partitions", "4")
      .getOrCreate()
  )

  for d in (stream_in_dir, stream_out_dir, checkpoint_dir):
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d, exist_ok=True)

  source_df = spark.read.parquet(enriched_parquet_path)
  if "inflation_mom_pct" not in source_df.columns:
    source_df = source_df.withColumn("inflation_mom_pct", F.lit(None).cast("double"))

  dates_ordonnees = [
      r["Date"]
      for r in source_df.select("Date").distinct().orderBy("Date").collect()
  ]
  lots_dates = dates_ordonnees[-nb_mois_simules:]

  stream_schema = StructType([
      StructField("Ville", StringType(), True),
      StructField("Categorie", StringType(), True),
      StructField("Date", DateType(), True),
      StructField("Indice", DoubleType(), True),
      StructField("inflation_mom_pct", DoubleType(), True),
  ])

  raw_stream = (
      spark.readStream.format("json")
      .schema(stream_schema)
      .option("maxFilesPerTrigger", 1)
      .load(stream_in_dir)
  )

  agg_stream = (
      raw_stream.filter(F.col("Categorie") == "(GR) GENERAL")
      .groupBy("Date", "Ville")
      .agg(
          F.round(F.avg("Indice"), 2).alias("indice_moyen"),
          F.round(F.max("Indice"), 2).alias("indice_max"),
          F.round(F.avg("inflation_mom_pct"), 2).alias("mom_moy_pct"),
          F.count("*").alias("nb_observations"),
      )
      .withColumn(
          "alerte_hausse",
          F.when(F.col("mom_moy_pct") >= 1.5, F.lit("ALERTE_HAUSSE")).otherwise(
              F.lit("NORMAL")
          ),
      )
  )

  mem_query = (
      agg_stream.writeStream.outputMode("complete")
      .format("memory")
      .queryName("ipc_stream_metrics")
      .option("checkpointLocation", os.path.join(checkpoint_dir, "mem"))
      .start()
  )

  print(f"Démarrage de la simulation sur les {len(lots_dates)} derniers mois...")

  for idx, dt in enumerate(lots_dates, start=1):
    rows_dt = [
        r.asDict()
        for r in source_df.filter(F.col("Date") == dt)
        .select("Ville", "Categorie", "Date", "Indice", "inflation_mom_pct")
        .collect()
    ]
    for r in rows_dt:
      r["Date"] = str(r["Date"])

    batch_path = os.path.join(stream_in_dir, f"lot_{idx:02d}_{dt}.json")
    with open(batch_path, "w", encoding="utf-8") as f:
      for r in rows_dt:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

    time.sleep(delai_secondes)
    print(f"\n--- Lot {idx}/{len(lots_dates)} injecté : {dt} ({len(rows_dt)} lignes) ---")
    spark.sql(f"""
            SELECT Date, Ville, indice_moyen, mom_moy_pct, alerte_hausse
            FROM ipc_stream_metrics
            WHERE Date = DATE '{dt}'
            ORDER BY indice_moyen DESC
            LIMIT 5
        """).show(truncate=False)

  # Sauvegarde propre des agrégats accumulés en Parquet puis arrêt du flux
  parquet_target_path = os.path.join(stream_out_dir, "general_par_ville")
  spark.sql("SELECT * FROM ipc_stream_metrics").write.mode("overwrite").parquet(
      parquet_target_path
  )

  mem_query.stop()
  print("\nSimulation Structured Streaming terminée. Résultats sauvegardés dans :", parquet_target_path)
  spark.stop()


if __name__ == "__main__":
  enriched_path = os.path.join(
      "data", "processed", "sql_outputs", "ipc_enriched.parquet"
  )
  in_dir = os.path.join("data", "streaming_in")
  out_dir = os.path.join("data", "processed", "streaming")
  chk_dir = os.path.join("data", "streaming_checkpoint")

  run_streaming_simulation(
      enriched_parquet_path=enriched_path,
      stream_in_dir=in_dir,
      stream_out_dir=out_dir,
      checkpoint_dir=chk_dir,
      nb_mois_simules=8,
      delai_secondes=2.5,
  )