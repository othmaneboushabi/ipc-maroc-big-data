import os
import pandas as pd
from pyspark.sql import SparkSession
from pyspark.sql import functions as F


def convert_xlsx_to_long_csv(xlsx_path: str, csv_out_path: str) -> None:
  """Lit le fichier Excel brut et le convertit en format long (Ville, Categorie, Mois_Str, Indice)."""
  raw_pdf = pd.read_excel(xlsx_path, sheet_name="Data")

  # La ligne 0 contient les en-têtes : 'Villes', 'Divisions et groupes de produits', puis les mois
  months = list(raw_pdf.iloc[0, 2:])
  clean_pdf = raw_pdf.iloc[1:].copy()
  clean_pdf.columns = ["Ville", "Categorie"] + months

  long_pdf = clean_pdf.melt(
      id_vars=["Ville", "Categorie"],
      value_vars=months,
      var_name="Mois_Str",
      value_name="Indice_Raw",
  )
  long_pdf["Indice"] = pd.to_numeric(long_pdf["Indice_Raw"], errors="coerce")
  long_pdf = long_pdf.dropna(subset=["Indice"])[
      ["Ville", "Categorie", "Mois_Str", "Indice"]
  ]

  os.makedirs(os.path.dirname(csv_out_path), exist_ok=True)
  long_pdf.to_csv(csv_out_path, index=False, encoding="utf-8")


def preprocess_with_spark(csv_in_path: str, parquet_out_path: str) -> None:
  """Nettoie et type les données au format long avec PySpark, puis exporte en Parquet."""
  spark = (
      SparkSession.builder.master("local[*]")
      .appName("IPC_Preprocess_SQL")
      .getOrCreate()
  )

  fr_months_expr = """
        CASE
            WHEN Mois_Str LIKE 'Janv-%' THEN concat(split(Mois_Str, '-')[1], '-01-01')
            WHEN Mois_Str LIKE 'Févr-%' OR Mois_Str LIKE 'Fevr-%' THEN concat(split(Mois_Str, '-')[1], '-02-01')
            WHEN Mois_Str LIKE 'Mars-%' THEN concat(split(Mois_Str, '-')[1], '-03-01')
            WHEN Mois_Str LIKE 'Avr-%'  THEN concat(split(Mois_Str, '-')[1], '-04-01')
            WHEN Mois_Str LIKE 'Mai-%'  THEN concat(split(Mois_Str, '-')[1], '-05-01')
            WHEN Mois_Str LIKE 'Juin-%' THEN concat(split(Mois_Str, '-')[1], '-06-01')
            WHEN Mois_Str LIKE 'Juill-%' THEN concat(split(Mois_Str, '-')[1], '-07-01')
            WHEN Mois_Str LIKE 'Août-%' OR Mois_Str LIKE 'Aout-%' THEN concat(split(Mois_Str, '-')[1], '-08-01')
            WHEN Mois_Str LIKE 'Sept-%' THEN concat(split(Mois_Str, '-')[1], '-09-01')
            WHEN Mois_Str LIKE 'Oct-%'  THEN concat(split(Mois_Str, '-')[1], '-10-01')
            WHEN Mois_Str LIKE 'Nov-%'  THEN concat(split(Mois_Str, '-')[1], '-11-01')
            WHEN Mois_Str LIKE 'Déc-%' OR Mois_Str LIKE 'Dec-%' THEN concat(split(Mois_Str, '-')[1], '-12-01')
            ELSE NULL
        END
    """

  df = (
      spark.read.option("header", True)
      .csv(csv_in_path)
      .withColumn("Ville", F.trim(F.col("Ville")))
      .withColumn("Categorie", F.trim(F.col("Categorie")))
      .withColumn("Mois_Str", F.trim(F.col("Mois_Str")))
      .withColumn("Indice", F.col("Indice").cast("double"))
      .withColumn("Date", F.to_date(F.expr(fr_months_expr), "yyyy-MM-dd"))
      .filter(
          F.col("Ville").isNotNull()
          & F.col("Categorie").isNotNull()
          & F.col("Date").isNotNull()
          & F.col("Indice").isNotNull()
      )
      .select("Ville", "Categorie", "Date", "Indice")
  )

  df.write.mode("overwrite").parquet(parquet_out_path)
  print("Prétraitement terminé. Nombre de lignes :", df.count())
  df.show(10, truncate=False)

  spark.stop()


if __name__ == "__main__":
  raw_xlsx = os.path.join("data", "raw", "i_i4166_data.xlsx")
  long_csv = os.path.join("data", "processed", "ipc_long.csv")
  out_parquet = os.path.join("data", "processed", "ipc_clean.parquet")

  convert_xlsx_to_long_csv(raw_xlsx, long_csv)
  preprocess_with_spark(long_csv, out_parquet)