# Databricks notebook source
# MAGIC %md
# MAGIC # AI-hallucinated legal citations: Spark analysis
# MAGIC Reads four CSVs from a Unity Catalog volume, builds Delta tables, answers questions with PySpark and Spark SQL,
# MAGIC and logs the results to MLflow.
# MAGIC
# MAGIC **Before running:** create the schema and volume (cell 2) and upload `cases.csv`, `citations.csv`, `flags.csv`, `extracted.csv`.

# COMMAND ----------

# Settings. In Free Edition the default catalog is usually "workspace"; check the Catalog sidebar and change if yours differs.
CATALOG = "workspace"
SCHEMA = "hallucination"
VOLUME = "raw"
BASE = f"/Volumes/{CATALOG}/{SCHEMA}/{VOLUME}"

# COMMAND ----------

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{SCHEMA}")
spark.sql(f"CREATE VOLUME IF NOT EXISTS {CATALOG}.{SCHEMA}.{VOLUME}")
print("Upload the four CSV files to:", BASE)

# COMMAND ----------

from pyspark.sql import functions as F, Window

def read_csv(name):
    return (spark.read.option("header", True).option("inferSchema", True)
            .option("multiLine", False).option("escape", '"').csv(f"{BASE}/{name}"))

cases = read_csv("cases.csv")
citations = read_csv("citations.csv")
flags = read_csv("flags.csv")
extracted = read_csv("extracted.csv")

for name, df in (("cases", cases), ("citations", citations), ("flags", flags), ("extracted", extracted)):
    print(name, df.count(), "rows")

# COMMAND ----------

# Save as Delta tables (the "silver" layer): typed, joinable, queryable with SQL
cases = cases.withColumn("year", F.col("year").cast("int"))
for name, df in (("cases", cases), ("citations", citations), ("flags", flags), ("extracted", extracted)):
    df.write.mode("overwrite").format("delta").saveAsTable(f"{CATALOG}.{SCHEMA}.silver_{name}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Found rate by citation type
# MAGIC WL/Lexis numbers are not in CourtListener, so they must be separated before reading "not found" as "possibly fake".

# COMMAND ----------

by_type = (citations.groupBy("citation_type")
           .agg(F.count("*").alias("citations"),
                F.sum((F.col("status_label") == "FOUND").cast("int")).alias("found"),
                F.sum((F.col("status_label") == "NOT_FOUND").cast("int")).alias("not_found"),
                F.sum((F.col("status_label") == "AMBIGUOUS").cast("int")).alias("ambiguous"))
           .withColumn("found_rate", F.round(F.col("found") / F.col("citations"), 3)))
display(by_type)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Per-document summary (reporter citations only) joined with the tracker

# COMMAND ----------

reporter = citations.filter(F.col("citation_type") == "REPORTER")
per_doc = (reporter.groupBy("case_id")
           .agg(F.count("*").alias("reporter_citations"),
                F.sum((F.col("status_label") == "NOT_FOUND").cast("int")).alias("not_found"))
           .withColumn("not_found_rate", F.round(F.col("not_found") / F.col("reporter_citations"), 3)))

flag_doc = (flags.groupBy("case_id")
            .agg(F.sum("flag_llama").alias("llama_flags"), F.sum("flag_rule").alias("rule_flags"), F.sum("flag_both").alias("both_flags")))

doc_summary = (cases.select("case_id", "case_name", "court", "country", "year", "party_using_ai")
               .join(per_doc, "case_id", "left").join(flag_doc, "case_id", "left")
               .fillna(0, subset=["reporter_citations", "not_found", "llama_flags", "rule_flags", "both_flags"]))
doc_summary.write.mode("overwrite").format("delta").saveAsTable(f"{CATALOG}.{SCHEMA}.gold_doc_summary")
display(doc_summary.orderBy(F.desc("llama_flags")).limit(10))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Who files hallucinated citations: flag rate by party type

# COMMAND ----------

by_party = (doc_summary.groupBy("party_using_ai")
            .agg(F.count("*").alias("cases"),
                 F.sum("reporter_citations").alias("reporter_citations"),
                 F.sum("not_found").alias("not_found"),
                 F.sum("llama_flags").alias("llama_flags"))
            .withColumn("flags_per_case", F.round(F.col("llama_flags") / F.col("cases"), 2))
            .orderBy(F.desc("cases")))
by_party.write.mode("overwrite").format("delta").saveAsTable(f"{CATALOG}.{SCHEMA}.gold_by_party")
display(by_party)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. By country and year (Spark SQL)

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT country, year, COUNT(*) AS cases,
# MAGIC        SUM(reporter_citations) AS reporter_citations,
# MAGIC        ROUND(SUM(not_found) / NULLIF(SUM(reporter_citations), 0), 3) AS not_found_rate
# MAGIC FROM workspace.hallucination.gold_doc_summary
# MAGIC GROUP BY country, year
# MAGIC HAVING COUNT(*) >= 3
# MAGIC ORDER BY cases DESC

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Window function: rank documents within each country by number of flagged citations

# COMMAND ----------

w = Window.partitionBy("country").orderBy(F.desc("llama_flags"))
ranked = (doc_summary.withColumn("rank_in_country", F.row_number().over(w))
          .filter(F.col("rank_in_country") <= 3)
          .select("country", "rank_in_country", "case_name", "llama_flags", "reporter_citations"))
display(ranked.orderBy("country", "rank_in_country"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Log the results to MLflow

# COMMAND ----------

import mlflow
user = spark.sql("select current_user()").first()[0]
mlflow.set_experiment(f"/Users/{user}/hallucinated_citations_spark")

total = citations.count()
rep_total = reporter.count()
rep_found = reporter.filter(F.col("status_label") == "FOUND").count()
n_flag = flags.agg(F.sum("flag_llama")).first()[0]

with mlflow.start_run(run_name="spark_aggregations"):
    mlflow.log_params({"cases": cases.count(), "engine": "PySpark on Databricks", "tables": "silver_* and gold_* Delta tables"})
    mlflow.log_metrics({"citations_total": total, "reporter_citations": rep_total,
                        "reporter_found_rate": rep_found / rep_total,
                        "wl_lexis_citations": total - rep_total,
                        "not_found_flagged_by_llama": n_flag})
print("logged. reporter found rate:", round(rep_found / rep_total, 3))
