# Databricks notebook source
# MAGIC %md
# MAGIC # Custom Model Monitoring Metrics
# MAGIC Computes profile and drift metrics for the churn inference table over the full 24-month history.
# MAGIC No 30-day lookback limitation.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Configuration

# COMMAND ----------

CATALOG = "fins_genai"
SCHEMA = "classic_ml"
SOURCE_TABLE = f"{CATALOG}.{SCHEMA}.advanced_churn_inference_synthetic"
PROFILE_TABLE = f"{CATALOG}.{SCHEMA}.churn_monitoring_profile_metrics"
DRIFT_TABLE = f"{CATALOG}.{SCHEMA}.churn_monitoring_drift_metrics"
MODEL_PERF_TABLE = f"{CATALOG}.{SCHEMA}.churn_monitoring_model_performance"

TIMESTAMP_COL = "inference_timestamp"
PREDICTION_COL = "prediction"
LABEL_COL = "churn"
MODEL_ID_COL = "model_version"

NUMERIC_COLS = ["tenure", "monthly_charges", "total_charges", "num_optional_services", "avg_price_increase"]
CATEGORICAL_COLS = [
    "gender", "senior_citizen", "partner", "dependents", "phone_service",
    "multiple_lines", "internet_service", "online_security", "online_backup",
    "device_protection", "tech_support", "streaming_tv", "streaming_movies",
    "contract", "paperless_billing", "payment_method",
]

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Profile Metrics — Numeric Columns

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType

df = spark.table(SOURCE_TABLE)

# Add month window column
df = df.withColumn("window_month", F.date_trunc("month", F.col(TIMESTAMP_COL)))

# Numeric profile metrics: per month, per column
numeric_metrics_list = []
for col_name in NUMERIC_COLS:
    col_metrics = (
        df.groupBy("window_month", MODEL_ID_COL)
        .agg(
            F.lit(col_name).alias("column_name"),
            F.lit("numeric").alias("data_type"),
            F.count(col_name).alias("total_count"),
            F.count(F.when(F.col(col_name).isNull(), 1)).alias("num_nulls"),
            F.round(F.avg(col_name), 4).alias("avg_value"),
            F.round(F.stddev(col_name), 4).alias("stddev_value"),
            F.round(F.min(col_name), 4).alias("min_value"),
            F.round(F.max(col_name), 4).alias("max_value"),
            F.round(F.percentile_approx(col_name, 0.25), 4).alias("p25"),
            F.round(F.percentile_approx(col_name, 0.5), 4).alias("median_value"),
            F.round(F.percentile_approx(col_name, 0.75), 4).alias("p75"),
            F.countDistinct(col_name).alias("distinct_count"),
            F.count(F.when(F.col(col_name) == 0, 1)).alias("num_zeros"),
        )
    )
    numeric_metrics_list.append(col_metrics)

numeric_profile = numeric_metrics_list[0]
for m in numeric_metrics_list[1:]:
    numeric_profile = numeric_profile.unionByName(m)

numeric_profile = numeric_profile.withColumn(
    "percent_null", F.round(F.col("num_nulls") / F.col("total_count") * 100, 2)
)

display(numeric_profile.orderBy("window_month", "column_name"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Profile Metrics — Categorical Columns

# COMMAND ----------

# Categorical profile: per month, per column with value distribution
cat_metrics_list = []
for col_name in CATEGORICAL_COLS:
    col_metrics = (
        df.groupBy("window_month", MODEL_ID_COL)
        .agg(
            F.lit(col_name).alias("column_name"),
            F.lit("categorical").alias("data_type"),
            F.count(col_name).alias("total_count"),
            F.count(F.when(F.col(col_name).isNull(), 1)).alias("num_nulls"),
            F.countDistinct(col_name).alias("distinct_count"),
            # Store value counts as a map
            F.to_json(
                F.map_from_entries(
                    F.collect_list(F.struct("dummy_key", "dummy_val"))
                )
            ).alias("avg_value"),  # placeholder, will be overwritten
        )
    )
    cat_metrics_list.append(col_metrics)

# Simpler approach: get value counts as JSON per month/column
cat_profile_list = []
for col_name in CATEGORICAL_COLS:
    value_counts = (
        df.groupBy("window_month", MODEL_ID_COL, F.col(col_name).alias("cat_value"))
        .agg(F.count("*").alias("cnt"))
    )
    value_counts_json = (
        value_counts.groupBy("window_month", MODEL_ID_COL)
        .agg(
            F.lit(col_name).alias("column_name"),
            F.lit("categorical").alias("data_type"),
            F.sum("cnt").alias("total_count"),
            F.to_json(F.map_from_entries(F.collect_list(F.struct("cat_value", "cnt")))).alias("value_distribution"),
            F.countDistinct("cat_value").alias("distinct_count"),
        )
    )
    cat_profile_list.append(value_counts_json)

cat_profile = cat_profile_list[0]
for m in cat_profile_list[1:]:
    cat_profile = cat_profile.unionByName(m)

cat_profile = cat_profile.withColumn("num_nulls", F.lit(0))
cat_profile = cat_profile.withColumn("percent_null", F.lit(0.0))

display(cat_profile.orderBy("window_month", "column_name"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Save Combined Profile Metrics

# COMMAND ----------

# Align schemas and combine
numeric_final = (
    numeric_profile
    .withColumn("value_distribution", F.lit(None).cast("string"))
    .select(
        "window_month", MODEL_ID_COL, "column_name", "data_type",
        "total_count", "num_nulls", "percent_null", "distinct_count",
        "avg_value", "stddev_value", "min_value", "max_value",
        "p25", "median_value", "p75", "num_zeros", "value_distribution",
    )
)

cat_final = (
    cat_profile
    .withColumn("avg_value", F.lit(None).cast("double"))
    .withColumn("stddev_value", F.lit(None).cast("double"))
    .withColumn("min_value", F.lit(None).cast("double"))
    .withColumn("max_value", F.lit(None).cast("double"))
    .withColumn("p25", F.lit(None).cast("double"))
    .withColumn("median_value", F.lit(None).cast("double"))
    .withColumn("p75", F.lit(None).cast("double"))
    .withColumn("num_zeros", F.lit(None).cast("long"))
    .select(
        "window_month", MODEL_ID_COL, "column_name", "data_type",
        "total_count", "num_nulls", "percent_null", "distinct_count",
        "avg_value", "stddev_value", "min_value", "max_value",
        "p25", "median_value", "p75", "num_zeros", "value_distribution",
    )
)

profile_metrics = numeric_final.unionByName(cat_final)
profile_metrics.write.mode("overwrite").saveAsTable(PROFILE_TABLE)
print(f"Profile metrics saved to {PROFILE_TABLE}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Drift Metrics — Numeric (PSI + KS Statistic)

# COMMAND ----------

import numpy as np
from pyspark.sql.types import StructType, StructField, StringType, DoubleType, TimestampType, IntegerType

# Collect numeric distributions per month for drift computation
def compute_numeric_drift(spark_df, col_name, timestamp_col, model_id_col, n_bins=10):
    """Compute PSI and approximate KS statistic between consecutive months."""
    from pyspark.sql import Window

    # Get monthly histograms
    monthly_data = (
        spark_df
        .select("window_month", model_id_col, F.col(col_name).cast("double").alias("val"))
        .filter(F.col("val").isNotNull())
    )

    # Get global min/max for consistent binning
    bounds = monthly_data.agg(F.min("val"), F.max("val")).collect()[0]
    global_min, global_max = bounds[0], bounds[1]
    if global_min == global_max:
        global_max = global_min + 1

    bin_edges = [global_min + i * (global_max - global_min) / n_bins for i in range(n_bins + 1)]

    # Assign bins
    bin_expr = F.lit(n_bins - 1)  # default to last bin
    for i in range(n_bins - 1, -1, -1):
        bin_expr = F.when(F.col("val") < F.lit(bin_edges[i + 1]), F.lit(i)).otherwise(bin_expr)

    monthly_data = monthly_data.withColumn("bin_idx", bin_expr)

    # Count per bin per month
    bin_counts = (
        monthly_data
        .groupBy("window_month", model_id_col, "bin_idx")
        .agg(F.count("*").alias("bin_count"))
    )

    month_totals = (
        monthly_data
        .groupBy("window_month", model_id_col)
        .agg(F.count("*").alias("month_total"))
    )

    bin_fractions = (
        bin_counts.join(month_totals, ["window_month", model_id_col])
        .withColumn("fraction", F.col("bin_count") / F.col("month_total"))
    )

    # Collect to driver for consecutive comparison
    pdf = bin_fractions.toPandas().sort_values(["window_month", "bin_idx"])

    months = sorted(pdf["window_month"].unique())
    results = []

    for i in range(1, len(months)):
        prev_month = months[i - 1]
        curr_month = months[i]

        prev_data = pdf[pdf["window_month"] == prev_month].set_index("bin_idx")["fraction"]
        curr_data = pdf[pdf["window_month"] == curr_month].set_index("bin_idx")["fraction"]

        # Fill missing bins with small epsilon
        eps = 1e-6
        prev_dist = np.array([prev_data.get(b, eps) for b in range(n_bins)])
        curr_dist = np.array([curr_data.get(b, eps) for b in range(n_bins)])

        # Normalize
        prev_dist = prev_dist / prev_dist.sum()
        curr_dist = curr_dist / curr_dist.sum()

        # PSI
        psi = np.sum((curr_dist - prev_dist) * np.log(curr_dist / prev_dist))

        # Approximate KS statistic from CDFs
        prev_cdf = np.cumsum(prev_dist)
        curr_cdf = np.cumsum(curr_dist)
        ks_stat = float(np.max(np.abs(curr_cdf - prev_cdf)))

        # Wasserstein (1D, from CDFs)
        wasserstein = float(np.sum(np.abs(curr_cdf - prev_cdf)) * (global_max - global_min) / n_bins)

        # Get model version from current month
        mv = pdf[pdf["window_month"] == curr_month][model_id_col].iloc[0]

        results.append({
            "window_month": curr_month,
            "prev_window_month": prev_month,
            model_id_col: str(mv),
            "column_name": col_name,
            "data_type": "numeric",
            "drift_type": "CONSECUTIVE",
            "psi": round(float(psi), 6),
            "ks_statistic": round(ks_stat, 6),
            "wasserstein_distance": round(wasserstein, 4),
        })

    return results


all_numeric_drift = []
for col_name in NUMERIC_COLS:
    print(f"Computing drift for {col_name}...")
    drift_rows = compute_numeric_drift(df, col_name, TIMESTAMP_COL, MODEL_ID_COL)
    all_numeric_drift.extend(drift_rows)

print(f"Total numeric drift rows: {len(all_numeric_drift)}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Drift Metrics — Categorical (JS Distance + Chi-Squared)

# COMMAND ----------

from scipy import stats as scipy_stats

def compute_categorical_drift(spark_df, col_name, model_id_col):
    """Compute Jensen-Shannon distance and chi-squared between consecutive months."""
    value_counts = (
        spark_df
        .filter(F.col(col_name).isNotNull())
        .groupBy("window_month", model_id_col, F.col(col_name).alias("cat_value"))
        .agg(F.count("*").alias("cnt"))
    ).toPandas()

    months = sorted(value_counts["window_month"].unique())
    all_values = sorted(value_counts["cat_value"].unique())
    results = []

    for i in range(1, len(months)):
        prev_month = months[i - 1]
        curr_month = months[i]

        prev = value_counts[value_counts["window_month"] == prev_month].set_index("cat_value")["cnt"]
        curr = value_counts[value_counts["window_month"] == curr_month].set_index("cat_value")["cnt"]

        eps = 1e-6
        prev_dist = np.array([prev.get(v, eps) for v in all_values], dtype=float)
        curr_dist = np.array([curr.get(v, eps) for v in all_values], dtype=float)

        prev_prob = prev_dist / prev_dist.sum()
        curr_prob = curr_dist / curr_dist.sum()

        # Jensen-Shannon distance
        m = 0.5 * (prev_prob + curr_prob)
        js_div = 0.5 * np.sum(prev_prob * np.log(prev_prob / m)) + 0.5 * np.sum(curr_prob * np.log(curr_prob / m))
        js_distance = float(np.sqrt(js_div))

        # Total variation distance
        tv_distance = float(0.5 * np.sum(np.abs(curr_prob - prev_prob)))

        # Chi-squared test
        chi2, chi2_pvalue = scipy_stats.chisquare(curr_dist, f_exp=prev_dist * curr_dist.sum() / prev_dist.sum())

        mv = value_counts[value_counts["window_month"] == curr_month][model_id_col].iloc[0]

        results.append({
            "window_month": curr_month,
            "prev_window_month": prev_month,
            model_id_col: str(mv),
            "column_name": col_name,
            "data_type": "categorical",
            "drift_type": "CONSECUTIVE",
            "js_distance": round(js_distance, 6),
            "tv_distance": round(tv_distance, 6),
            "chi2_statistic": round(float(chi2), 4),
            "chi2_pvalue": round(float(chi2_pvalue), 6),
        })

    return results


all_cat_drift = []
for col_name in CATEGORICAL_COLS:
    print(f"Computing drift for {col_name}...")
    drift_rows = compute_categorical_drift(df, col_name, MODEL_ID_COL)
    all_cat_drift.extend(drift_rows)

print(f"Total categorical drift rows: {len(all_cat_drift)}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Save Combined Drift Metrics

# COMMAND ----------

import pandas as pd

# Numeric drift
numeric_drift_pdf = pd.DataFrame(all_numeric_drift)
numeric_drift_pdf["js_distance"] = None
numeric_drift_pdf["tv_distance"] = None
numeric_drift_pdf["chi2_statistic"] = None
numeric_drift_pdf["chi2_pvalue"] = None

# Categorical drift
cat_drift_pdf = pd.DataFrame(all_cat_drift)
cat_drift_pdf["psi"] = None
cat_drift_pdf["ks_statistic"] = None
cat_drift_pdf["wasserstein_distance"] = None

# Combine
cols_order = [
    "window_month", "prev_window_month", MODEL_ID_COL, "column_name", "data_type",
    "drift_type", "psi", "ks_statistic", "wasserstein_distance",
    "js_distance", "tv_distance", "chi2_statistic", "chi2_pvalue",
]
combined_drift_pdf = pd.concat([numeric_drift_pdf[cols_order], cat_drift_pdf[cols_order]], ignore_index=True)

drift_metrics_df = spark.createDataFrame(combined_drift_pdf)
drift_metrics_df.write.mode("overwrite").saveAsTable(DRIFT_TABLE)
print(f"Drift metrics saved to {DRIFT_TABLE}")

display(drift_metrics_df.orderBy("window_month", "column_name"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Model Performance Metrics (per month)

# COMMAND ----------

# Filter to rows with labels
labeled_df = df.filter(F.col(LABEL_COL).isNotNull())

# Compute confusion matrix components per month
model_perf = (
    labeled_df
    .groupBy("window_month", MODEL_ID_COL)
    .agg(
        F.count("*").alias("total_labeled"),
        F.sum(F.when((F.col(PREDICTION_COL) == "Yes") & (F.col(LABEL_COL) == "Yes"), 1).otherwise(0)).alias("tp"),
        F.sum(F.when((F.col(PREDICTION_COL) == "Yes") & (F.col(LABEL_COL) == "No"), 1).otherwise(0)).alias("fp"),
        F.sum(F.when((F.col(PREDICTION_COL) == "No") & (F.col(LABEL_COL) == "Yes"), 1).otherwise(0)).alias("fn"),
        F.sum(F.when((F.col(PREDICTION_COL) == "No") & (F.col(LABEL_COL) == "No"), 1).otherwise(0)).alias("tn"),
        # Prediction distribution
        F.sum(F.when(F.col(PREDICTION_COL) == "Yes", 1).otherwise(0)).alias("predicted_churn_count"),
        F.sum(F.when(F.col(LABEL_COL) == "Yes", 1).otherwise(0)).alias("actual_churn_count"),
        # Label coverage
        F.count(F.when(F.col(LABEL_COL).isNotNull(), 1)).alias("label_count"),
    )
)

# Derive classification metrics
model_perf = (
    model_perf
    .withColumn("accuracy", F.round((F.col("tp") + F.col("tn")) / F.col("total_labeled"), 4))
    .withColumn("precision", F.round(
        F.when(F.col("tp") + F.col("fp") > 0, F.col("tp") / (F.col("tp") + F.col("fp"))).otherwise(0), 4
    ))
    .withColumn("recall", F.round(
        F.when(F.col("tp") + F.col("fn") > 0, F.col("tp") / (F.col("tp") + F.col("fn"))).otherwise(0), 4
    ))
    .withColumn("f1_score", F.round(
        F.when(
            (F.col("precision") + F.col("recall")) > 0,
            2 * F.col("precision") * F.col("recall") / (F.col("precision") + F.col("recall"))
        ).otherwise(0), 4
    ))
    .withColumn("predicted_churn_rate", F.round(F.col("predicted_churn_count") / F.col("total_labeled"), 4))
    .withColumn("actual_churn_rate", F.round(F.col("actual_churn_count") / F.col("total_labeled"), 4))
)

model_perf.write.mode("overwrite").saveAsTable(MODEL_PERF_TABLE)
print(f"Model performance saved to {MODEL_PERF_TABLE}")

display(model_perf.orderBy("window_month"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 8. Summary View — Top Drifting Features

# COMMAND ----------

# Show the latest month's top drifters
latest_drift = spark.table(DRIFT_TABLE)

# Numeric: rank by PSI
print("=== Top Numeric Feature Drift (latest month) ===")
display(
    latest_drift
    .filter(F.col("data_type") == "numeric")
    .orderBy(F.col("window_month").desc(), F.col("psi").desc())
    .limit(20)
)

# Categorical: rank by JS distance
print("=== Top Categorical Feature Drift (latest month) ===")
display(
    latest_drift
    .filter(F.col("data_type") == "categorical")
    .orderBy(F.col("window_month").desc(), F.col("js_distance").desc())
    .limit(20)
)
