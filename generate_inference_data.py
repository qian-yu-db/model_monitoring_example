# Databricks notebook source
# MAGIC %md
# MAGIC # Generate Synthetic Inference Data for Model Monitoring
# MAGIC
# MAGIC Generates a processed inference table with 24 months of churn model predictions.
# MAGIC - ~7,000 rows per month (~168K total)
# MAGIC - Realistic distributions matching telco churn dataset
# MAGIC - Gradual feature drift in later months
# MAGIC - Delayed ground truth labels for recent months

# COMMAND ----------

# MAGIC %md
# MAGIC ## Configuration
# MAGIC Update the catalog and schema below to match your environment.

# COMMAND ----------

TARGET_CATALOG = "fins_genai"
TARGET_SCHEMA = "classic_ml"
TARGET_TABLE = "advanced_churn_inference_synthetic"
ROWS_PER_MONTH = 7000
NUM_MONTHS = 24
LABEL_MISSING_MONTHS = 3  # Recent N months have ~90% null labels
SEED = 42

# COMMAND ----------

# MAGIC %md
# MAGIC ## Helper Functions

# COMMAND ----------

import random
import string
from datetime import datetime, timedelta

from dateutil.relativedelta import relativedelta

random.seed(SEED)

END_DATE = datetime(2026, 3, 1)
MODEL_NAME = f"{TARGET_CATALOG}.{TARGET_SCHEMA}.advanced_mlops_churn"


def random_customer_id() -> str:
    digits = "".join(random.choices(string.digits, k=4))
    letters = "".join(random.choices(string.ascii_uppercase, k=5))
    return f"{digits}-{letters}"


def weighted_choice(options: list, weights: list) -> str:
    return random.choices(options, weights=weights, k=1)[0]

# COMMAND ----------

# MAGIC %md
# MAGIC ## Data Generation Logic
# MAGIC
# MAGIC Each month generates rows with:
# MAGIC - **Drift**: Last 8 months see gradual shifts in internet_service, contract type, charges, and churn rate
# MAGIC - **Model version**: Switches from v1 to v2 at month 18
# MAGIC - **Ground truth**: Full labels for older months, ~90% null for the most recent 3 months

# COMMAND ----------

def generate_month_data(month_start, month_index, num_months, customer_pool):
    rows = []
    drift_onset = num_months - 8
    drift_factor = max(0.0, (month_index - drift_onset) / 8.0) if month_index >= drift_onset else 0.0
    model_version = "1" if month_index < 18 else "2"
    inference_ts = month_start.replace(hour=8, minute=0, second=0)

    for _ in range(ROWS_PER_MONTH):
        cid = random.choice(customer_pool)
        tx_offset = random.uniform(0, 28 * 24 * 3600)
        transaction_ts = month_start + timedelta(seconds=tx_offset)

        gender = weighted_choice(["Female", "Male"], [0.50, 0.50])
        senior_citizen = weighted_choice(["No", "Yes"], [0.85, 0.15])
        partner = weighted_choice(["Yes", "No"], [0.50, 0.50])
        dependents = weighted_choice(["No", "Yes"], [0.70, 0.30])

        base_tenure = random.gauss(36, 20)
        base_tenure = max(0, min(72, base_tenure + month_index * 0.3))
        tenure = round(base_tenure)

        phone_service = weighted_choice(["No", "Yes"], [0.90, 0.10])
        if phone_service == "No":
            multiple_lines = "No phone service"
        else:
            multiple_lines = weighted_choice(["No", "Yes"], [0.50, 0.50])

        fiber_w = 0.50 + drift_factor * 0.15
        dsl_w = 0.30 - drift_factor * 0.10
        no_w = 0.20 - drift_factor * 0.05
        internet_service = weighted_choice(["Fiber optic", "DSL", "No"], [fiber_w, dsl_w, no_w])

        if internet_service == "No":
            online_security = online_backup = device_protection = "No internet service"
            tech_support = streaming_tv = streaming_movies = "No internet service"
        else:
            online_security = weighted_choice(["No", "Yes"], [0.50, 0.50])
            online_backup = weighted_choice(["Yes", "No"], [0.50, 0.50])
            device_protection = weighted_choice(["No", "Yes"], [0.50, 0.50])
            tech_support = weighted_choice(["No", "Yes"], [0.50, 0.50])
            streaming_tv = weighted_choice(["No", "Yes"], [0.50, 0.50])
            streaming_movies = weighted_choice(["No", "Yes"], [0.50, 0.50])

        mtm_w = 0.50 + drift_factor * 0.15
        oy_w = 0.25 - drift_factor * 0.07
        ty_w = 0.25 - drift_factor * 0.08
        contract = weighted_choice(["Month-to-month", "One year", "Two year"], [mtm_w, oy_w, ty_w])

        paperless_billing = weighted_choice(["No", "Yes"], [0.60, 0.40])
        payment_method = weighted_choice(
            ["Electronic check", "Mailed check", "Credit card (automatic)", "Bank transfer (automatic)"],
            [0.40, 0.20, 0.20, 0.20],
        )

        svc_count = sum(
            1 for s in [online_security, online_backup, device_protection, tech_support, streaming_tv, streaming_movies]
            if s == "Yes"
        )
        base_charge = 20 + svc_count * 12 + random.gauss(0, 5)
        if internet_service == "Fiber optic":
            base_charge += 15
        elif internet_service == "DSL":
            base_charge += 5
        base_charge += drift_factor * 8
        monthly_charges = round(max(18, min(118, base_charge)), 2)

        total_charges = round(monthly_charges * tenure + random.gauss(0, 50), 2)
        total_charges = max(0, min(8680, total_charges))

        num_optional_services = float(svc_count)
        avg_price_increase = round(random.gauss(0, 3) + drift_factor * 5, 2)
        avg_price_increase = max(-19, min(121, avg_price_increase))

        churn_prob = 0.30 + drift_factor * 0.15
        if tenure > 50:
            churn_prob -= 0.10
        if contract == "Two year":
            churn_prob -= 0.15
        if contract == "Month-to-month":
            churn_prob += 0.10
        churn_prob = max(0.05, min(0.85, churn_prob))
        prediction = "Yes" if random.random() < churn_prob else "No"

        months_from_end = num_months - 1 - month_index
        if months_from_end >= LABEL_MISSING_MONTHS:
            churn_label = prediction if random.random() < 0.80 else ("No" if prediction == "Yes" else "Yes")
        else:
            if random.random() < 0.10:
                churn_label = prediction if random.random() < 0.80 else ("No" if prediction == "Yes" else "Yes")
            else:
                churn_label = None

        rows.append({
            "customer_id": cid, "transaction_ts": transaction_ts,
            "gender": gender, "senior_citizen": senior_citizen,
            "partner": partner, "dependents": dependents, "tenure": float(tenure),
            "phone_service": phone_service, "multiple_lines": multiple_lines,
            "internet_service": internet_service, "online_security": online_security,
            "online_backup": online_backup, "device_protection": device_protection,
            "tech_support": tech_support, "streaming_tv": streaming_tv,
            "streaming_movies": streaming_movies, "contract": contract,
            "paperless_billing": paperless_billing, "payment_method": payment_method,
            "monthly_charges": monthly_charges, "total_charges": total_charges,
            "num_optional_services": num_optional_services,
            "avg_price_increase": float(avg_price_increase),
            "prediction": prediction, "model_version": model_version,
            "inference_timestamp": inference_ts, "churn": churn_label,
            "model_name": MODEL_NAME,
        })
    return rows

# COMMAND ----------

# MAGIC %md
# MAGIC ## Generate Data

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.sql.types import (
    DoubleType, FloatType, StringType, StructField, StructType, TimestampType,
)

customer_pool = [random_customer_id() for _ in range(10000)]

all_rows = []
for i in range(NUM_MONTHS):
    month_start = END_DATE - relativedelta(months=NUM_MONTHS - i)
    print(f"Generating month {i+1}/{NUM_MONTHS}: {month_start.strftime('%Y-%m')}")
    all_rows.extend(generate_month_data(month_start, i, NUM_MONTHS, customer_pool))

print(f"Total rows generated: {len(all_rows)}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Write to Delta Table

# COMMAND ----------

schema = StructType([
    StructField("customer_id", StringType()),
    StructField("transaction_ts", TimestampType()),
    StructField("gender", StringType()),
    StructField("senior_citizen", StringType()),
    StructField("partner", StringType()),
    StructField("dependents", StringType()),
    StructField("tenure", DoubleType()),
    StructField("phone_service", StringType()),
    StructField("multiple_lines", StringType()),
    StructField("internet_service", StringType()),
    StructField("online_security", StringType()),
    StructField("online_backup", StringType()),
    StructField("device_protection", StringType()),
    StructField("tech_support", StringType()),
    StructField("streaming_tv", StringType()),
    StructField("streaming_movies", StringType()),
    StructField("contract", StringType()),
    StructField("paperless_billing", StringType()),
    StructField("payment_method", StringType()),
    StructField("monthly_charges", DoubleType()),
    StructField("total_charges", DoubleType()),
    StructField("num_optional_services", DoubleType()),
    StructField("avg_price_increase", FloatType()),
    StructField("prediction", StringType()),
    StructField("model_version", StringType()),
    StructField("inference_timestamp", TimestampType()),
    StructField("churn", StringType()),
    StructField("model_name", StringType()),
])

df = spark.createDataFrame(all_rows, schema=schema)

full_table = f"{TARGET_CATALOG}.{TARGET_SCHEMA}.{TARGET_TABLE}"
print(f"Writing to {full_table} ...")
df.write.mode("overwrite").saveAsTable(full_table)
print("Done.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Validation

# COMMAND ----------

result = spark.table(full_table)
print(f"Row count: {result.count()}")
display(
    result
    .groupBy(F.date_format("inference_timestamp", "yyyy-MM").alias("month"))
    .count()
    .orderBy("month")
)
