from __future__ import annotations

from pathlib import Path
import argparse
import yaml
import numpy as np
import pandas as pd
import sys

# allow importing the local db_integration when script is executed directly
sys.path.append(str(Path(__file__).resolve().parent))
import db_integration as dbi  # type: ignore


NUMERIC_AGGREGATIONS = {
    "SK_ID_BUREAU": ["count"],
    "DAYS_CREDIT": ["min", "max", "mean"],
    "CREDIT_DAY_OVERDUE": ["max", "mean"],
    "DAYS_CREDIT_ENDDATE": ["min", "max", "mean"],
    "DAYS_ENDDATE_FACT": ["min", "max", "mean"],
    "AMT_CREDIT_MAX_OVERDUE": ["max", "mean"],
    "CNT_CREDIT_PROLONG": ["sum", "mean"],
    "AMT_CREDIT_SUM": ["sum", "mean", "max"],
    "AMT_CREDIT_SUM_DEBT": ["sum", "mean", "max"],
    "AMT_CREDIT_SUM_LIMIT": ["sum", "mean"],
    "AMT_CREDIT_SUM_OVERDUE": ["sum", "mean", "max"],
    "DAYS_CREDIT_UPDATE": ["min", "max", "mean"],
    "AMT_ANNUITY": ["sum", "mean", "max"],
    "DEBT_CREDIT_RATIO": ["mean", "max"],
    "OVERDUE_CREDIT_RATIO": ["mean", "max"],
    "IS_ACTIVE": ["sum", "mean"],
    "IS_CLOSED": ["sum", "mean"],
    "IS_BAD_DEBT": ["sum", "mean"],
}


def load_config(config_path: str = "DataPipeline/config.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def safe_divide(a: pd.Series, b: pd.Series) -> pd.Series:
    return a / b.replace(0, np.nan)


def create_application_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    out["CREDIT_INCOME_RATIO"] = safe_divide(out["AMT_CREDIT"], out["AMT_INCOME_TOTAL"])
    out["ANNUITY_INCOME_RATIO"] = safe_divide(out["AMT_ANNUITY"], out["AMT_INCOME_TOTAL"])
    out["CREDIT_ANNUITY_RATIO"] = safe_divide(out["AMT_CREDIT"], out["AMT_ANNUITY"])
    out["CREDIT_GOODS_RATIO"] = safe_divide(out["AMT_CREDIT"], out["AMT_GOODS_PRICE"])
    out["DOWN_PAYMENT_VALUE"] = out["AMT_GOODS_PRICE"] - out["AMT_CREDIT"]
    out["AGE_YEARS"] = -out["DAYS_BIRTH"] / 365.25

    employed_days = out["DAYS_EMPLOYED"].replace(365243, np.nan)
    out["EMPLOYED_YEARS"] = -employed_days / 365.25
    out["EMPLOYED_AGE_RATIO"] = safe_divide(out["EMPLOYED_YEARS"], out["AGE_YEARS"])

    out.replace([np.inf, -np.inf], np.nan, inplace=True)
    return out


def create_bureau_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    out["DEBT_CREDIT_RATIO"] = safe_divide(out["AMT_CREDIT_SUM_DEBT"], out["AMT_CREDIT_SUM"])
    out["OVERDUE_CREDIT_RATIO"] = safe_divide(out["AMT_CREDIT_SUM_OVERDUE"], out["AMT_CREDIT_SUM"])

    out["IS_ACTIVE"] = out["CREDIT_ACTIVE"].eq("Active").astype(int)
    out["IS_CLOSED"] = out["CREDIT_ACTIVE"].eq("Closed").astype(int)
    out["IS_BAD_DEBT"] = out["CREDIT_ACTIVE"].eq("Bad debt").astype(int)

    out.replace([np.inf, -np.inf], np.nan, inplace=True)
    return out


def aggregate_bureau_by_customer(df: pd.DataFrame, top_credit_types_n: int = 10) -> pd.DataFrame:
    aggregation_map = {
        col: funcs
        for col, funcs in NUMERIC_AGGREGATIONS.items()
        if col in df.columns
    }

    bureau_agg = df.groupby("SK_ID_CURR").agg(aggregation_map)
    bureau_agg.columns = [
        "BUREAU_" + "_".join(col).upper()
        for col in bureau_agg.columns.to_flat_index()
    ]
    bureau_agg = bureau_agg.reset_index()

    status_counts = pd.crosstab(df["SK_ID_CURR"], df["CREDIT_ACTIVE"])
    status_counts.columns = [
        "BUREAU_STATUS_" + str(col).upper().replace(" ", "_") + "_COUNT"
        for col in status_counts.columns
    ]
    status_counts = status_counts.reset_index()

    top_credit_types = df["CREDIT_TYPE"].value_counts().head(top_credit_types_n).index
    type_filtered = df.loc[df["CREDIT_TYPE"].isin(top_credit_types), ["SK_ID_CURR", "CREDIT_TYPE"]]
    type_counts = pd.crosstab(type_filtered["SK_ID_CURR"], type_filtered["CREDIT_TYPE"])
    type_counts.columns = [
        "BUREAU_TYPE_"
        + str(col).upper().replace(" ", "_").replace("/", "_")
        + "_COUNT"
        for col in type_counts.columns
    ]
    type_counts = type_counts.reset_index()

    bureau_customer = bureau_agg.merge(status_counts, on="SK_ID_CURR", how="left")
    bureau_customer = bureau_customer.merge(type_counts, on="SK_ID_CURR", how="left")

    count_cols = [c for c in bureau_customer.columns if c.endswith("_COUNT") or c.endswith("_SUM")]
    if count_cols:
        bureau_customer[count_cols] = bureau_customer[count_cols].fillna(0)

    return bureau_customer


def build_clean_data(application: pd.DataFrame, bureau: pd.DataFrame, top_credit_types_n: int = 10) -> pd.DataFrame:
    application_features = create_application_features(application)
    bureau_features = create_bureau_features(bureau)
    bureau_customer = aggregate_bureau_by_customer(bureau_features, top_credit_types_n=top_credit_types_n)

    clean_data = application_features.merge(
        bureau_customer,
        on="SK_ID_CURR",
        how="left",
        validate="one_to_one",
    )

    return clean_data


def run_sanitization(config_path: str = "DataPipeline/config.yaml") -> pd.DataFrame:
    cfg = load_config(config_path)
    top_credit_types_n = int(cfg.get("bureau", {}).get("top_credit_types_n", 10))

    tables = cfg.get("database", {}).get("tables", {})
    application_table = tables.get("application_train", "application_train")
    bureau_table = tables.get("bureau", "bureau")
    clean_data_table = tables.get("clean_data", "clean_data")

    application = dbi.read_table(application_table)
    bureau = dbi.read_table(bureau_table)

    clean_data = build_clean_data(application, bureau, top_credit_types_n=top_credit_types_n)

    dbi.write_dataframe(clean_data, clean_data_table, if_exists="refresh")

    print(f"application_train (origem configurada: {application_table}): {application.shape}")
    print(f"bureau (origem configurada: {bureau_table}): {bureau.shape}")
    print(f"clean_data salvo no destino configurado: {clean_data_table}")
    print(f"clean_data shape: {clean_data.shape}")
    print(f"linhas preservadas: {len(clean_data) == len(application)}")
    print(f"ids únicos preservados: {clean_data['SK_ID_CURR'].nunique() == application['SK_ID_CURR'].nunique()}")

    return clean_data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Gera clean_data no banco a partir das tabelas configuradas")
    parser.add_argument("--config", default="DataPipeline/config.yaml", help="Caminho da configuração YAML")
    args = parser.parse_args()
    run_sanitization(config_path=args.config)
