from __future__ import annotations

from pathlib import Path
import argparse
import re
import yaml
import pandas as pd
import sys
from sqlalchemy import text

# allow importing the local db_integration when script is executed directly
sys.path.append(str(Path(__file__).resolve().parent))
import db_integration as dbi  # type: ignore


NUMERIC_AGGREGATIONS = [
    ('COUNT(b."SK_ID_BUREAU")', "BUREAU_SK_ID_BUREAU_COUNT", True),
    ('MIN(b."DAYS_CREDIT")', "BUREAU_DAYS_CREDIT_MIN", False),
    ('MAX(b."DAYS_CREDIT")', "BUREAU_DAYS_CREDIT_MAX", False),
    ('AVG(b."DAYS_CREDIT")', "BUREAU_DAYS_CREDIT_MEAN", False),
    ('MAX(b."CREDIT_DAY_OVERDUE")', "BUREAU_CREDIT_DAY_OVERDUE_MAX", False),
    ('AVG(b."CREDIT_DAY_OVERDUE")', "BUREAU_CREDIT_DAY_OVERDUE_MEAN", False),
    ('MIN(b."DAYS_CREDIT_ENDDATE")', "BUREAU_DAYS_CREDIT_ENDDATE_MIN", False),
    ('MAX(b."DAYS_CREDIT_ENDDATE")', "BUREAU_DAYS_CREDIT_ENDDATE_MAX", False),
    ('AVG(b."DAYS_CREDIT_ENDDATE")', "BUREAU_DAYS_CREDIT_ENDDATE_MEAN", False),
    ('MIN(b."DAYS_ENDDATE_FACT")', "BUREAU_DAYS_ENDDATE_FACT_MIN", False),
    ('MAX(b."DAYS_ENDDATE_FACT")', "BUREAU_DAYS_ENDDATE_FACT_MAX", False),
    ('AVG(b."DAYS_ENDDATE_FACT")', "BUREAU_DAYS_ENDDATE_FACT_MEAN", False),
    ('MAX(b."AMT_CREDIT_MAX_OVERDUE")', "BUREAU_AMT_CREDIT_MAX_OVERDUE_MAX", False),
    ('AVG(b."AMT_CREDIT_MAX_OVERDUE")', "BUREAU_AMT_CREDIT_MAX_OVERDUE_MEAN", False),
    ('SUM(b."CNT_CREDIT_PROLONG")', "BUREAU_CNT_CREDIT_PROLONG_SUM", True),
    ('AVG(b."CNT_CREDIT_PROLONG")', "BUREAU_CNT_CREDIT_PROLONG_MEAN", False),
    ('SUM(b."AMT_CREDIT_SUM")', "BUREAU_AMT_CREDIT_SUM_SUM", True),
    ('AVG(b."AMT_CREDIT_SUM")', "BUREAU_AMT_CREDIT_SUM_MEAN", False),
    ('MAX(b."AMT_CREDIT_SUM")', "BUREAU_AMT_CREDIT_SUM_MAX", False),
    ('SUM(b."AMT_CREDIT_SUM_DEBT")', "BUREAU_AMT_CREDIT_SUM_DEBT_SUM", True),
    ('AVG(b."AMT_CREDIT_SUM_DEBT")', "BUREAU_AMT_CREDIT_SUM_DEBT_MEAN", False),
    ('MAX(b."AMT_CREDIT_SUM_DEBT")', "BUREAU_AMT_CREDIT_SUM_DEBT_MAX", False),
    ('SUM(b."AMT_CREDIT_SUM_LIMIT")', "BUREAU_AMT_CREDIT_SUM_LIMIT_SUM", True),
    ('AVG(b."AMT_CREDIT_SUM_LIMIT")', "BUREAU_AMT_CREDIT_SUM_LIMIT_MEAN", False),
    ('SUM(b."AMT_CREDIT_SUM_OVERDUE")', "BUREAU_AMT_CREDIT_SUM_OVERDUE_SUM", True),
    ('AVG(b."AMT_CREDIT_SUM_OVERDUE")', "BUREAU_AMT_CREDIT_SUM_OVERDUE_MEAN", False),
    ('MAX(b."AMT_CREDIT_SUM_OVERDUE")', "BUREAU_AMT_CREDIT_SUM_OVERDUE_MAX", False),
    ('MIN(b."DAYS_CREDIT_UPDATE")', "BUREAU_DAYS_CREDIT_UPDATE_MIN", False),
    ('MAX(b."DAYS_CREDIT_UPDATE")', "BUREAU_DAYS_CREDIT_UPDATE_MAX", False),
    ('AVG(b."DAYS_CREDIT_UPDATE")', "BUREAU_DAYS_CREDIT_UPDATE_MEAN", False),
    ('SUM(b."AMT_ANNUITY")', "BUREAU_AMT_ANNUITY_SUM", True),
    ('AVG(b."AMT_ANNUITY")', "BUREAU_AMT_ANNUITY_MEAN", False),
    ('MAX(b."AMT_ANNUITY")', "BUREAU_AMT_ANNUITY_MAX", False),
    ('AVG(b."DEBT_CREDIT_RATIO")', "BUREAU_DEBT_CREDIT_RATIO_MEAN", False),
    ('MAX(b."DEBT_CREDIT_RATIO")', "BUREAU_DEBT_CREDIT_RATIO_MAX", False),
    ('AVG(b."OVERDUE_CREDIT_RATIO")', "BUREAU_OVERDUE_CREDIT_RATIO_MEAN", False),
    ('MAX(b."OVERDUE_CREDIT_RATIO")', "BUREAU_OVERDUE_CREDIT_RATIO_MAX", False),
    ('SUM(b."IS_ACTIVE")', "BUREAU_IS_ACTIVE_SUM", True),
    ('AVG(b."IS_ACTIVE")', "BUREAU_IS_ACTIVE_MEAN", False),
    ('SUM(b."IS_CLOSED")', "BUREAU_IS_CLOSED_SUM", True),
    ('AVG(b."IS_CLOSED")', "BUREAU_IS_CLOSED_MEAN", False),
    ('SUM(b."IS_BAD_DEBT")', "BUREAU_IS_BAD_DEBT_SUM", True),
    ('AVG(b."IS_BAD_DEBT")', "BUREAU_IS_BAD_DEBT_MEAN", False),
]


def load_config(config_path: str = "DataPipeline/config.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def _validate_identifier(name: str) -> str:
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
        raise ValueError(f"Identificador SQL inválido: {name}")
    return name


def _quote_identifier(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _normalize_credit_type_label(value: str) -> str:
    return str(value).upper().replace(" ", "_").replace("/", "_")


def _get_top_credit_types(bureau_table: str, top_credit_types_n: int) -> list[str]:
    engine = dbi.get_engine()
    sql = text(
        f"""
        SELECT "CREDIT_TYPE"
        FROM "{bureau_table}"
        WHERE "CREDIT_TYPE" IS NOT NULL
        GROUP BY "CREDIT_TYPE"
        ORDER BY COUNT(*) DESC
        LIMIT :top_n
        """
    )
    with engine.connect() as connection:
        rows = connection.execute(sql, {"top_n": top_credit_types_n}).fetchall()
    return [str(row[0]) for row in rows]


def _build_materialization_sql(
    application_table: str,
    bureau_table: str,
    clean_data_table: str,
    top_credit_types: list[str],
) -> tuple[str, dict]:
    aggregate_clauses = [f"{expr} AS {_quote_identifier(alias)}" for expr, alias, _ in NUMERIC_AGGREGATIONS]
    zero_fill_columns = [alias for _, alias, zero_fill in NUMERIC_AGGREGATIONS if zero_fill]

    status_aggregations = [
        ('SUM(CASE WHEN b."CREDIT_ACTIVE" = \'Active\' THEN 1 ELSE 0 END)', "BUREAU_STATUS_ACTIVE_COUNT"),
        ('SUM(CASE WHEN b."CREDIT_ACTIVE" = \'Closed\' THEN 1 ELSE 0 END)', "BUREAU_STATUS_CLOSED_COUNT"),
        ('SUM(CASE WHEN b."CREDIT_ACTIVE" = \'Bad debt\' THEN 1 ELSE 0 END)', "BUREAU_STATUS_BAD_DEBT_COUNT"),
    ]
    aggregate_clauses.extend([f"{expr} AS {_quote_identifier(alias)}" for expr, alias in status_aggregations])
    zero_fill_columns.extend([alias for _, alias in status_aggregations])

    params: dict[str, str] = {}
    for idx, credit_type in enumerate(top_credit_types):
        param_name = f"credit_type_{idx}"
        alias = f"BUREAU_TYPE_{_normalize_credit_type_label(credit_type)}_COUNT"
        aggregate_clauses.append(
            f'SUM(CASE WHEN b."CREDIT_TYPE" = :{param_name} THEN 1 ELSE 0 END) AS {_quote_identifier(alias)}'
        )
        zero_fill_columns.append(alias)
        params[param_name] = credit_type

    final_bureau_select = [
        f'COALESCE(bc.{_quote_identifier(alias)}, 0) AS {_quote_identifier(alias)}'
        if alias in zero_fill_columns
        else f'bc.{_quote_identifier(alias)}'
        for _, alias, _ in NUMERIC_AGGREGATIONS
    ]
    final_bureau_select.extend(
        [f'COALESCE(bc.{_quote_identifier(alias)}, 0) AS {_quote_identifier(alias)}' for _, alias in status_aggregations]
    )
    final_bureau_select.extend(
        [
            f'COALESCE(bc.{_quote_identifier(f"BUREAU_TYPE_{_normalize_credit_type_label(ct)}_COUNT")}, 0) '
            f'AS {_quote_identifier(f"BUREAU_TYPE_{_normalize_credit_type_label(ct)}_COUNT")}'
            for ct in top_credit_types
        ]
    )

    sql = f"""
    CREATE TABLE "{clean_data_table}" AS
    WITH application_features AS (
        SELECT
            a.*,
            a."AMT_CREDIT" / NULLIF(a."AMT_INCOME_TOTAL", 0) AS "CREDIT_INCOME_RATIO",
            a."AMT_ANNUITY" / NULLIF(a."AMT_INCOME_TOTAL", 0) AS "ANNUITY_INCOME_RATIO",
            a."AMT_CREDIT" / NULLIF(a."AMT_ANNUITY", 0) AS "CREDIT_ANNUITY_RATIO",
            a."AMT_CREDIT" / NULLIF(a."AMT_GOODS_PRICE", 0) AS "CREDIT_GOODS_RATIO",
            a."AMT_GOODS_PRICE" - a."AMT_CREDIT" AS "DOWN_PAYMENT_VALUE",
            -a."DAYS_BIRTH" / 365.25 AS "AGE_YEARS",
            -NULLIF(a."DAYS_EMPLOYED", 365243) / 365.25 AS "EMPLOYED_YEARS",
            (
                -NULLIF(a."DAYS_EMPLOYED", 365243) / 365.25
            ) / NULLIF((-a."DAYS_BIRTH" / 365.25), 0) AS "EMPLOYED_AGE_RATIO"
        FROM "{application_table}" a
    ),
    bureau_enriched AS (
        SELECT
            b.*,
            b."AMT_CREDIT_SUM_DEBT" / NULLIF(b."AMT_CREDIT_SUM", 0) AS "DEBT_CREDIT_RATIO",
            b."AMT_CREDIT_SUM_OVERDUE" / NULLIF(b."AMT_CREDIT_SUM", 0) AS "OVERDUE_CREDIT_RATIO",
            CASE WHEN b."CREDIT_ACTIVE" = 'Active' THEN 1 ELSE 0 END AS "IS_ACTIVE",
            CASE WHEN b."CREDIT_ACTIVE" = 'Closed' THEN 1 ELSE 0 END AS "IS_CLOSED",
            CASE WHEN b."CREDIT_ACTIVE" = 'Bad debt' THEN 1 ELSE 0 END AS "IS_BAD_DEBT"
        FROM "{bureau_table}" b
    ),
    bureau_customer AS (
        SELECT
            b."SK_ID_CURR",
            {', '.join(aggregate_clauses)}
        FROM bureau_enriched b
        GROUP BY b."SK_ID_CURR"
    )
    SELECT
        af.*,
        {', '.join(final_bureau_select)}
    FROM application_features af
    LEFT JOIN bureau_customer bc
        ON af."SK_ID_CURR" = bc."SK_ID_CURR"
    """

    return sql, params


def run_sanitization(config_path: str = "DataPipeline/config.yaml") -> pd.DataFrame:
    cfg = load_config(config_path)
    top_credit_types_n = int(cfg.get("bureau", {}).get("top_credit_types_n", 10))

    tables = cfg.get("database", {}).get("tables", {})
    application_table = _validate_identifier(tables.get("application_train", "application_train"))
    bureau_table = _validate_identifier(tables.get("bureau", "bureau"))
    clean_data_table = _validate_identifier(tables.get("clean_data", "clean_data"))

    top_credit_types = _get_top_credit_types(bureau_table, top_credit_types_n)
    materialization_sql, params = _build_materialization_sql(
        application_table=application_table,
        bureau_table=bureau_table,
        clean_data_table=clean_data_table,
        top_credit_types=top_credit_types,
    )

    dbi.execute_sql(f'DROP TABLE IF EXISTS "{clean_data_table}"')
    dbi.execute_sql(materialization_sql, params=params)

    application = dbi.read_table(application_table)
    bureau = dbi.read_table(bureau_table)
    clean_data = dbi.read_table(clean_data_table)

    print(f"application_train (origem configurada: {application_table}): {application.shape}")
    print(f"bureau (origem configurada: {bureau_table}): {bureau.shape}")
    print(f"clean_data salvo no destino configurado: {clean_data_table}")
    print(f"top_credit_types usados no pivot SQL: {len(top_credit_types)}")
    print(f"clean_data shape: {clean_data.shape}")
    print(f"linhas preservadas: {len(clean_data) == len(application)}")
    print(f"ids únicos preservados: {clean_data['SK_ID_CURR'].nunique() == application['SK_ID_CURR'].nunique()}")

    return clean_data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Gera clean_data no banco a partir das tabelas configuradas")
    parser.add_argument("--config", default="DataPipeline/config.yaml", help="Caminho da configuração YAML")
    args = parser.parse_args()
    run_sanitization(config_path=args.config)
