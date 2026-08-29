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


CRITICAL_COLUMNS = ["SK_ID_CURR", "TARGET"]


def load_config(config_path: str = "DataPipeline/config.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def load_clean_data(table_name: str) -> pd.DataFrame:
    return dbi.read_table(table_name)


def finalize_abt(df: pd.DataFrame) -> pd.DataFrame:
    abt = df.copy()
    abt.replace([np.inf, -np.inf], np.nan, inplace=True)
    abt = abt.loc[:, ~abt.columns.duplicated()].copy()

    for column in CRITICAL_COLUMNS:
        if column not in abt.columns:
            raise KeyError(f"Coluna obrigatória ausente na ABT: {column}")

    leading_columns = [c for c in CRITICAL_COLUMNS if c in abt.columns]
    remaining_columns = [c for c in abt.columns if c not in leading_columns]
    abt = abt[leading_columns + remaining_columns]

    return abt


def run_transform(config_path: str = "DataPipeline/config.yaml") -> pd.DataFrame:
    cfg = load_config(config_path)
    clean_data_table = cfg.get("database", {}).get("tables", {}).get("clean_data", "clean_data")
    abt_table = cfg.get("database", {}).get("tables", {}).get("abt", "abt")

    clean_data = load_clean_data(clean_data_table)
    abt = finalize_abt(clean_data)

    dbi.write_dataframe(abt, abt_table, if_exists="refresh")

    print(f"clean_data origem configurada: {clean_data_table}")
    print(f"ABT salva no destino configurado: {abt_table}")
    print(f"ABT shape: {abt.shape}")
    print(f"Colunas categóricas: {len(abt.select_dtypes(include=['object', 'category']).columns)}")
    print(f"Colunas numéricas: {len(abt.select_dtypes(exclude=['object', 'category']).columns)}")

    return abt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Gera ABT no banco a partir das tabelas configuradas")
    parser.add_argument("--config", default="DataPipeline/config.yaml", help="Caminho da configuração YAML")
    args = parser.parse_args()
    run_transform(config_path=args.config)
