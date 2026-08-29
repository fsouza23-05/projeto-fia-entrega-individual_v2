from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent.parent
PYTHON_EXECUTABLE = sys.executable

REQUIRED_RAW_FILES = [
    ROOT_DIR / "Dados" / "raw" / "application_train.csv",
    ROOT_DIR / "Dados" / "raw" / "bureau.csv",
]

EXPECTED_OUTPUTS = [
    ROOT_DIR / "Model" / "artifacts" / "best_model.joblib",
    ROOT_DIR / "Model" / "artifacts" / "preprocessor.joblib",
    ROOT_DIR / "Model" / "artifacts" / "metadata_modelo.json",
]


def run_command(command: list[str]) -> None:
    print(f"\n[ORCHESTRATION] Executando: {' '.join(command)}")
    completed = subprocess.run(command, cwd=ROOT_DIR)
    if completed.returncode != 0:
        raise RuntimeError(f"Falha ao executar comando: {' '.join(command)}")


def check_raw_files() -> None:
    missing = [str(path) for path in REQUIRED_RAW_FILES if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Arquivos obrigatórios ausentes em Dados/raw:\n- " + "\n- ".join(missing)
        )
    print("[ORCHESTRATION] Arquivos brutos localizados com sucesso.")


def initialize_database() -> None:
    run_command([PYTHON_EXECUTABLE, "DataPipeline/initialize_database.py"])


def validate_outputs() -> None:
    import os

    if os.getenv("USE_DB", "false").lower() in ("1", "true", "yes"):
        sys.path.insert(0, str(ROOT_DIR / "DataPipeline"))
        import db_integration as dbi

        engine = dbi.get_engine()
        required_tables = ["clean_data", "abt", "model_results", "model_artifacts"]
        with engine.connect() as connection:
            for table_name in required_tables:
                exists = connection.exec_driver_sql(
                    "SELECT EXISTS (SELECT 1 FROM information_schema.tables "
                    "WHERE table_schema='public' AND table_name=%s)",
                    (table_name,),
                ).scalar()
                if not exists:
                    raise FileNotFoundError(f"Tabela esperada não foi gerada: {table_name}")
        print("[ORCHESTRATION] Tabelas do pipeline validadas no PostgreSQL.")
        return

    missing = [str(path) for path in EXPECTED_OUTPUTS if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Saídas esperadas não foram geradas:\n- " + "\n- ".join(missing)
        )
    print("[ORCHESTRATION] Artefatos validados com sucesso.")


def run_full_pipeline() -> None:
    import os

    if os.getenv("USE_DB", "false").lower() in ("1", "true", "yes"):
        initialize_database()
    else:
        check_raw_files()
    run_command([PYTHON_EXECUTABLE, "DataPipeline/data_sanitization.py"])
    run_command([PYTHON_EXECUTABLE, "DataPipeline/abt_transform.py"])
    run_command([PYTHON_EXECUTABLE, "Model/train.py"])
    validate_outputs()
    print("\n[ORCHESTRATION] Pipeline completo executado com sucesso.")


def run_train_only() -> None:
    run_command([PYTHON_EXECUTABLE, "Model/train.py"])
    validate_outputs()
    print("\n[ORCHESTRATION] Treinamento executado com sucesso.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Orquestra o pipeline de dados e treino do projeto Home Credit")
    parser.add_argument(
        "--mode",
        choices=["full", "train-only"],
        default="full",
        help="full = sanitização + ABT + treino | train-only = somente treino",
    )
    args = parser.parse_args()

    if args.mode == "full":
        run_full_pipeline()
    else:
        run_train_only()
