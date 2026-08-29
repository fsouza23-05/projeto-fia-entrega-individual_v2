from __future__ import annotations

from datetime import datetime

from airflow import DAG
from airflow.operators.bash import BashOperator


PROJECT_ROOT = "/opt/project"
DAG_ID = "homecredit_training_pipeline"


default_args = {
    "owner": "francisco",
    "depends_on_past": False,
    "retries": 0,
}


with DAG(
    dag_id=DAG_ID,
    default_args=default_args,
    description="Pipeline FIA Home Credit: sanitizacao, ABT, treino e validacao de artefatos",
    start_date=datetime(2025, 1, 1),
    schedule=None,
    catchup=False,
    tags=["fia", "home-credit", "mlops"],
) as dag:
    initialize_database = BashOperator(
        task_id="initialize_database",
        bash_command="python DataPipeline/initialize_database.py",
        cwd=PROJECT_ROOT,
    )

    sanitize_data = BashOperator(
        task_id="sanitize_data",
        bash_command="python DataPipeline/data_sanitization.py",
        cwd=PROJECT_ROOT,
    )

    build_abt = BashOperator(
        task_id="build_abt",
        bash_command="python DataPipeline/abt_transform.py",
        cwd=PROJECT_ROOT,
    )

    train_model = BashOperator(
        task_id="train_model",
        bash_command="python Model/train.py",
        cwd=PROJECT_ROOT,
    )

    validate_artifacts = BashOperator(
        task_id="validate_artifacts",
        bash_command=(
            "test -f Model/artifacts/best_model.joblib && "
            "test -f Model/artifacts/preprocessor.joblib && "
            "test -f Model/artifacts/raw_feature_names.joblib && "
            "test -f Model/artifacts/processed_feature_names.joblib && "
            "test -f Model/artifacts/comparacao_modelos.csv && "
            "test -f Model/artifacts/metadata_modelo.json && "
            "echo 'Artefatos validados com sucesso.'"
        ),
        cwd=PROJECT_ROOT,
    )

    initialize_database >> sanitize_data >> build_abt >> train_model >> validate_artifacts
