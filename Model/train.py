from __future__ import annotations

from pathlib import Path
import argparse
import json
import sys
import time
import yaml
import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

sys.path.append(str(Path(__file__).resolve().parent.parent / "DataPipeline"))
import db_integration as dbi  # type: ignore


MODEL_NAME_TO_KEY = {
    "Dummy": "dummy",
    "Regressão Logística": "logistic_regression",
    "Random Forest": "random_forest",
    "XGBoost": "xgboost",
    "LightGBM": "lightgbm",
}


MODEL_ALIASES = {
    "dummy": "dummy",
    "baseline": "dummy",
    "most_frequent": "dummy",
    "logistic_regression": "logistic_regression",
    "logistic": "logistic_regression",
    "regressao_logistica": "logistic_regression",
    "regressão_logística": "logistic_regression",
    "random_forest": "random_forest",
    "randon_forest": "random_forest",
    "rf": "random_forest",
    "xgboost": "xgboost",
    "xgb": "xgboost",
    "lightgbm": "lightgbm",
    "lgbm": "lightgbm",
}


def load_config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def load_abt(table_name: str = "abt") -> pd.DataFrame:
    if not dbi.use_db():
        raise RuntimeError(
            "USE_DB precisa estar habilitado para treino. "
            "Este projeto está configurado para buscar dados de treino na tabela ABT do banco."
        )
    return dbi.read_table(table_name)


def _normalize_enabled_model(name: str) -> str:
    normalized = str(name).strip().lower().replace(" ", "_")
    return MODEL_ALIASES.get(normalized, normalized)


def _filter_enabled_models(models: dict, enabled_models: list[str]) -> dict:
    enabled_keys = {_normalize_enabled_model(name) for name in enabled_models}
    enabled_display_names = [
        display_name
        for display_name, config_key in MODEL_NAME_TO_KEY.items()
        if config_key in enabled_keys
    ]

    filtered_models = {
        display_name: model
        for display_name, model in models.items()
        if display_name in enabled_display_names
    }

    if not filtered_models:
        raise ValueError(
            "Nenhum modelo habilitado corresponde ao catálogo disponível. "
            "Verifique experiment.enabled_models em Model/config.yaml"
        )

    return filtered_models


def split_features_target(df: pd.DataFrame, id_col: str = "SK_ID_CURR", target_col: str = "TARGET") -> tuple[pd.DataFrame, pd.Series]:
    columns_to_drop = [c for c in [id_col, target_col] if c in df.columns]
    X = df.drop(columns=columns_to_drop)
    y = df[target_col].astype(int)
    return X, y


def maybe_apply_quick_run(
    X: pd.DataFrame,
    y: pd.Series,
    quick_run: bool,
    quick_sample_size: int,
    random_state: int,
) -> tuple[pd.DataFrame, pd.Series]:
    if quick_run and len(X) > quick_sample_size:
        X, _, y, _ = train_test_split(
            X,
            y,
            train_size=quick_sample_size,
            random_state=random_state,
            stratify=y,
        )
    return X, y


def build_preprocessor(X_train: pd.DataFrame) -> tuple[ColumnTransformer, list[str], list[str]]:
    categorical_cols = X_train.select_dtypes(include=["object", "category"]).columns.tolist()
    numeric_cols = X_train.select_dtypes(exclude=["object", "category"]).columns.tolist()

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_pipeline, numeric_cols),
        ("cat", categorical_pipeline, categorical_cols),
    ])

    return preprocessor, numeric_cols, categorical_cols


def evaluate_model(
    model_name: str,
    model,
    X_train_processed,
    X_test_processed,
    y_train: pd.Series,
    y_test: pd.Series,
    results: list[dict],
    trained_models: dict,
    prediction_probabilities: dict,
    predicted_classes: dict,
) -> dict:
    start_time = time.time()
    model.fit(X_train_processed, y_train)
    training_time = time.time() - start_time

    probabilities = model.predict_proba(X_test_processed)[:, 1]
    predictions = model.predict(X_test_processed)

    metrics = {
        "Modelo": model_name,
        "ROC_AUC": float(roc_auc_score(y_test, probabilities)),
        "Average_Precision": float(average_precision_score(y_test, probabilities)),
        "Precision_Classe_1": float(precision_score(y_test, predictions, zero_division=0)),
        "Recall_Classe_1": float(recall_score(y_test, predictions, zero_division=0)),
        "F1_Classe_1": float(f1_score(y_test, predictions, zero_division=0)),
        "Accuracy": float(accuracy_score(y_test, predictions)),
        "Tempo_Treinamento_Segundos": float(training_time),
    }

    results.append(metrics)
    trained_models[model_name] = model
    prediction_probabilities[model_name] = probabilities
    predicted_classes[model_name] = predictions

    print(f"{model_name} concluído")
    for key, value in metrics.items():
        if key == "Modelo":
            continue
        print(f"  {key}: {value:.4f}")
    print()

    return metrics


def build_models(model_cfg: dict, random_state: int, quick_run: bool, scale_pos_weight: float) -> dict:
    lr_cfg = model_cfg["models"]["logistic_regression"]
    rf_cfg = model_cfg["models"]["random_forest"]
    xgb_cfg = model_cfg["models"]["xgboost"]
    lgb_cfg = model_cfg["models"]["lightgbm"]

    models = {
        "Dummy": DummyClassifier(strategy="most_frequent"),
        "Regressão Logística": LogisticRegression(
            max_iter=lr_cfg["max_iter"],
            class_weight=lr_cfg["class_weight"],
            solver=lr_cfg["solver"],
            random_state=random_state,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=rf_cfg["quick_n_estimators"] if quick_run else rf_cfg["n_estimators"],
            max_depth=rf_cfg["max_depth"],
            min_samples_split=rf_cfg["min_samples_split"],
            min_samples_leaf=rf_cfg["min_samples_leaf"],
            max_features=rf_cfg["max_features"],
            class_weight=rf_cfg["class_weight"],
            random_state=random_state,
            n_jobs=rf_cfg["n_jobs"],
        ),
        "XGBoost": XGBClassifier(
            n_estimators=xgb_cfg["quick_n_estimators"] if quick_run else xgb_cfg["n_estimators"],
            max_depth=xgb_cfg["max_depth"],
            learning_rate=xgb_cfg["learning_rate"],
            subsample=xgb_cfg["subsample"],
            colsample_bytree=xgb_cfg["colsample_bytree"],
            min_child_weight=xgb_cfg["min_child_weight"],
            reg_alpha=xgb_cfg["reg_alpha"],
            reg_lambda=xgb_cfg["reg_lambda"],
            objective=xgb_cfg["objective"],
            eval_metric=xgb_cfg["eval_metric"],
            scale_pos_weight=scale_pos_weight,
            random_state=random_state,
            n_jobs=xgb_cfg["n_jobs"],
            tree_method=xgb_cfg["tree_method"],
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=lgb_cfg["quick_n_estimators"] if quick_run else lgb_cfg["n_estimators"],
            learning_rate=lgb_cfg["learning_rate"],
            num_leaves=lgb_cfg["num_leaves"],
            max_depth=lgb_cfg["max_depth"],
            subsample=lgb_cfg["subsample"],
            colsample_bytree=lgb_cfg["colsample_bytree"],
            min_child_samples=lgb_cfg["min_child_samples"],
            reg_alpha=lgb_cfg["reg_alpha"],
            reg_lambda=lgb_cfg["reg_lambda"],
            class_weight=lgb_cfg["class_weight"],
            random_state=random_state,
            n_jobs=lgb_cfg["n_jobs"],
            verbosity=lgb_cfg["verbosity"],
        ),
    }

    return models


def save_artifacts(
    comparison_df: pd.DataFrame,
    best_model_name: str,
    best_model,
    preprocessor: ColumnTransformer,
    raw_feature_names: list[str],
    processed_feature_names: list[str],
    y_train: pd.Series,
    y_test: pd.Series,
    model_cfg: dict,
    quick_run: bool,
    random_state: int,
) -> None:
    artifacts_cfg = model_cfg["artifacts"]
    artifact_paths = {key: Path(value) for key, value in artifacts_cfg.items()}
    artifact_paths["model"].parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(best_model, artifact_paths["model"])
    joblib.dump(preprocessor, artifact_paths["preprocessor"])
    joblib.dump(raw_feature_names, artifact_paths["raw_features"])
    joblib.dump(processed_feature_names, artifact_paths["processed_features"])
    comparison_df.to_csv(artifact_paths["comparison"], index=False)

    best_row = comparison_df.iloc[0]
    metadata = {
        "melhor_modelo": best_model_name,
        "roc_auc": float(best_row["ROC_AUC"]),
        "average_precision": float(best_row["Average_Precision"]),
        "precision_classe_1": float(best_row["Precision_Classe_1"]),
        "recall_classe_1": float(best_row["Recall_Classe_1"]),
        "f1_classe_1": float(best_row["F1_Classe_1"]),
        "accuracy": float(best_row["Accuracy"]),
        "tempo_treinamento_segundos": float(best_row["Tempo_Treinamento_Segundos"]),
        "quick_run": bool(quick_run),
        "random_state": int(random_state),
        "linhas_treino": int(len(y_train)),
        "linhas_teste": int(len(y_test)),
        "quantidade_features_brutas": int(len(raw_feature_names)),
        "quantidade_features_processadas": int(len(processed_feature_names)),
    }

    with open(artifact_paths["metadata"], "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4, ensure_ascii=False)

    if best_model_name == "LightGBM":
        joblib.dump(best_model, artifact_paths["legacy_model_alias"])
        joblib.dump(processed_feature_names, artifact_paths["legacy_features_alias"])

    print("Artefatos salvos:")
    for key in ["model", "preprocessor", "raw_features", "processed_features", "comparison", "metadata"]:
        print(f"  {key}: {artifact_paths[key]}")


def run_training(
    pipeline_config_path: str = "DataPipeline/config.yaml",
    model_config_path: str = "Model/config.yaml",
) -> pd.DataFrame:
    pipeline_cfg = load_config(pipeline_config_path)
    model_cfg = load_config(model_config_path)

    experiment_cfg = model_cfg["experiment"]
    random_state = int(experiment_cfg["random_state"])
    test_size = float(experiment_cfg["test_size"])
    quick_run = bool(experiment_cfg.get("quick_run", False))
    quick_sample_size = int(experiment_cfg.get("quick_sample_size", 80000))
    enabled_models_cfg = experiment_cfg.get("enabled_models", [
        "dummy",
        "logistic_regression",
        "random_forest",
        "xgboost",
        "lightgbm",
    ])

    abt_table = pipeline_cfg.get("database", {}).get("tables", {}).get("abt", "abt")
    abt = load_abt(abt_table)
    X, y = split_features_target(
        abt,
        id_col=pipeline_cfg["columns"].get("id", "SK_ID_CURR"),
        target_col=pipeline_cfg["columns"].get("target", "TARGET"),
    )
    X, y = maybe_apply_quick_run(X, y, quick_run, quick_sample_size, random_state)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    preprocessor, numeric_cols, categorical_cols = build_preprocessor(X_train)
    print(f"Numéricas: {len(numeric_cols)} | Categóricas: {len(categorical_cols)}")

    preprocessing_start = time.time()
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)
    preprocessing_seconds = time.time() - preprocessing_start

    print(f"Treino: {X_train.shape} | Teste: {X_test.shape}")
    print(f"Treino processado: {X_train_processed.shape} | Teste processado: {X_test_processed.shape}")
    print(f"Tempo de pré-processamento: {preprocessing_seconds:.2f}s")

    negative_count = int((y_train == 0).sum())
    positive_count = int((y_train == 1).sum())
    scale_pos_weight = negative_count / positive_count
    print(f"scale_pos_weight: {scale_pos_weight:.4f}")

    models = build_models(model_cfg, random_state, quick_run, scale_pos_weight)
    models = _filter_enabled_models(models, enabled_models_cfg)
    print("Modelos habilitados para treino:")
    for model_name in models.keys():
        print(f"  - {model_name}")

    results: list[dict] = []
    trained_models: dict = {}
    prediction_probabilities: dict = {}
    predicted_classes: dict = {}

    for model_name, model in models.items():
        evaluate_model(
            model_name,
            model,
            X_train_processed,
            X_test_processed,
            y_train,
            y_test,
            results,
            trained_models,
            prediction_probabilities,
            predicted_classes,
        )

    comparison_df = pd.DataFrame(results).sort_values("ROC_AUC", ascending=False).reset_index(drop=True)
    best_model_name = comparison_df.iloc[0]["Modelo"]
    best_model = trained_models[best_model_name]
    processed_feature_names = preprocessor.get_feature_names_out().tolist()

    save_artifacts(
        comparison_df=comparison_df,
        best_model_name=best_model_name,
        best_model=best_model,
        preprocessor=preprocessor,
        raw_feature_names=X_train.columns.tolist(),
        processed_feature_names=processed_feature_names,
        y_train=y_train,
        y_test=y_test,
        model_cfg=model_cfg,
        quick_run=quick_run,
        random_state=random_state,
    )

    print("\nResumo do experimento")
    print(comparison_df[["Modelo", "ROC_AUC", "Precision_Classe_1", "Recall_Classe_1", "F1_Classe_1", "Accuracy", "Tempo_Treinamento_Segundos"]])
    print(f"\nMelhor modelo por ROC-AUC: {best_model_name}")

    return comparison_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Treina e compara os modelos do projeto Home Credit")
    parser.add_argument("--pipeline-config", default="DataPipeline/config.yaml", help="Configuração do pipeline de dados")
    parser.add_argument("--model-config", default="Model/config.yaml", help="Configuração dos modelos")
    args = parser.parse_args()
    run_training(pipeline_config_path=args.pipeline_config, model_config_path=args.model_config)
