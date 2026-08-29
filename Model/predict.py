from __future__ import annotations

import json
import io
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent.parent / "DataPipeline"))
import db_integration as dbi  # type: ignore


ROOT_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = ROOT_DIR / "Model" / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "best_model.joblib"
PREPROCESSOR_PATH = ARTIFACTS_DIR / "preprocessor.joblib"
RAW_FEATURES_PATH = ARTIFACTS_DIR / "raw_feature_names.joblib"
METADATA_PATH = ARTIFACTS_DIR / "metadata_modelo.json"

_model = None
_preprocessor = None
_raw_features = None
_metadata = None


def _load_artifact(filename: str, local_path: Path):
    if local_path.exists():
        return joblib.load(local_path)
    if dbi.use_db():
        return joblib.load(io.BytesIO(dbi.read_artifact(filename)))
    _ensure_exists(local_path)
    return joblib.load(local_path)


def _ensure_exists(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(
            f"Artefato não encontrado: {path}. Execute primeiro o pipeline completo e depois `python Model/train.py`."
        )


def load_model():
    global _model
    if _model is None:
        _model = _load_artifact(MODEL_PATH.name, MODEL_PATH)
    return _model


def load_preprocessor():
    global _preprocessor
    if _preprocessor is None:
        _preprocessor = _load_artifact(PREPROCESSOR_PATH.name, PREPROCESSOR_PATH)
    return _preprocessor


def load_raw_features() -> list[str]:
    global _raw_features
    if _raw_features is None:
        _raw_features = _load_artifact(RAW_FEATURES_PATH.name, RAW_FEATURES_PATH)
    return list(_raw_features)


def load_metadata() -> dict:
    global _metadata
    if _metadata is None:
        if METADATA_PATH.exists():
            with open(METADATA_PATH, "r", encoding="utf-8") as file:
                _metadata = json.load(file)
        elif dbi.use_db():
            try:
                _metadata = json.loads(dbi.read_artifact(METADATA_PATH.name).decode("utf-8"))
            except Exception:
                _metadata = {}
        else:
            _metadata = {}
    return _metadata


def _build_input_frame(data: dict | pd.DataFrame) -> pd.DataFrame:
    raw_feature_names = load_raw_features()

    if isinstance(data, pd.DataFrame):
        frame = data.copy()
    else:
        frame = pd.DataFrame([data])

    frame = frame.reindex(columns=raw_feature_names, fill_value=np.nan)
    return frame


def _classify_risk(probability: float) -> str:
    if probability < 0.30:
        return "BAIXO RISCO"
    if probability < 0.70:
        return "MÉDIO RISCO"
    return "ALTO RISCO"


def predict(data: dict | pd.DataFrame) -> dict:
    model = load_model()
    preprocessor = load_preprocessor()
    metadata = load_metadata()

    input_frame = _build_input_frame(data)
    transformed = preprocessor.transform(input_frame)

    prediction = int(model.predict(transformed)[0])
    probability = float(model.predict_proba(transformed)[0][1])

    return {
        "prediction": prediction,
        "probability": probability,
        "risk_level": _classify_risk(probability),
        "model_name": metadata.get("melhor_modelo", "desconhecido"),
    }


if __name__ == "__main__":
    sample = {
        "AMT_INCOME_TOTAL": 150000.0,
        "AMT_CREDIT": 300000.0,
        "AMT_ANNUITY": 25000.0,
        "AMT_GOODS_PRICE": 350000.0,
        "DAYS_BIRTH": -(35 * 365),
        "DAYS_EMPLOYED": -(5 * 365),
        "CNT_CHILDREN": 0,
        "EXT_SOURCE_1": 0.50,
        "EXT_SOURCE_2": 0.50,
        "EXT_SOURCE_3": 0.50,
    }
    print(predict(sample))
