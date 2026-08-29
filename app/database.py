from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
try:
    import yaml
except ModuleNotFoundError:
    yaml = None

from sqlalchemy import JSON, DateTime, Float, Integer, String, Text, create_engine, select, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker


ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_SQLITE_PATH = ROOT_DIR / "app_data" / "creditguard.db"
PIPELINE_CONFIG_PATH = ROOT_DIR / "DataPipeline" / "config.yaml"
DEFAULT_POSTGRES_URL = "postgresql+psycopg2://airflow:airflow@localhost:5432/homecredit"
GMT_MINUS_3 = timezone(timedelta(hours=-3))


def _now_gmt_minus_3() -> datetime:
    return datetime.now(GMT_MINUS_3)


def _to_gmt_minus_3(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is None:
        # Legacy naive timestamps are treated as UTC and normalized for display.
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(GMT_MINUS_3)


class DatabaseUnavailableError(RuntimeError):
    """Erro de persistencia usado para manter o app funcionando mesmo sem banco."""


class Base(DeclarativeBase):
    pass


class ModeloProducao(Base):
    __tablename__ = "modelos_producao"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    nome_modelo: Mapped[str] = mapped_column(String(120), nullable=False)
    roc_auc: Mapped[float | None] = mapped_column(Float, nullable=True)
    average_precision: Mapped[float | None] = mapped_column(Float, nullable=True)
    precision_classe_1: Mapped[float | None] = mapped_column(Float, nullable=True)
    recall_classe_1: Mapped[float | None] = mapped_column(Float, nullable=True)
    f1_classe_1: Mapped[float | None] = mapped_column(Float, nullable=True)
    accuracy: Mapped[float | None] = mapped_column(Float, nullable=True)
    quantidade_features_brutas: Mapped[int | None] = mapped_column(Integer, nullable=True)
    quantidade_features_processadas: Mapped[int | None] = mapped_column(Integer, nullable=True)
    criado_em: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now_gmt_minus_3)


class ConsultaRiscoCredito(Base):
    __tablename__ = "consultas_risco_credito"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    criado_em: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now_gmt_minus_3)
    cenario_demonstracao: Mapped[str | None] = mapped_column(String(120), nullable=True)
    nome_cliente: Mapped[str | None] = mapped_column(String(180), nullable=True)
    cpf_cliente: Mapped[str | None] = mapped_column(String(14), nullable=True)
    chave_cliente: Mapped[str | None] = mapped_column(String(220), nullable=True)

    nome_modelo: Mapped[str] = mapped_column(String(120), nullable=False)
    predicao: Mapped[int] = mapped_column(Integer, nullable=False)
    probabilidade_inadimplencia: Mapped[float] = mapped_column(Float, nullable=False)
    nivel_risco: Mapped[str] = mapped_column(String(40), nullable=False)
    recomendacao_operacional: Mapped[str] = mapped_column(Text, nullable=False)

    renda_anual: Mapped[float] = mapped_column(Float, nullable=False)
    valor_credito: Mapped[float] = mapped_column(Float, nullable=False)
    valor_parcela_anuidade: Mapped[float] = mapped_column(Float, nullable=False)
    valor_bem: Mapped[float] = mapped_column(Float, nullable=False)
    idade_anos: Mapped[int] = mapped_column(Integer, nullable=False)
    tempo_emprego_anos: Mapped[int] = mapped_column(Integer, nullable=False)
    numero_filhos: Mapped[int] = mapped_column(Integer, nullable=False)
    numero_membros_familia: Mapped[int] = mapped_column(Integer, nullable=False)
    score_bureau_1: Mapped[float] = mapped_column(Float, nullable=False)
    score_bureau_2: Mapped[float] = mapped_column(Float, nullable=False)
    score_bureau_3: Mapped[float] = mapped_column(Float, nullable=False)
    avaliacao_regiao_cliente: Mapped[int] = mapped_column(Integer, nullable=False)

    indicador_credito_renda: Mapped[float] = mapped_column(Float, nullable=False)
    indicador_parcela_renda: Mapped[float] = mapped_column(Float, nullable=False)
    indicador_credito_bem: Mapped[float] = mapped_column(Float, nullable=False)
    indicador_emprego_idade: Mapped[float] = mapped_column(Float, nullable=False)

    payload_entrada: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)


def get_database_url() -> str:
    database_url = os.getenv("DATABASE_URL")
    if database_url:
        return database_url

    db_user = os.getenv("DB_USER")
    db_password = os.getenv("DB_PASSWORD")
    db_host = os.getenv("DB_HOST")
    db_port = os.getenv("DB_PORT", "5432")
    if db_user and db_password and db_host:
        db_name = os.getenv("DB_NAME", "homecredit")
        return f"postgresql+psycopg2://{db_user}:{db_password}@{db_host}:{db_port}/{db_name}"

    if yaml is not None and PIPELINE_CONFIG_PATH.exists():
        with open(PIPELINE_CONFIG_PATH, "r", encoding="utf-8") as file:
            config = yaml.safe_load(file) or {}
        database_cfg = config.get("database", {})
        if database_cfg.get("use_db"):
            config_database_url = database_cfg.get("database_url")
            if config_database_url:
                return str(config_database_url)

    # Sem configuração explícita, usa PostgreSQL homecredit por padrão.
    return DEFAULT_POSTGRES_URL


def get_database_target() -> str:
    database_url = get_database_url()
    if "creditguard-db" in database_url:
        return "PostgreSQL creditguard-db"
    if "homecredit" in database_url:
        return "PostgreSQL homecredit"
    return database_url.split("@")[-1] if "@" in database_url else database_url


def get_engine():
    return create_engine(get_database_url(), pool_pre_ping=True)


def get_session_factory():
    return sessionmaker(bind=get_engine(), expire_on_commit=False)


def init_database() -> None:
    try:
        engine = get_engine()
        Base.metadata.create_all(engine)

        # Backward-compatible schema evolution for existing tables.
        with engine.begin() as connection:
            connection.execute(
                text(
                    "ALTER TABLE IF EXISTS consultas_risco_credito "
                    "ADD COLUMN IF NOT EXISTS nome_cliente VARCHAR(180)"
                )
            )
            connection.execute(
                text(
                    "ALTER TABLE IF EXISTS consultas_risco_credito "
                    "ADD COLUMN IF NOT EXISTS cpf_cliente VARCHAR(14)"
                )
            )
            connection.execute(
                text(
                    "ALTER TABLE IF EXISTS consultas_risco_credito "
                    "ADD COLUMN IF NOT EXISTS chave_cliente VARCHAR(220)"
                )
            )
    except SQLAlchemyError as exc:
        raise DatabaseUnavailableError(f"Nao foi possivel inicializar o banco de dados: {exc}") from exc


def load_model_metadata() -> dict[str, Any]:
    metadata_path = ROOT_DIR / "Model" / "artifacts" / "metadata_modelo.json"
    if not metadata_path.exists():
        return {}

    with open(metadata_path, "r", encoding="utf-8") as file:
        return json.load(file)


def sync_model_metadata() -> None:
    metadata = load_model_metadata()
    if not metadata:
        return

    SessionLocal = get_session_factory()
    try:
        with SessionLocal() as session:
            exists = session.scalar(
                select(ModeloProducao).where(
                    ModeloProducao.nome_modelo == metadata.get("melhor_modelo", "desconhecido"),
                    ModeloProducao.roc_auc == metadata.get("roc_auc"),
                )
            )
            if exists:
                return

            session.add(
                ModeloProducao(
                    nome_modelo=metadata.get("melhor_modelo", "desconhecido"),
                    roc_auc=metadata.get("roc_auc"),
                    average_precision=metadata.get("average_precision"),
                    precision_classe_1=metadata.get("precision_classe_1"),
                    recall_classe_1=metadata.get("recall_classe_1"),
                    f1_classe_1=metadata.get("f1_classe_1"),
                    accuracy=metadata.get("accuracy"),
                    quantidade_features_brutas=metadata.get("quantidade_features_brutas"),
                    quantidade_features_processadas=metadata.get("quantidade_features_processadas"),
                )
            )
            session.commit()
    except SQLAlchemyError as exc:
        raise DatabaseUnavailableError(f"Nao foi possivel registrar os metadados do modelo: {exc}") from exc


def _is_undefined_table_error(exc: Exception) -> bool:
    """Detect PostgreSQL undefined table errors (SQLSTATE 42P01)."""
    original = getattr(exc, "orig", None)
    pgcode = getattr(original, "pgcode", None)
    if pgcode == "42P01":
        return True
    text_error = str(exc).lower()
    return "undefinedtable" in text_error or "does not exist" in text_error


def _is_schema_recoverable_error(exc: Exception) -> bool:
    """Recoverable schema issues handled by running init_database and retrying once."""
    if _is_undefined_table_error(exc):
        return True
    original = getattr(exc, "orig", None)
    pgcode = getattr(original, "pgcode", None)
    if pgcode == "42703":  # undefined_column
        return True
    text_error = str(exc).lower()
    return "undefinedcolumn" in text_error or "column" in text_error and "does not exist" in text_error


def _filter_record_keys(record: dict[str, Any]) -> dict[str, Any]:
    """Keep only fields mapped in the current ORM runtime class."""
    allowed_keys = set(ConsultaRiscoCredito.__mapper__.columns.keys())
    return {key: value for key, value in record.items() if key in allowed_keys}


def save_credit_risk_prediction(record: dict[str, Any]) -> int:
    filtered_record = _filter_record_keys(record)
    SessionLocal = get_session_factory()
    try:
        with SessionLocal() as session:
            prediction = ConsultaRiscoCredito(**filtered_record)
            session.add(prediction)
            session.commit()
            return int(prediction.id)
    except SQLAlchemyError as exc:
        if _is_schema_recoverable_error(exc):
            init_database()
            RetrySessionLocal = get_session_factory()
            try:
                with RetrySessionLocal() as retry_session:
                    filtered_retry_record = _filter_record_keys(record)
                    prediction = ConsultaRiscoCredito(**filtered_retry_record)
                    retry_session.add(prediction)
                    retry_session.commit()
                    return int(prediction.id)
            except SQLAlchemyError as retry_exc:
                raise DatabaseUnavailableError(
                    f"Nao foi possivel salvar a consulta de risco: {retry_exc}"
                ) from retry_exc

        raise DatabaseUnavailableError(f"Nao foi possivel salvar a consulta de risco: {exc}") from exc


def fetch_recent_credit_risk_predictions(limit: int = 10) -> list[dict[str, Any]]:
    SessionLocal = get_session_factory()
    try:
        with SessionLocal() as session:
            rows = session.scalars(
                select(ConsultaRiscoCredito)
                .order_by(ConsultaRiscoCredito.criado_em.desc())
                .limit(limit)
            ).all()
            return [
                {
                    "id": row.id,
                    "criado_em": _to_gmt_minus_3(row.criado_em),
                    "cenario": row.cenario_demonstracao,
                    "chave_cliente": row.chave_cliente,
                    "nome_cliente": row.nome_cliente,
                    "cpf_cliente": row.cpf_cliente,
                    "modelo": row.nome_modelo,
                    "probabilidade": row.probabilidade_inadimplencia,
                    "risco": row.nivel_risco,
                    "predicao": row.predicao,
                    "renda_anual": row.renda_anual,
                    "valor_credito": row.valor_credito,
                }
                for row in rows
            ]
    except SQLAlchemyError as exc:
        if _is_schema_recoverable_error(exc):
            return []
        raise DatabaseUnavailableError(f"Nao foi possivel consultar o historico de risco: {exc}") from exc
