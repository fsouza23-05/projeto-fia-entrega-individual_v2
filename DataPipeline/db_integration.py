from __future__ import annotations

from pathlib import Path
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
import re
import uuid
import numpy as np
import pandas as pd
from sqlalchemy import create_engine, text


POSTGRES_CONNECT_ARGS = {"options": "-c timezone=America/Sao_Paulo"}


def _validate_identifier(name: str) -> str:
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
        raise ValueError(f"Identificador inválido: {name}")
    return name


def use_db() -> bool:
    return os.getenv("USE_DB", "false").lower() in ("1", "true", "yes")


def get_engine():
    database_url = os.getenv("DATABASE_URL")
    if database_url:
        return create_engine(database_url, connect_args=POSTGRES_CONNECT_ARGS)

    user = os.getenv("DB_USER")
    password = os.getenv("DB_PASSWORD")
    host = os.getenv("DB_HOST", "localhost")
    port = os.getenv("DB_PORT", "5432")
    dbname = os.getenv("DB_NAME")

    if not all([user, password, dbname]):
        raise RuntimeError("DB_USER, DB_PASSWORD and DB_NAME must be set to use DB integration")

    conn = f"postgresql+psycopg2://{user}:{password}@{host}:{port}/{dbname}"
    return create_engine(conn, connect_args=POSTGRES_CONNECT_ARGS)


def read_table(table_name: str, sql: str | None = None) -> pd.DataFrame:
    engine = get_engine()
    if sql:
        return pd.read_sql_query(sql, engine)
    return pd.read_sql_query(f'SELECT * FROM "{table_name}"', engine)


def read_artifact(artifact_name: str, table_name: str = "model_artifacts") -> bytes:
    """Read one binary model artifact from PostgreSQL.

    Prefer active versioned artifacts; fallback to legacy flat table.
    """
    table_name = _validate_identifier(table_name)
    versions_table = f"{table_name}_versions"

    engine = get_engine()
    with engine.connect() as connection:
        result = None

        try:
            result = connection.execute(
                text(
                    f'SELECT artifact_data FROM "{versions_table}" '
                    "WHERE artifact_name = :artifact_name AND is_active = TRUE "
                    "ORDER BY created_at DESC LIMIT 1"
                ),
                {"artifact_name": artifact_name},
            ).fetchone()
        except Exception:
            connection.rollback()
            result = None

        if result is None:
            try:
                result = connection.execute(
                    text(
                        f'SELECT artifact_data FROM "{table_name}" '
                        "WHERE artifact_name = :artifact_name"
                    ),
                    {"artifact_name": artifact_name},
                ).fetchone()
            except Exception:
                connection.rollback()
                result = None

    if result is None:
        with engine.connect() as retry_connection:
            result = retry_connection.execute(
                text(
                    f'SELECT artifact_data FROM "{table_name}" '
                    "WHERE artifact_name = :artifact_name"
                ),
                {"artifact_name": artifact_name},
            ).fetchone()

    if result is None:
        raise FileNotFoundError(
            f"Artefato não encontrado na tabela {table_name}: {artifact_name}"
        )
    return bytes(result[0])


def write_dataframe(df: pd.DataFrame, table_name: str, if_exists: str = "refresh") -> None:
    import tempfile

    normalized_df = _normalize_integer_like_floats(df)

    csv_file = tempfile.NamedTemporaryFile(delete=False, suffix=".csv")
    csv_file.close()
    try:
        normalized_df.to_csv(csv_file.name, index=False)
        write_csv_table(csv_file.name, table_name, if_exists=if_exists)
    finally:
        Path(csv_file.name).unlink(missing_ok=True)


def _normalize_integer_like_floats(df: pd.DataFrame) -> pd.DataFrame:
    """Convert float columns that only contain integer values (e.g., 4.0) to nullable Int64."""
    normalized = df.copy()
    int64_info = np.iinfo(np.int64)

    float_columns = normalized.select_dtypes(include=["float32", "float64", "Float64"]).columns
    for column in float_columns:
        series = normalized[column]
        non_null = series.dropna()
        if non_null.empty:
            continue

        finite = np.isfinite(non_null)
        if not finite.all():
            continue

        integer_like = (non_null % 1 == 0).all()
        if not integer_like:
            continue

        in_bounds = non_null.between(int64_info.min, int64_info.max).all()
        if not in_bounds:
            continue

        normalized[column] = series.round().astype("Int64")

    return normalized


def write_artifacts(
    artifact_paths: dict[str, Path],
    table_name: str = "model_artifacts",
    model_name: str | None = None,
    metadata: dict | None = None,
    run_id: str | None = None,
    activate: bool = True,
    **_: dict,
) -> str:
    """Persist artifacts in a scalable, versioned structure.

    Backward compatible: still refreshes legacy flat table for existing readers.
    """
    table_name = _validate_identifier(table_name)
    runs_table = f"{table_name}_runs"
    versions_table = f"{table_name}_versions"
    current_run_id = run_id or str(uuid.uuid4())
    created_at = datetime.now(timezone(timedelta(hours=-3))).replace(tzinfo=None)
    metadata_json = json.dumps(metadata or {}, ensure_ascii=False)

    engine = get_engine()
    with engine.begin() as connection:
        connection.execute(
            text(
                f"""
                CREATE TABLE IF NOT EXISTS "{table_name}" (
                    artifact_name TEXT PRIMARY KEY,
                    artifact_data BYTEA NOT NULL,
                    artifact_size BIGINT NOT NULL,
                    created_at TIMESTAMP WITHOUT TIME ZONE NOT NULL
                )
                """
            )
        )

        connection.execute(
            text(
                f"""
                CREATE TABLE IF NOT EXISTS "{runs_table}" (
                    run_id TEXT PRIMARY KEY,
                    model_name TEXT,
                    metadata_json TEXT,
                    created_at TIMESTAMP WITHOUT TIME ZONE NOT NULL,
                    is_active BOOLEAN NOT NULL DEFAULT FALSE
                )
                """
            )
        )

        connection.execute(
            text(
                f"""
                CREATE TABLE IF NOT EXISTS "{versions_table}" (
                    run_id TEXT NOT NULL,
                    artifact_name TEXT NOT NULL,
                    artifact_data BYTEA NOT NULL,
                    artifact_size BIGINT NOT NULL,
                    content_sha256 TEXT NOT NULL,
                    created_at TIMESTAMP WITHOUT TIME ZONE NOT NULL,
                    is_active BOOLEAN NOT NULL DEFAULT FALSE,
                    PRIMARY KEY (run_id, artifact_name)
                )
                """
            )
        )

        if activate:
            connection.execute(text(f'UPDATE "{runs_table}" SET is_active = FALSE WHERE is_active = TRUE'))
            connection.execute(text(f'UPDATE "{versions_table}" SET is_active = FALSE WHERE is_active = TRUE'))

        connection.execute(
            text(
                f"""
                INSERT INTO "{runs_table}" (run_id, model_name, metadata_json, created_at, is_active)
                VALUES (:run_id, :model_name, :metadata_json, :created_at, :is_active)
                """
            ),
            {
                "run_id": current_run_id,
                "model_name": model_name,
                "metadata_json": metadata_json,
                "created_at": created_at,
                "is_active": activate,
            },
        )

        # Legacy behavior: current active snapshot in flat table.
        if activate:
            connection.execute(text(f'DELETE FROM "{table_name}"'))

        for artifact_path in artifact_paths.values():
            if not artifact_path.exists():
                continue

            artifact_data = artifact_path.read_bytes()
            artifact_size = len(artifact_data)
            content_sha256 = hashlib.sha256(artifact_data).hexdigest()

            connection.execute(
                text(
                    f"""
                    INSERT INTO "{versions_table}"
                    (run_id, artifact_name, artifact_data, artifact_size, content_sha256, created_at, is_active)
                    VALUES
                    (:run_id, :artifact_name, :artifact_data, :artifact_size, :content_sha256, :created_at, :is_active)
                    """
                ),
                {
                    "run_id": current_run_id,
                    "artifact_name": artifact_path.name,
                    "artifact_data": artifact_data,
                    "artifact_size": artifact_size,
                    "content_sha256": content_sha256,
                    "created_at": created_at,
                    "is_active": activate,
                },
            )

            if activate:
                connection.execute(
                    text(
                        f"""
                        INSERT INTO "{table_name}" (artifact_name, artifact_data, artifact_size, created_at)
                        VALUES (:artifact_name, :artifact_data, :artifact_size, :created_at)
                        """
                    ),
                    {
                        "artifact_name": artifact_path.name,
                        "artifact_data": artifact_data,
                        "artifact_size": artifact_size,
                        "created_at": created_at,
                    },
                )

    return current_run_id


def write_csv_table(filepath: str | Path, table_name: str, if_exists: str = "refresh") -> None:
    """Create a table from the CSV header and refresh its rows using PostgreSQL COPY."""
    import psycopg2
    from psycopg2 import sql

    frame = pd.read_csv(filepath, nrows=1000, low_memory=False)
    postgres_types = {
        "int64": "BIGINT",
        "Int64": "BIGINT",
        "float64": "DOUBLE PRECISION",
        "Float64": "DOUBLE PRECISION",
        "bool": "BOOLEAN",
    }
    timestamp_columns = {"Data_Inicio_Treino", "Data_Fim_Treino"}
    column_definitions = [
        sql.SQL("{} {}").format(
            sql.Identifier(column),
            sql.SQL(
                "TIMESTAMP WITHOUT TIME ZONE"
                if column in timestamp_columns
                else postgres_types.get(str(dtype), "TEXT")
            ),
        )
        for column, dtype in frame.dtypes.items()
    ]
    column_names = [sql.Identifier(column) for column in frame.columns]

    connection = psycopg2.connect(
        host=os.getenv("DB_HOST", "localhost"),
        port=os.getenv("DB_PORT", "5432"),
        user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
        dbname=os.getenv("DB_NAME"),
        options="-c timezone=America/Sao_Paulo",
    )
    try:
        with connection.cursor() as cursor:
            if if_exists not in ("refresh", "replace", "fail"):
                raise ValueError("if_exists deve ser refresh, replace ou fail")

            cursor.execute(
                "SELECT COUNT(*) FROM information_schema.tables "
                "WHERE table_schema='public' AND table_name=%s",
                (table_name,),
            )
            table_exists = cursor.fetchone()[0] > 0

            if if_exists == "fail" and table_exists:
                raise RuntimeError(f"Tabela já existe: {table_name}")

            if if_exists == "replace":
                cursor.execute(sql.SQL("DROP TABLE IF EXISTS {} CASCADE").format(sql.Identifier(table_name)))
                table_exists = False

            if not table_exists:
                cursor.execute(
                    sql.SQL("CREATE TABLE {} ({})").format(
                        sql.Identifier(table_name),
                        sql.SQL(", ").join(column_definitions),
                    )
                )
            else:
                cursor.execute(
                    "SELECT column_name FROM information_schema.columns "
                    "WHERE table_schema='public' AND table_name=%s",
                    (table_name,),
                )
                existing_columns = {row[0] for row in cursor.fetchall()}
                for column, definition in zip(frame.columns, column_definitions):
                    if column not in existing_columns:
                        cursor.execute(
                            sql.SQL("ALTER TABLE {} ADD COLUMN {}").format(
                                sql.Identifier(table_name), definition
                            )
                        )
                    elif column in timestamp_columns:
                        cursor.execute(
                            "SELECT data_type FROM information_schema.columns "
                            "WHERE table_schema='public' AND table_name=%s AND column_name=%s",
                            (table_name, column),
                        )
                        existing_type = cursor.fetchone()[0]
                        if existing_type != "timestamp without time zone":
                            conversion = (
                                "timezone('America/Sao_Paulo', {})"
                                if existing_type == "timestamp with time zone"
                                else "NULLIF({}, '')::TIMESTAMP WITHOUT TIME ZONE"
                            )
                            cursor.execute(
                                sql.SQL(
                                    "ALTER TABLE {} ALTER COLUMN {} TYPE TIMESTAMP WITHOUT TIME ZONE USING "
                                    + conversion
                                ).format(
                                    sql.Identifier(table_name),
                                    sql.Identifier(column),
                                    sql.Identifier(column),
                                )
                            )

            cursor.execute(sql.SQL("DELETE FROM {}").format(sql.Identifier(table_name)))
            with open(filepath, "r", encoding="utf-8", newline="") as csv_file:
                cursor.copy_expert(
                    sql.SQL(
                        "COPY {} ({}) FROM STDIN WITH (FORMAT csv, HEADER true, NULL '')"
                    ).format(
                        sql.Identifier(table_name),
                        sql.SQL(", ").join(column_names),
                    ).as_string(connection),
                    csv_file,
                )
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def read_table_or_csv(filepath: str | Path, table_name: str) -> pd.DataFrame:
    if use_db():
        return read_table(table_name)
    return pd.read_csv(filepath)


def write_df_or_csv(df: pd.DataFrame, filepath: str | Path, table_name: str, if_exists: str = "replace") -> None:
    if use_db():
        write_dataframe(df, table_name, if_exists=if_exists)
        return

    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(filepath, index=False)


def execute_sql(sql: str, params: dict | None = None) -> None:
    engine = get_engine()
    with engine.begin() as connection:
        connection.execute(text(sql), params or {})
