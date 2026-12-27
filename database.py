from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Iterator

import pandas as pd

from config import CLASS_METADATA_PATH, DATABASE_PATH, DEMO_SPECIES


@contextmanager
def get_connection(db_path: Path | str = DATABASE_PATH) -> Iterator[sqlite3.Connection]:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=15)
    try:
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA journal_mode = WAL")
        yield connection
    except BaseException:
        connection.rollback()
        raise
    else:
        connection.commit()
    finally:
        connection.close()


def initialize_database(db_path: Path | str = DATABASE_PATH) -> None:
    with get_connection(db_path) as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS species (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                common_name TEXT NOT NULL UNIQUE,
                scientific_name TEXT NOT NULL,
                habitat TEXT NOT NULL,
                call_description TEXT NOT NULL,
                description TEXT NOT NULL,
                image_url TEXT NOT NULL DEFAULT ''
            );
            CREATE TABLE IF NOT EXISTS recording_sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                started_at TEXT NOT NULL,
                notes TEXT NOT NULL DEFAULT '',
                source TEXT NOT NULL DEFAULT 'user'
            );
            CREATE TABLE IF NOT EXISTS recordings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER REFERENCES recording_sessions(id) ON DELETE SET NULL,
                filename TEXT NOT NULL,
                uploaded_at TEXT NOT NULL,
                duration_seconds REAL NOT NULL,
                sample_rate INTEGER NOT NULL,
                file_size_bytes INTEGER NOT NULL,
                predicted_species TEXT NOT NULL,
                confidence REAL NOT NULL,
                model_version TEXT NOT NULL,
                prediction_mode TEXT NOT NULL,
                feature_cluster INTEGER,
                feature_vector_json TEXT,
                notes TEXT NOT NULL DEFAULT ''
            );
            CREATE INDEX IF NOT EXISTS idx_recordings_uploaded_at
                ON recordings(uploaded_at DESC);
            CREATE INDEX IF NOT EXISTS idx_recordings_species
                ON recordings(predicted_species);
            """
        )
        recording_columns = {
            column["name"]
            for column in connection.execute("PRAGMA table_info(recordings)")
        }
        if "feature_vector_json" not in recording_columns:
            connection.execute(
                "ALTER TABLE recordings ADD COLUMN feature_vector_json TEXT"
            )
        species_count = connection.execute(
            "SELECT COUNT(*) FROM species"
        ).fetchone()[0]
        if species_count == 0:
            connection.executemany(
                """
                INSERT INTO species (
                    common_name, scientific_name, habitat,
                    call_description, description, image_url
                ) VALUES (
                    :common_name, :scientific_name, :habitat,
                    :call, :description, :image_url
                )
                """,
                DEMO_SPECIES,
            )
        recording_count = connection.execute(
            "SELECT COUNT(*) FROM recordings"
        ).fetchone()[0]
        if recording_count == 0:
            _seed_demo_observations(connection)
        _sync_model_species(connection)


def _sync_model_species(connection: sqlite3.Connection) -> None:
    if not CLASS_METADATA_PATH.is_file():
        return
    try:
        metadata = json.loads(CLASS_METADATA_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read trained model species metadata: {exc}") from exc
    if not isinstance(metadata, dict):
        raise ValueError("Trained model species metadata must be a JSON object.")
    for common_name, details in metadata.items():
        if not isinstance(details, dict):
            continue
        scientific_name = str(details.get("scientific_name", "")).strip() or str(common_name)
        connection.execute(
            """
            INSERT INTO species (
                common_name, scientific_name, habitat,
                call_description, description, image_url
            ) VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(common_name) DO NOTHING
            """,
            (
                str(common_name),
                scientific_name,
                "Habitat information is not included with this model's training labels.",
                "Typical call information is not included with this model's training labels.",
                "Species label included with a locally trained BirdCLEF classifier.",
                "",
            ),
        )


def _seed_demo_observations(connection: sqlite3.Connection) -> None:
    now = datetime.now(UTC)
    session_cursor = connection.execute(
        """
        INSERT INTO recording_sessions (name, started_at, notes, source)
        VALUES (?, ?, ?, ?)
        """,
        ("College demonstration survey", now.isoformat(), "Synthetic example observations.", "demo"),
    )
    session_id = session_cursor.lastrowid
    demo_rows = [
        ("Black-capped Chickadee", 0), ("American Robin", 2),
        ("Northern Cardinal", 1), ("Song Sparrow", 4),
        ("Oriental Magpie-Robin", 7), ("House Wren", 5),
        ("Eurasian Blue Tit", 6), ("Common Blackbird", 3),
        ("Asian Koel", 8), ("Great Tit", 9),
        ("Cattle Egret", 10), ("White-throated Kingfisher", 11),
        ("American Robin", 12), ("Black-capped Chickadee", 13),
        ("Northern Cardinal", 15), ("Oriental Magpie-Robin", 16),
        ("Song Sparrow", 18), ("Asian Koel", 19),
        ("House Wren", 21), ("Common Blackbird", 22),
        ("Eurasian Blue Tit", 24), ("Great Tit", 26),
        ("Black-capped Chickadee", 28), ("American Robin", 30),
    ]
    for index, (species_name, days_ago) in enumerate(demo_rows):
        timestamp = now - timedelta(days=days_ago, hours=(index * 3) % 17)
        confidence = 0.58 + ((index * 17) % 36) / 100
        connection.execute(
            """
            INSERT INTO recordings (
                session_id, filename, uploaded_at, duration_seconds, sample_rate,
                file_size_bytes, predicted_species, confidence, model_version,
                prediction_mode, feature_cluster, feature_vector_json, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                session_id,
                f"demo_forest_observation_{index + 1:02d}.wav",
                timestamp.isoformat(),
                4.0 + (index % 7) * 1.3,
                32_000,
                512_000 + index * 2048,
                species_name,
                confidence,
                "demo-sample-v1",
                "demo",
                index % 4,
                json.dumps([round(((index + 1) * (coefficient + 3) % 19) / 19, 5) for coefficient in range(20)]),
                "Synthetic demonstration record; not a verified field observation.",
            ),
        )


def save_recording(
    *,
    filename: str,
    uploaded_at: str,
    duration_seconds: float,
    sample_rate: int,
    file_size_bytes: int,
    predicted_species: str,
    confidence: float,
    model_version: str,
    prediction_mode: str,
    session_id: int | None = None,
    feature_cluster: int | None = None,
    feature_vector: list[float] | None = None,
    notes: str = "",
    db_path: Path | str = DATABASE_PATH,
) -> int:
    safe_filename = Path(filename).name[:255] or "audio-recording"
    with get_connection(db_path) as connection:
        if session_id is None:
            cursor = connection.execute(
                """
                INSERT INTO recording_sessions (name, started_at, source)
                VALUES (?, ?, ?)
                """,
                (
                    f"Upload session - {safe_filename[:80]}",
                    uploaded_at,
                    prediction_mode,
                ),
            )
            session_id = int(cursor.lastrowid)
        cursor = connection.execute(
            """
            INSERT INTO recordings (
                session_id, filename, uploaded_at, duration_seconds, sample_rate,
                file_size_bytes, predicted_species, confidence, model_version,
                prediction_mode, feature_cluster, feature_vector_json, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                session_id,
                safe_filename,
                uploaded_at,
                float(duration_seconds),
                int(sample_rate),
                int(file_size_bytes),
                predicted_species,
                float(confidence),
                model_version,
                prediction_mode,
                feature_cluster,
                json.dumps(feature_vector) if feature_vector is not None else None,
                notes[:1000],
            ),
        )
        return int(cursor.lastrowid)


def get_recordings(db_path: Path | str = DATABASE_PATH) -> pd.DataFrame:
    with get_connection(db_path) as connection:
        return pd.read_sql_query(
            """
            SELECT r.id, r.session_id, r.filename, r.uploaded_at,
                   r.duration_seconds, r.sample_rate, r.file_size_bytes,
                   r.predicted_species, r.confidence, r.model_version,
                   r.prediction_mode, r.feature_cluster, r.feature_vector_json,
                   r.notes,
                   s.name AS session_name
            FROM recordings AS r
            LEFT JOIN recording_sessions AS s ON s.id = r.session_id
            ORDER BY r.uploaded_at DESC
            """,
            connection,
        )


def get_species(db_path: Path | str = DATABASE_PATH) -> pd.DataFrame:
    with get_connection(db_path) as connection:
        return pd.read_sql_query(
            """
            SELECT sp.common_name, sp.scientific_name, sp.habitat,
                   sp.call_description, sp.description, sp.image_url,
                   COUNT(r.id) AS observations,
                   MAX(r.uploaded_at) AS last_observed
            FROM species AS sp
            LEFT JOIN recordings AS r
                ON r.predicted_species = sp.common_name
            GROUP BY sp.id
            ORDER BY observations DESC, sp.common_name
            """,
            connection,
        )


def delete_recording(recording_id: int, db_path: Path | str = DATABASE_PATH) -> bool:
    with get_connection(db_path) as connection:
        cursor = connection.execute("DELETE FROM recordings WHERE id = ?", (recording_id,))
        return cursor.rowcount > 0
