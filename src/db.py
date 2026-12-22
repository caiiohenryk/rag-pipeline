import os

import psycopg
from pgvector.psycopg import register_vector

DATABASE_URL = os.environ.get(
    "DATABASE_URL",
    "postgresql://rag:rag@127.0.0.1:5433/rag",
)
EMBEDDING_DIM = 384


def connect():
    try:
        conn = psycopg.connect(DATABASE_URL)
    except psycopg.OperationalError as error:
        raise RuntimeError(
            "PostgreSQL não está disponível em 127.0.0.1:5433. "
            "Rode docker compose up -d e tente de novo."
        ) from error

    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    conn.commit()
    register_vector(conn)
    return conn


def ensure_schema(conn):
    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS chunks (
            id TEXT PRIMARY KEY,
            source TEXT NOT NULL,
            chunk_index INTEGER NOT NULL,
            text TEXT NOT NULL,
            embedding vector({EMBEDDING_DIM}) NOT NULL
        )
        """
    )
    conn.execute(
        """
        ALTER TABLE chunks
        ADD COLUMN IF NOT EXISTS tsv tsvector
        GENERATED ALWAYS AS (to_tsvector('portuguese', text)) STORED
        """
    )
    conn.execute(
        """
        CREATE INDEX IF NOT EXISTS chunks_tsv_idx
        ON chunks
        USING GIN (tsv)
        """
    )
    conn.commit()
