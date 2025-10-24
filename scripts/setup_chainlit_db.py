"""
Utility script to bootstrap and verify Chainlit/Agno Postgres tables.

Usage:
    python scripts/setup_chainlit_db.py --database-url postgresql://user:pass@host:5432/db

If --database-url is omitted, the script falls back to the DATABASE_URL
environment variable. The script is idempotent: running it multiple times
will leave the schema unchanged.
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Dict, Iterable, List, Set

import psycopg


CHAINLIT_TABLES: Dict[str, Set[str]] = {
    "User": {"id", "identifier", "metadata", "createdAt", "updatedAt"},
    "Thread": {
        "id",
        "name",
        "metadata",
        "tags",
        "userId",
        "createdAt",
        "updatedAt",
        "deletedAt",
    },
    "Step": {
        "id",
        "threadId",
        "parentId",
        "input",
        "metadata",
        "name",
        "output",
        "type",
        "startTime",
        "endTime",
        "showInput",
        "isError",
        "createdAt",
    },
    "Element": {
        "id",
        "threadId",
        "stepId",
        "metadata",
        "mime",
        "name",
        "objectKey",
        "url",
        "chainlitKey",
        "display",
        "size",
        "language",
        "page",
        "props",
        "autoPlay",
        "playerConfig",
        "createdAt",
    },
    "Feedback": {"id", "stepId", "name", "value", "comment", "createdAt"},
}

COLUMN_ALTER_STATEMENTS: Dict[str, Dict[str, str]] = {
    "Thread": {
        "updatedAt": 'ALTER TABLE "Thread" ADD COLUMN IF NOT EXISTS "updatedAt" TIMESTAMPTZ NOT NULL DEFAULT NOW();',
        "deletedAt": 'ALTER TABLE "Thread" ADD COLUMN IF NOT EXISTS "deletedAt" TIMESTAMPTZ;',
    },
    "User": {
        "updatedAt": 'ALTER TABLE "User" ADD COLUMN IF NOT EXISTS "updatedAt" TIMESTAMPTZ NOT NULL DEFAULT NOW();',
    },
    "Step": {
        "startTime": 'ALTER TABLE "Step" ADD COLUMN IF NOT EXISTS "startTime" TIMESTAMPTZ NOT NULL DEFAULT NOW();',
        "endTime": 'ALTER TABLE "Step" ADD COLUMN IF NOT EXISTS "endTime" TIMESTAMPTZ NOT NULL DEFAULT NOW();',
    },
    "Element": {
        "stepId": (
            'ALTER TABLE "Element" ADD COLUMN IF NOT EXISTS "stepId" UUID '
            'REFERENCES "Step"(id) ON DELETE CASCADE;'
        ),
        "metadata": (
            'ALTER TABLE "Element" ADD COLUMN IF NOT EXISTS metadata JSONB '
            "NOT NULL DEFAULT '{}'::jsonb;"
        ),
        "autoPlay": 'ALTER TABLE "Element" ADD COLUMN IF NOT EXISTS "autoPlay" BOOLEAN;',
        "playerConfig": (
            'ALTER TABLE "Element" ADD COLUMN IF NOT EXISTS "playerConfig" JSONB '
            "NOT NULL DEFAULT '{}'::jsonb;"
        ),
        "createdAt": (
            'ALTER TABLE "Element" ADD COLUMN IF NOT EXISTS "createdAt" TIMESTAMPTZ '
            "NOT NULL DEFAULT NOW();"
        ),
    },
    "Feedback": {
        "stepId": (
            'ALTER TABLE "Feedback" ADD COLUMN IF NOT EXISTS "stepId" UUID '
            'REFERENCES "Step"(id) ON DELETE CASCADE;'
        ),
        "name": 'ALTER TABLE "Feedback" ADD COLUMN IF NOT EXISTS name TEXT;',
        "createdAt": (
            'ALTER TABLE "Feedback" ADD COLUMN IF NOT EXISTS "createdAt" TIMESTAMPTZ '
            "NOT NULL DEFAULT NOW();"
        ),
    },
}

TIMESTAMP_COLUMNS: Dict[str, Dict[str, Dict[str, bool]]] = {
    "User": {"createdAt": {"set_not_null": True, "default_now": True}},
    "Thread": {
        "createdAt": {"set_not_null": True, "default_now": True},
        "updatedAt": {"set_not_null": True, "default_now": True},
        "deletedAt": {"set_not_null": False, "default_now": False},
    },
    "Step": {
        "createdAt": {"set_not_null": True, "default_now": True},
        "startTime": {"set_not_null": True, "default_now": True},
        "endTime": {"set_not_null": True, "default_now": True},
    },
    "Element": {"createdAt": {"set_not_null": True, "default_now": True}},
    "Feedback": {"createdAt": {"set_not_null": True, "default_now": True}},
}

AGNO_SCHEMA = "ai"


DDL_STATEMENTS: Iterable[str] = (
    # Extensions (ignore failures due to insufficient privileges).
    'CREATE EXTENSION IF NOT EXISTS "uuid-ossp";',
    "CREATE EXTENSION IF NOT EXISTS vector;",
    # Agno default schema for vector knowledge.
    f'CREATE SCHEMA IF NOT EXISTS "{AGNO_SCHEMA}";',
    # Chainlit tables and indexes.
    """
    CREATE TABLE IF NOT EXISTS "User" (
        id UUID PRIMARY KEY,
        identifier TEXT UNIQUE NOT NULL,
        metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
        "createdAt" TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        "updatedAt" TIMESTAMPTZ NOT NULL DEFAULT NOW()
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS "Thread" (
        id UUID PRIMARY KEY,
        name TEXT,
        metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
        tags JSONB NOT NULL DEFAULT '[]'::jsonb,
        "userId" UUID REFERENCES "User"(id) ON DELETE SET NULL,
        "createdAt" TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        "updatedAt" TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        "deletedAt" TIMESTAMPTZ
    );
    """,
    'CREATE INDEX IF NOT EXISTS idx_thread_user ON "Thread"("userId");',
    """
    CREATE TABLE IF NOT EXISTS "Step" (
        id UUID PRIMARY KEY,
        "threadId" UUID REFERENCES "Thread"(id) ON DELETE CASCADE,
        "parentId" UUID REFERENCES "Step"(id) ON DELETE SET NULL,
        input TEXT,
        metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
        name TEXT,
        output TEXT,
        type TEXT NOT NULL,
        "startTime" TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        "endTime" TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        "showInput" TEXT,
        "isError" BOOLEAN NOT NULL DEFAULT FALSE,
        "createdAt" TIMESTAMPTZ NOT NULL DEFAULT NOW()
    );
    """,
    'CREATE INDEX IF NOT EXISTS idx_step_thread ON "Step"("threadId");',
    'CREATE INDEX IF NOT EXISTS idx_step_parent ON "Step"("parentId");',
    """
    CREATE TABLE IF NOT EXISTS "Element" (
        id UUID PRIMARY KEY,
        "threadId" UUID REFERENCES "Thread"(id) ON DELETE CASCADE,
        "stepId" UUID REFERENCES "Step"(id) ON DELETE CASCADE,
        metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
        mime TEXT,
        name TEXT,
        "objectKey" TEXT,
        url TEXT,
        "chainlitKey" TEXT,
        display TEXT,
        size BIGINT,
        language TEXT,
        page INTEGER,
        props JSONB NOT NULL DEFAULT '{}'::jsonb,
        "autoPlay" BOOLEAN,
        "playerConfig" JSONB NOT NULL DEFAULT '{}'::jsonb,
        "createdAt" TIMESTAMPTZ NOT NULL DEFAULT NOW()
    );
    """,
    'CREATE INDEX IF NOT EXISTS idx_element_thread ON "Element"("threadId");',
    """
    CREATE TABLE IF NOT EXISTS "Feedback" (
        id UUID PRIMARY KEY,
        "stepId" UUID REFERENCES "Step"(id) ON DELETE CASCADE,
        name TEXT,
        value DOUBLE PRECISION,
        comment TEXT,
        "createdAt" TIMESTAMPTZ NOT NULL DEFAULT NOW()
    );
    """,
    """
    CREATE OR REPLACE FUNCTION set_thread_updated_at()
    RETURNS TRIGGER AS $$
    BEGIN
        NEW."updatedAt" = NOW();
        RETURN NEW;
    END;
    $$ LANGUAGE plpgsql;
    """,
    'DROP TRIGGER IF EXISTS trg_thread_updated_at ON "Thread";',
    """
    CREATE TRIGGER trg_thread_updated_at
    BEFORE UPDATE ON "Thread"
    FOR EACH ROW EXECUTE FUNCTION set_thread_updated_at();
    """,
    """
    CREATE OR REPLACE FUNCTION set_step_defaults()
    RETURNS TRIGGER AS $$
    BEGIN
        IF NEW.input IS NULL THEN
            NEW.input := '';
        END IF;
        IF NEW.output IS NULL THEN
            NEW.output := '';
        END IF;
        RETURN NEW;
    END;
    $$ LANGUAGE plpgsql;
    """,
    'DROP TRIGGER IF EXISTS trg_step_defaults ON "Step";',
    """
    CREATE TRIGGER trg_step_defaults
    BEFORE INSERT OR UPDATE ON "Step"
    FOR EACH ROW EXECUTE FUNCTION set_step_defaults();
    """,
)

POST_DDL_STATEMENTS: Iterable[str] = (
    'CREATE INDEX IF NOT EXISTS idx_thread_updated ON "Thread"("updatedAt");',
    'CREATE INDEX IF NOT EXISTS idx_element_step ON "Element"("stepId");',
    'CREATE INDEX IF NOT EXISTS idx_feedback_step ON "Feedback"("stepId");',
)


def execute_statements(conn: psycopg.Connection) -> None:
    with conn.cursor() as cur:
        for statement in DDL_STATEMENTS:
            try:
                cur.execute(statement)
                conn.commit()
            except psycopg.errors.InsufficientPrivilege as exc:
                conn.rollback()
                print(f"⚠️  Skipped statement due to insufficient privileges: {exc}")
            except Exception as exc:  # pragma: no cover - defensive logging
                conn.rollback()
                print(f"❌ Error executing statement:\n{statement}\n{exc}")
                raise


def execute_post_statements(conn: psycopg.Connection) -> None:
    """Run follow-up DDL statements that require the base schema to exist."""
    with conn.cursor() as cur:
        for statement in POST_DDL_STATEMENTS:
            try:
                cur.execute(statement)
                conn.commit()
            except psycopg.errors.InsufficientPrivilege as exc:
                conn.rollback()
                print(f"⚠️  Skipped statement due to insufficient privileges: {exc}")
            except psycopg.errors.UndefinedColumn:
                conn.rollback()
                print(
                    f"⚠️  Skipped statement because required column is missing:\n{statement}"
                )
            except Exception as exc:  # pragma: no cover - defensive logging
                conn.rollback()
                print(f"❌ Error executing statement:\n{statement}\n{exc}")
                raise


def ensure_missing_columns(conn: psycopg.Connection) -> None:
    """Backfill missing columns that Chainlit expects."""
    with conn.cursor() as cur:
        for table_name, expected_columns in CHAINLIT_TABLES.items():
            cur.execute(
                """
                SELECT column_name
                FROM information_schema.columns
                WHERE table_schema = 'public' AND table_name = %s
                """,
                (table_name,),
            )
            existing_columns = {row[0] for row in cur.fetchall()}
            missing_columns = expected_columns - existing_columns
            if not missing_columns:
                continue
            for column in sorted(missing_columns):
                ddl = COLUMN_ALTER_STATEMENTS.get(table_name, {}).get(column)
                if not ddl:
                    print(
                        f"⚠️  No automated migration for {table_name}.{column}. "
                        "Please adjust the schema manually."
                    )
                    continue
                try:
                    cur.execute(ddl)
                    conn.commit()
                    print(f"✅ Added missing column {table_name}.{column}.")
                except psycopg.errors.DuplicateColumn:
                    conn.rollback()
                except psycopg.errors.InsufficientPrivilege as exc:
                    conn.rollback()
                    print(
                        f"⚠️  Skipped adding column {table_name}.{column} due to insufficient privileges: {exc}"
                    )
                except Exception as exc:  # pragma: no cover - defensive logging
                    conn.rollback()
                    print(
                        f"⚠️  Unable to add column {table_name}.{column} with statement '{ddl}': {exc}"
                    )


def adjust_step_table(conn: psycopg.Connection) -> None:
    """Ensure the Step table uses TEXT columns for input/output and allows null writes."""
    statements = [
        'ALTER TABLE "Step" ALTER COLUMN input TYPE TEXT USING input::text;',
        'ALTER TABLE "Step" ALTER COLUMN output TYPE TEXT USING output::text;',
        'ALTER TABLE "Step" ALTER COLUMN input DROP NOT NULL;',
        'ALTER TABLE "Step" ALTER COLUMN output DROP NOT NULL;',
        'ALTER TABLE "Step" ALTER COLUMN "threadId" DROP NOT NULL;',
        'ALTER TABLE "Step" ALTER COLUMN input SET DEFAULT \'\';',
        'ALTER TABLE "Step" ALTER COLUMN output SET DEFAULT \'\';',
    ]
    with conn.cursor() as cur:
        for stmt in statements:
            try:
                cur.execute(stmt)
                conn.commit()
            except psycopg.errors.UndefinedColumn:
                conn.rollback()
            except psycopg.errors.UndefinedTable:
                conn.rollback()
            except Exception as exc:  # pragma: no cover - defensive logging
                conn.rollback()
                print(f"⚠️  Unable to adjust Step table column with statement '{stmt}': {exc}")


def convert_thread_tags(conn: psycopg.Connection) -> None:
    """Ensure Thread.tags uses JSONB to match Chainlit expectations."""
    statements = [
        'ALTER TABLE "Thread" ALTER COLUMN tags TYPE JSONB USING to_jsonb(tags);',
        'ALTER TABLE "Thread" ALTER COLUMN tags SET DEFAULT \'[]\'::jsonb;',
    ]
    with conn.cursor() as cur:
        for stmt in statements:
            try:
                cur.execute(stmt)
                conn.commit()
            except psycopg.errors.UndefinedColumn:
                conn.rollback()
            except psycopg.errors.DatatypeMismatch:
                conn.rollback()
            except Exception as exc:  # pragma: no cover - defensive logging
                conn.rollback()
                print(f"⚠️  Unable to convert Thread.tags with statement '{stmt}': {exc}")


def normalize_timestamp_columns(conn: psycopg.Connection) -> None:
    """Cast legacy text timestamps to TIMESTAMPTZ and enforce sensible defaults."""
    with conn.cursor() as cur:
        for table, columns in TIMESTAMP_COLUMNS.items():
            for column, policy in columns.items():
                alter_stmt = f'''
                    ALTER TABLE "{table}"
                    ALTER COLUMN "{column}" TYPE TIMESTAMPTZ
                    USING (
                        CASE
                            WHEN "{column}"::text IS NULL OR "{column}"::text = '' THEN NOW()
                            ELSE "{column}"::timestamptz
                        END
                    );
                '''
                default_stmt = None
                if policy.get("default_now", False):
                    default_stmt = (
                        f'ALTER TABLE "{table}" ALTER COLUMN "{column}" SET DEFAULT NOW();'
                    )
                else:
                    default_stmt = (
                        f'ALTER TABLE "{table}" ALTER COLUMN "{column}" DROP DEFAULT;'
                    )

                statement_chain = [alter_stmt, default_stmt]

                for stmt in statement_chain:
                    try:
                        cur.execute(stmt)
                        conn.commit()
                    except psycopg.errors.UndefinedColumn:
                        conn.rollback()
                        break
                    except psycopg.errors.DatatypeMismatch:
                        conn.rollback()
                    except Exception as exc:  # pragma: no cover - defensive logging
                        conn.rollback()
                        print(
                            f"⚠️  Unable to normalize timestamp for {table}.{column} "
                            f"with statement '{stmt.strip()}': {exc}"
                        )
                else:
                    if policy.get("set_not_null", False):
                        not_null_stmt = (
                            f'ALTER TABLE "{table}" ALTER COLUMN "{column}" SET NOT NULL;'
                        )
                        try:
                            cur.execute(not_null_stmt)
                            conn.commit()
                        except psycopg.errors.NotNullViolation:
                            conn.rollback()
                        except Exception as exc:  # pragma: no cover - defensive logging
                            conn.rollback()
                            print(
                                f"⚠️  Unable to set NOT NULL on {table}.{column}: {exc}"
                            )


def verify_tables(conn: psycopg.Connection) -> List[str]:
    missing: List[str] = []
    with conn.cursor() as cur:
        for table, expected_columns in CHAINLIT_TABLES.items():
            cur.execute(
                """
                SELECT column_name
                FROM information_schema.columns
                WHERE table_schema = 'public' AND table_name = %s
                """,
                (table,),
            )
            columns = {row[0] for row in cur.fetchall()}
            if columns >= expected_columns:
                print(f"✅ {table} table ready ({len(columns)} columns).")
            else:
                missing_cols = expected_columns - columns
                print(
                    f"⚠️  {table} missing expected columns: {sorted(missing_cols)} "
                    f"(current columns: {sorted(columns)})"
                )
                missing.append(table)
    return missing


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Create/verify Chainlit & Agno tables in Postgres."
    )
    parser.add_argument(
        "--database-url",
        default=os.environ.get("DATABASE_URL"),
        help="Postgres connection string (defaults to DATABASE_URL env var).",
    )
    args = parser.parse_args()

    if not args.database_url:
        print("❌ No database URL provided. Use --database-url or set DATABASE_URL.")
        return 1

    try:
        conn = psycopg.connect(args.database_url, autocommit=True)
    except Exception as exc:
        print(f"❌ Failed to connect to database: {exc}")
        return 1

    with conn:
        execute_statements(conn)
        ensure_missing_columns(conn)
        convert_thread_tags(conn)
        normalize_timestamp_columns(conn)
        adjust_step_table(conn)
        execute_post_statements(conn)
        missing_tables = verify_tables(conn)

    if missing_tables:
        print("⚠️  Verification completed with missing tables.")
        return 2

    print("✅ Database ready for Chainlit persistence.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
