"""Chainlit data layer configuration."""

from __future__ import annotations

import logging
from typing import Optional

import chainlit as cl
from chainlit.data.sql_alchemy import SQLAlchemyDataLayer
from chainlit.data.storage_clients.base import BaseStorageClient

from app.config import config
from utils.logger import setup_logger

logger = setup_logger("chainlit_data_layer", level=logging.DEBUG if config.enable_debug_logging else logging.INFO)


def _build_async_conn_url(raw_url: str) -> str:
    """Convert sync postgres URL to asyncpg-compatible form."""
    if raw_url.startswith("postgresql+asyncpg://"):
        return raw_url
    if raw_url.startswith("postgres://"):
        # Normalise legacy prefix to postgresql+asyncpg
        return raw_url.replace("postgres://", "postgresql+asyncpg://", 1)
    return raw_url.replace("postgresql://", "postgresql+asyncpg://", 1)


@cl.data_layer  # type: ignore[misc]
def get_data_layer() -> Optional[SQLAlchemyDataLayer]:
    """
    Configure SQLAlchemy data layer for Chainlit persistence.

    This enables:
    - Thread/conversation persistence to PostgreSQL
    - Step/message history storage
    - User session tracking
    - Chat history and resume functionality

    Note: File attachments won't be persisted without cloud storage (S3/Azure/GCS).
    For file persistence, configure a proper storage client instead of BaseStorageClient.
    """
    if not config.database_url:
        logger.warning("DATABASE_URL not set. Falling back to in-memory Chainlit storage.")
        return None

    async_conninfo = _build_async_conn_url(config.database_url)
    redacted_conninfo = async_conninfo
    if "@" in redacted_conninfo:
        creds, rest = redacted_conninfo.split("@", 1)
        redacted_conninfo = f"<credentials_hidden>@{rest}"

    logger.info("Configuring Chainlit SQLAlchemy data layer with %s", redacted_conninfo)

    # Use BaseStorageClient for basic persistence without cloud storage
    # This allows thread/message persistence but not file attachment storage
    return SQLAlchemyDataLayer(
        conninfo=async_conninfo,
        storage_provider=BaseStorageClient,
        show_logger=config.enable_debug_logging
    )
