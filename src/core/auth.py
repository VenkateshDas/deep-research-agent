"""Chainlit authentication configuration."""

from __future__ import annotations

import hashlib
import logging
import os
from typing import Optional

import chainlit as cl

from utils.logger import setup_logger

logger = setup_logger("chainlit_auth", level=logging.INFO)


def _hash_password(password: str) -> str:
    """
    Hash a password using SHA-256.

    Note: In production, use a proper password hashing library like bcrypt or argon2.
    """
    return hashlib.sha256(password.encode()).hexdigest()


@cl.password_auth_callback
def auth_callback(username: str, password: str) -> Optional[cl.User]:
    """
    Authenticate users with username and password.

    This enables:
    - User-specific chat history
    - Thread persistence per user
    - Secure access control

    Configuration:
    - Set CHAINLIT_AUTH_USERS in .env as comma-separated "username:password_hash" pairs
    - Or set CHAINLIT_AUTH_SECRET for a simple shared password

    Examples:
        # Simple shared password
        CHAINLIT_AUTH_SECRET=mysecretpassword

        # Multiple users (password hashes)
        CHAINLIT_AUTH_USERS=admin:hash1,user1:hash2,user2:hash3

    Note: In production, use proper password hashing (bcrypt/argon2) and
          store credentials securely (database, secrets manager).
    """
    # Check for simple shared password (development/demo mode)
    auth_secret = os.getenv("CHAINLIT_AUTH_SECRET", "").strip()
    if auth_secret and password == auth_secret:
        logger.info(f"User authenticated with shared secret: {username}")
        return cl.User(
            identifier=username,
            metadata={"role": "user", "provider": "password"}
        )

    # Check for configured users with password hashes
    auth_users = os.getenv("CHAINLIT_AUTH_USERS", "").strip()
    if auth_users:
        user_credentials = {}
        for user_entry in auth_users.split(","):
            if ":" in user_entry:
                user, pwd_hash = user_entry.split(":", 1)
                user_credentials[user.strip()] = pwd_hash.strip()

        # Verify username and password hash
        if username in user_credentials:
            input_hash = _hash_password(password)
            if input_hash == user_credentials[username]:
                logger.info(f"User authenticated: {username}")
                return cl.User(
                    identifier=username,
                    metadata={"role": "user", "provider": "password"}
                )
            else:
                logger.warning(f"Failed authentication attempt for user: {username}")
                return None
        else:
            logger.warning(f"Unknown user attempted login: {username}")
            return None

    # No authentication configured - allow everyone in development mode
    logger.warning(
        "No authentication configured (CHAINLIT_AUTH_SECRET or CHAINLIT_AUTH_USERS). "
        "Allowing all users. Set authentication in production!"
    )
    return cl.User(
        identifier=username or "anonymous",
        metadata={"role": "user", "provider": "password"}
    )
