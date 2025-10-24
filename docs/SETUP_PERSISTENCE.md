# Chainlit Data Persistence & Authentication Setup

This guide explains how to enable chat history, data persistence, and user authentication in your Deep Research Agent application.

## Overview

The application now supports:
- ✅ **Thread Persistence** - Conversations are saved to PostgreSQL
- ✅ **Chat History** - Users can view and resume previous conversations
- ✅ **User Authentication** - Secure access with username/password
- ✅ **User Sessions** - Isolated chat sessions per user
- ✅ **Step/Message Logging** - All messages and tool calls are persisted

## Prerequisites

1. **PostgreSQL Database** - Required for data persistence
2. **Chainlit 2.0+** - Already included in dependencies
3. **asyncpg** - Already included in dependencies

## Quick Start

### 1. Database Setup

The database is automatically initialized with the correct schema. Ensure your `.env` file has:

```bash
DATABASE_URL=postgresql://agent_user:agent_pass@localhost:5432/agent_db
```

Start the database (if using Docker Compose):

```bash
docker-compose up -d postgres
```

### 2. Enable Authentication (Recommended)

For chat history to work, users must be authenticated. Choose one of these methods:

#### Option A: Simple Shared Password (Development/Demo)

Add to your `.env` file:

```bash
CHAINLIT_AUTH_SECRET=mysecretpassword
```

Any username with this password will be authenticated.

#### Option B: Multiple Users with Hashed Passwords (Production)

1. Generate password hashes:

```bash
python3 -c "import hashlib; print(hashlib.sha256(b'your_password').hexdigest())"
```

2. Add to your `.env` file:

```bash
CHAINLIT_AUTH_USERS=admin:5e884898da28047151d0e56f8dc6292773603d0d6aabbdd62a11ef721d1542d8,user1:hash2,user2:hash3
```

Format: `username:password_hash,username2:password_hash2`

### 3. Start the Application

```bash
uv run chainlit run src/app/main.py
```

### 4. Test Data Persistence

1. **Login** with your credentials (if authentication is enabled)
2. **Start a conversation** - Send a message and get a response
3. **Refresh the page** - Your conversation should persist
4. **Click the history icon** (sidebar) - See your previous conversations
5. **Resume a conversation** - Click on a previous chat to continue

## Features Enabled

### Chat History

- View all previous conversations in the sidebar
- Click on any conversation to resume it
- Conversations are stored per user
- Thread names are automatically generated from the first message

### Data Persistence

The following data is persisted to PostgreSQL:

| Table | Description |
|-------|-------------|
| `User` | User accounts and metadata |
| `Thread` | Conversation threads (one per chat session) |
| `Step` | Individual messages and tool calls |
| `Element` | UI elements (note: file attachments require cloud storage) |
| `Feedback` | User feedback on messages |

### User Sessions

Each user has isolated:
- Chat history (only their conversations)
- Active sessions (concurrent chats supported)
- User metadata (role, authentication provider)

## Architecture

### Data Layer (`src/core/data_layer.py`)

- Uses `SQLAlchemyDataLayer` with asyncpg driver
- Automatically converts `postgresql://` to `postgresql+asyncpg://`
- Uses `BaseStorageClient` for basic persistence
- Note: File attachments need cloud storage (S3/Azure/GCS)

### Authentication (`src/core/auth.py`)

- Password-based authentication with `@cl.password_auth_callback`
- Supports shared password or multiple users with hashed passwords
- Extensible for OAuth, header auth, or custom providers

### Main Application (`src/app/main.py`)

- `@cl.on_chat_start` - Initializes new conversations
- `@cl.on_chat_resume` - Resumes previous conversations
- `@cl.on_message` - Handles user messages
- Both imports registered at startup for proper initialization

## Database Schema

Tables are automatically created on first run:

```sql
-- Users
CREATE TABLE "User" (
    "id" UUID PRIMARY KEY,
    "identifier" TEXT NOT NULL UNIQUE,
    "metadata" JSONB NOT NULL,
    "createdAt" TEXT
);

-- Conversation Threads
CREATE TABLE "Thread" (
    "id" UUID PRIMARY KEY,
    "createdAt" TEXT,
    "name" TEXT,
    "userId" UUID REFERENCES "User"("id"),
    "metadata" JSONB,
    "tags" TEXT[]
);

-- Messages and Tool Calls
CREATE TABLE "Step" (
    "id" UUID PRIMARY KEY,
    "name" TEXT DEFAULT '',
    "type" TEXT NOT NULL,
    "threadId" UUID NOT NULL REFERENCES "Thread"("id"),
    "streaming" BOOLEAN DEFAULT false,
    "input" TEXT,
    "output" TEXT,
    ...
);

-- And more: Element, Feedback tables
```

## Configuration Reference

### Environment Variables

```bash
# Database (Required)
DATABASE_URL=postgresql://user:pass@host:5432/dbname

# Authentication (Optional but recommended)
CHAINLIT_AUTH_SECRET=shared_password          # Simple mode
CHAINLIT_AUTH_USERS=user1:hash1,user2:hash2  # Multi-user mode

# Chainlit
CHAINLIT_HOST=0.0.0.0
CHAINLIT_PORT=8000
```

### Checking Database Contents

```bash
# Connect to database
psql postgresql://agent_user:agent_pass@localhost:5432/agent_db

# Check users
SELECT * FROM "User";

# Check threads
SELECT id, name, "userId", "createdAt" FROM "Thread" ORDER BY "createdAt" DESC;

# Check messages
SELECT "threadId", type, "input", "output" FROM "Step" ORDER BY "createdAt" DESC LIMIT 10;
```

## Troubleshooting

### Chat history not showing

1. **Check authentication** - Users must be logged in
2. **Check database** - Verify `DATABASE_URL` is set correctly
3. **Check logs** - Look for "Configuring Chainlit SQLAlchemy data layer"
4. **Check database tables** - Run `\dt` in psql to verify tables exist

### Authentication not working

1. **Check .env file** - Ensure `CHAINLIT_AUTH_SECRET` or `CHAINLIT_AUTH_USERS` is set
2. **Check password hash** - Verify hash generation is correct
3. **Check logs** - Look for authentication warnings/errors
4. **Try simple mode** - Use `CHAINLIT_AUTH_SECRET` for testing

### Database errors

1. **Check PostgreSQL is running** - `docker-compose ps`
2. **Check connection** - `psql $DATABASE_URL`
3. **Re-initialize tables** - See `config/postgres/init.sql`
4. **Check constraints** - Ensure schema matches expected format

## Advanced Configuration

### Cloud Storage for File Attachments

To persist file attachments, configure cloud storage:

```python
# src/core/data_layer.py
from chainlit.data.storage_clients import AzureStorageClient

@cl.data_layer
def get_data_layer():
    return SQLAlchemyDataLayer(
        conninfo=async_conninfo,
        storage_provider=AzureStorageClient(...)  # Configure your provider
    )
```

Supported providers:
- AWS S3 (via `boto3`)
- Azure Blob Storage (via `azure-storage-blob`)
- Google Cloud Storage (via `google-cloud-storage`)

### OAuth Authentication

For production deployments, consider OAuth:

```python
# src/core/auth.py
@cl.oauth_callback
def oauth_callback(provider_id, token, raw_user_data, default_user):
    # Validate user
    return default_user
```

Set provider environment variables (see Chainlit OAuth docs).

### Custom User Metadata

Extend user metadata for advanced features:

```python
return cl.User(
    identifier=username,
    metadata={
        "role": "admin",  # User role
        "provider": "password",  # Auth provider
        "team": "research",  # Team/org
        "permissions": ["read", "write"],  # Custom permissions
    }
)
```

## Security Best Practices

1. **Never commit `.env` files** - Use `.env.example` as template
2. **Use password hashing** - bcrypt or argon2 in production
3. **Enable HTTPS** - Use reverse proxy (nginx/caddy) with SSL
4. **Rotate secrets** - Change `CHAINLIT_AUTH_SECRET` periodically
5. **Limit permissions** - Database user should have minimal required privileges
6. **Backup database** - Regular backups of PostgreSQL data
7. **Monitor logs** - Watch for authentication failures and errors

## Resources

- [Chainlit Data Persistence Docs](https://docs.chainlit.io/data-persistence/history)
- [Chainlit Authentication Docs](https://docs.chainlit.io/authentication/overview)
- [Official Chainlit Data Layer](https://github.com/Chainlit/chainlit-datalayer)
- [PostgreSQL Documentation](https://www.postgresql.org/docs/)

## Support

If you encounter issues:
1. Check this documentation
2. Review application logs
3. Check database contents
4. Consult Chainlit documentation
5. Open an issue with detailed error logs
