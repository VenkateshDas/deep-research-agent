CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- Default schema used by Agno for vector-backed resources.
CREATE SCHEMA IF NOT EXISTS ai;

-- Chainlit persistence tables (official schema from Chainlit docs)
-- Reference: https://docs.chainlit.io/data-layers/sqlalchemy
-- NOTE: Table names are lowercase to match Chainlit SQLAlchemyDataLayer expectations

CREATE TABLE IF NOT EXISTS users (
    id UUID PRIMARY KEY,
    identifier TEXT NOT NULL UNIQUE,
    metadata JSONB NOT NULL,
    "createdAt" TEXT
);

CREATE TABLE IF NOT EXISTS threads (
    id UUID PRIMARY KEY,
    "createdAt" TEXT,
    name TEXT,
    "userId" UUID,
    "userIdentifier" TEXT,
    tags TEXT[],
    metadata JSONB,
    FOREIGN KEY ("userId") REFERENCES users(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS steps (
    id UUID PRIMARY KEY,
    name TEXT DEFAULT '',
    type TEXT NOT NULL,
    "threadId" UUID NOT NULL,
    "parentId" UUID,
    streaming BOOLEAN DEFAULT false,
    "waitForAnswer" BOOLEAN,
    "isError" BOOLEAN,
    metadata JSONB,
    tags TEXT[],
    input TEXT,
    output TEXT,
    "createdAt" TEXT,
    command TEXT,
    start TEXT,
    "end" TEXT,
    generation JSONB,
    "showInput" TEXT,
    language TEXT,
    indent INT,
    "defaultOpen" BOOLEAN,
    FOREIGN KEY ("threadId") REFERENCES threads(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS elements (
    id UUID PRIMARY KEY,
    "threadId" UUID,
    type TEXT,
    url TEXT,
    "chainlitKey" TEXT,
    name TEXT NOT NULL,
    display TEXT,
    "objectKey" TEXT,
    size TEXT,
    page INT,
    language TEXT,
    "forId" UUID,
    mime TEXT,
    props JSONB,
    FOREIGN KEY ("threadId") REFERENCES threads(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS feedbacks (
    id UUID PRIMARY KEY,
    "forId" UUID NOT NULL,
    "threadId" UUID NOT NULL,
    value INT NOT NULL,
    comment TEXT,
    FOREIGN KEY ("threadId") REFERENCES threads(id) ON DELETE CASCADE
);
