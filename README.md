# Deep Research Agent

Multi-agent web research pipeline built with [Agno](https://docs.agno.com), self-hosted [SearXNG](https://docs.searxng.org), Playwright/httpx scraping, pgvector knowledge storage, and a [Chainlit](https://docs.chainlit.io) streaming UI.

Supports parallel subagent delegation for complex queries, automatic OpenRouter model fallback, persistent document/URL ingestion, and a 20-query evaluation harness.

## Architecture

```mermaid
flowchart TD
    User["User Query"] --> UI["Chainlit UI (src/app/main.py)"]
    UI --> Analyzer["Query Analyzer & Task Decomposer"]
    Analyzer --> Orch["Host Research Agent (Agno)"]
    Orch --> Spawner["Parallel Subagent Spawner\\n(src/tools/subagent_spawner.py)"]
    Spawner --> Search["Unified SearchTool\\nSearXNG -> httpx/Playwright -> Markitdown -> Rank"]
    Spawner --> KB["Persistent Knowledge Base\\n(Postgres + pgvector)"]
    Search --> Synth["Synthesis & Citations\\n(OpenRouter Multi-Model Fallback)"]
    KB --> Synth
    Synth --> UI
```

## Key Capabilities

- **Parallel subagent orchestration:** Decomposes multi-part queries and spawns focused subagents via `src/tools/subagent_spawner.py` with bounded concurrency (`src/agent/async_executor.py`).
- **Unified search pipeline:** Combines privacy-preserving SearXNG search, semaphore-controlled scraping (`httpx` by default, optional Playwright for JS pages), Markitdown HTML-to-Markdown conversion, and relevance ranking in one tool.
- **Persistent knowledge base:** Ingests uploaded PDF, DOCX, XLSX, TXT, and image files plus URLs into Postgres + `pgvector` with adaptive chunking and metadata enrichment (`src/core/chunking/`).
- **Multi-model fallback:** Routes calls through OpenRouter with automatic failover across configured models on rate limits or timeouts (`src/agent/model_manager.py`).
- **Evaluation suite:** Includes a 20-query benchmark (`evaluation_dataset.json`: 5 simple, 5 moderate, 5 complex, 5 comprehensive) plus unit and integration tests.

## Quick Start

```bash
git clone https://github.com/VenkateshDas/deep-research-agent.git
cd deep-research-agent
cp .env.example .env   # add OPENROUTER_API_KEY
docker compose up -d   # starts SearXNG, Redis, and pgvector
uv sync
uv run chainlit run src/app/main.py -w
```

Open `http://localhost:8000` once services are healthy. For JavaScript-heavy scraping, also run `uv run playwright install chromium`.

## Configuration

Key variables in `.env`:

| Variable | Description |
| --- | --- |
| `OPENROUTER_API_KEY` | Required API key for reasoning and fallback models |
| `SEARXNG_URL` | Self-hosted SearXNG endpoint (default `http://localhost:8080`) |
| `DATABASE_URL` | Postgres/pgvector connection string |
| `MAX_SEARCH_RESULTS` | URLs retrieved per search call |
| `MAX_CONCURRENT_SCRAPES` | Concurrency cap for page fetches |

## Evaluation & Tests

```bash
uv run pytest
uv run python scripts/test_evaluation.py
```

The dataset at `evaluation_dataset.json` covers 20 queries evenly distributed across `simple`, `moderate`, `complex`, and `comprehensive` tiers.

## Project Layout

```text
config/                  Postgres init SQL and SearXNG configuration
src/
  agent/                 Query analysis, task decomposition, subagent factory, model fallback, MCP
  app/                   Chainlit entrypoint, handlers, lifecycle, and session state
  core/                  Document readers, chunking strategies, knowledge manager, data layer
  optimization/          Caching, connection pooling, and performance helpers
  tools/                 Unified SearchTool, subagent spawner, KB ingestion, todo toolkit
  utils/                 Logging helpers
scripts/                 DB setup, deployment validation, and evaluation runners
tests/                   Unit tests for ingestion, MCP manager, and refactored components
evaluation_dataset.json  20-query research evaluation dataset
```

## License

MIT — see [LICENSE](LICENSE).
