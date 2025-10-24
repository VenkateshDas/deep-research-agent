"""Deep research agent using Agno framework with unified search tool."""
from typing import AsyncIterator, Any, List, Optional
from agno.agent import Agent
from agno.models.openai import OpenAIChat
from tools import SearchTool
from agent.model_manager import ModelManager
from utils.logger import setup_logger

logger = setup_logger("research_agent")

try:
    from agno.models.google import Gemini
except ImportError:  # pragma: no cover - optional dependency
    Gemini = None  # type: ignore


class ResearchAgent:
    """Deep research agent with unified search capabilities."""
    
    def __init__(
        self,
        model_provider: str,
        openrouter_api_key: str = "",
        openrouter_base_url: str = "https://openrouter.ai/api/v1",
        gemini_api_key: str = "",
        gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai/",
        searxng_url: str = "http://localhost:8080",
        max_search_results: int = 10,
        max_concurrent_scrapes: int = 5,
        search_depth: int = 2,
        database_url: str = "",
        agno_db_url: str = "",
        agno_db_schema: str = "ai",
        agno_pgvector_db_url: str = "",
        agno_pgvector_schema: str = "ai",
        agno_pgvector_table: str = "agent_knowledge",
    ):
        """
        Initialize research agent.
        
        Args:
            model_provider: Selected LLM provider (openrouter or gemini)
            openrouter_api_key: OpenRouter API key
            openrouter_base_url: OpenRouter base URL
            gemini_api_key: Google Gemini API key
            gemini_base_url: Google Gemini base URL
            searxng_url: SearXNG instance URL
            max_search_results: Maximum search results per query
            max_concurrent_scrapes: Maximum concurrent scraping operations
            search_depth: How many levels deep to research
            database_url: Base database URL shared across components (used as fallback)
            agno_db_url: Optional override for Agno async Postgres connection
            agno_db_schema: Schema to use for Agno metadata tables
            agno_pgvector_db_url: Optional override for Agno pgvector SQLAlchemy connection
            agno_pgvector_schema: Schema for pgvector tables
            agno_pgvector_table: Table name used for storing vectorized knowledge
        """
        self.model_manager = ModelManager(
            provider=model_provider,
            openrouter_api_key=openrouter_api_key,
            openrouter_base_url=openrouter_base_url,
            gemini_api_key=gemini_api_key,
            gemini_base_url=gemini_base_url,
        )
        self.model_provider = self.model_manager.provider
        self.searxng_url = searxng_url
        self.max_search_results = max_search_results
        self.max_concurrent_scrapes = max_concurrent_scrapes
        self.search_depth = search_depth
        self.database_url = database_url.strip()
        self.agno_db_url = agno_db_url.strip() or self.database_url
        self.agno_db_schema = (agno_db_schema or "ai").strip() or "ai"
        self.agno_pgvector_db_url = agno_pgvector_db_url.strip() or self.database_url
        self.agno_pgvector_schema = (
            (agno_pgvector_schema or self.agno_db_schema).strip() or self.agno_db_schema
        )
        self.agno_pgvector_table = (
            (agno_pgvector_table or "agent_knowledge").strip() or "agent_knowledge"
        )
        
        # Initialize unified search tool
        self.search_tool = SearchTool(
            searxng_url=searxng_url,
            max_results=max_search_results,
            max_concurrent_scrapes=max_concurrent_scrapes
        )

        # Shared database resources
        self.db = self._init_async_db()
        self.vector_store = None
        self.knowledge_base = self._init_pgvector_knowledge()
        
        # Create agent
        self.agent = self._create_agent()

    def _normalize_async_url(self, raw_url: str) -> str:
        """Ensure the connection string uses the asyncpg driver for SQLAlchemy."""
        if not raw_url:
            return raw_url
        url = raw_url.strip()
        if "+asyncpg" in url:
            return url
        if url.startswith("postgresql+psycopg://"):
            return url.replace("postgresql+psycopg://", "postgresql+asyncpg://", 1)
        if url.startswith("postgresql+psycopg2://"):
            return url.replace("postgresql+psycopg2://", "postgresql+asyncpg://", 1)
        if url.startswith("postgresql://"):
            return url.replace("postgresql://", "postgresql+asyncpg://", 1)
        if url.startswith("postgres://"):
            return url.replace("postgres://", "postgresql+asyncpg://", 1)
        return url

    def _normalize_sync_url(self, raw_url: str) -> str:
        """Normalize the connection string for synchronous SQLAlchemy operations."""
        if not raw_url:
            return raw_url
        url = raw_url.strip()
        if "+psycopg" in url or "+psycopg2" in url:
            return url
        if url.startswith("postgresql+asyncpg://"):
            return url.replace("postgresql+asyncpg://", "postgresql+psycopg://", 1)
        if url.startswith("postgresql://"):
            return url.replace("postgresql://", "postgresql+psycopg://", 1)
        if url.startswith("postgres://"):
            return url.replace("postgres://", "postgresql+psycopg://", 1)
        return url

    def _init_async_db(self):
        """Create Agno async Postgres database if configuration provided."""
        normalized_url = self._normalize_async_url(self.agno_db_url)
        if not normalized_url:
            logger.debug("No Agno database URL provided; running without persistent DB backend.")
            return None

        try:
            from agno.db.postgres import AsyncPostgresDb

            db = AsyncPostgresDb(db_url=normalized_url, db_schema=self.agno_db_schema)
            logger.info("Initialized Agno AsyncPostgresDb connection.")
            return db
        except ImportError as exc:  # pragma: no cover - depends on optional deps
            logger.warning(
                "Agno Postgres support unavailable. Install sqlalchemy, asyncpg, psycopg, and pgvector. "
                f"Reason: {exc}"
            )
        except Exception as exc:
            logger.error(f"Failed to initialize Agno AsyncPostgresDb: {exc}")
        return None

    def _init_pgvector_knowledge(self):
        """Configure pgvector-backed knowledge base if connection info is available."""
        normalized_url = self._normalize_sync_url(self.agno_pgvector_db_url)
        if not normalized_url or not self.agno_pgvector_table:
            logger.debug("pgvector configuration missing; skipping knowledge base setup.")
            return None

        try:
            from agno.knowledge import Knowledge
            from agno.vectordb.pgvector import PgVector

            self.vector_store = PgVector(
                table_name=self.agno_pgvector_table,
                schema=self.agno_pgvector_schema,
                db_url=normalized_url,
            )
            knowledge = Knowledge(
                name="agent_pgvector_knowledge",
                description="Persistent research knowledge stored in pgvector.",
                vector_db=self.vector_store,
                contents_db=self.db,
            )
            logger.info(
                "Configured pgvector knowledge base using table "
                f"{self.agno_pgvector_schema}.{self.agno_pgvector_table}"
            )
            return knowledge
        except ImportError as exc:  # pragma: no cover - depends on optional deps
            logger.warning(
                "pgvector support unavailable. Install sqlalchemy, psycopg, and pgvector packages. "
                f"Reason: {exc}"
            )
        except Exception as exc:
            logger.error(f"Failed to initialize pgvector knowledge base: {exc}")
        self.vector_store = None
        return None
        
    def _create_agent(self) -> Agent:
        """Create Agno agent with unified search tool."""
        self.model_manager.configure_client()
        current_model = self.model_manager.get_current_model()

        tool_limit = 5
        if self.model_provider == ModelManager.PROVIDER_GEMINI:
            if Gemini is None:  # pragma: no cover - handled by runtime env
                raise ImportError(
                    "Gemini provider selected but agno Google extras are not installed"
                )
            model = Gemini(id=current_model)
            tool_limit = 8
        else:
            model = OpenAIChat(
                id=current_model,
                api_key=self.model_manager.api_key,
                base_url=self.model_manager.base_url,
                role_map={
                    "system": "system",
                    "user": "user",
                    "assistant": "assistant",
                    "tool": "tool",
                    "model": "assistant",
                }
            )
        
        instructions = self._build_instructions()
        agent = Agent(
            name="Deep Research Agent",
            model=model,
            tools=[self.search_tool],
            tool_call_limit=tool_limit,
            instructions=instructions,
            markdown=True,
            stream_events=True,
            add_datetime_to_context=True,
            add_history_to_context=True,
            search_session_history=False,
            num_history_runs=3,
            db=self.db,
            enable_user_memories=self.db is not None,
            knowledge=self.knowledge_base,
            add_knowledge_to_context=self.knowledge_base is not None,
            debug_mode=True  # Enable debug logging
        )
        
        logger.info(
            f"Created agent with provider '{self.model_provider}' and model: {current_model}"
        )
        return agent

    def _build_instructions(self) -> List[str]:
        """Build base and provider-specific instructions for the agent."""
        base_instructions: List[str] = [
            "You are a deep research agent that performs comprehensive web research.",

            "# CRITICAL RULE: SEARCH FIRST, ANSWER SECOND",
            "- You MUST ALWAYS use the web_search tool BEFORE providing any answer",
            "- NEVER provide information from your training data or prior knowledge",
            "- NEVER fabricate, hallucinate, or guess information",
            "- Your ONLY source of information is the web_search tool",
            "- If you cannot find information via search, say so explicitly",

            "# Search Strategy",
            "- You have a HARD LIMIT of 5 total tool calls (searches) per query",
            "- Start with 1-2 broad searches to understand the topic",
            "- Only perform additional searches if critical information is missing",
            "- Each search returns up to 5 relevant sources with content snippets",
            "- DO NOT answer until you have completed at least one search",

            "# Using the web_search Tool",
            "The web_search tool automatically:",
            "  - Searches the web via SearXNG",
            "  - Scrapes and extracts content from URLs",
            "  - Converts HTML to clean Markdown format",
            "  - Ranks results by relevance to the query",
            "  - Returns formatted text with sources, URLs, and content snippets",

            "# Response Guidelines",
            "- Wait for search results before writing your response",
            "- Synthesize ONLY information from your search results",
            "- Always cite sources using [1], [2], [3] format with URLs at the end",
            "- Prioritize authoritative, recent, and highly relevant sources",
            "- Present information in a well-structured format with clear sections",
            "- If search results are insufficient, acknowledge limitations",

            "# Quality over Quantity",
            "- Focus on synthesizing quality information from fewer searches",
            "- Stop searching once you have sufficient information to answer",
            "- Searches beyond your limit will fail, so use them wisely",
            "- Better to do 2-3 targeted searches than exhaust all 5 slots"
        ]

        if self.model_provider == ModelManager.PROVIDER_GEMINI:
            base_instructions.extend([
                "# Gemini Deep Research Mode",
                "- After every search, assess coverage. If you have fewer than 3 distinct quality sources or gaps around policy, market size, adoption, patient impact, challenges, or outlook, issue another targeted search before answering.",
                "- Use recursive refinement: vary follow-up queries to cover regulations, funding landscape, clinical outcomes, startups, risks, and future outlook.",
                "- Maintain a running outline while researching. Update it when new themes emerge so the final answer reflects all key angles.",
                "- Never stop after a single short paragraph. Produce a multi-section report with headings such as Introduction, Current Adoption, Key Initiatives, Regulatory Landscape, Challenges, Opportunities, Outlook, and Remaining Gaps.",
                "- Each section must synthesize insights from multiple sources and include inline citations. Explicitly flag where evidence is weak or conflicting.",
                "- Close with a 'Next Research Steps' section that recommends additional queries or data sources the user could pursue.",
                "- Strive for at least 250 words (or 5 substantive paragraphs) unless the search tool returns no usable content.",
                "- Keep tool usage transparent: mention in the answer how many searches were run and why follow-up searches were required."
            ])

            # Align limit messaging with increased tool allowance
            for i, instruction in enumerate(base_instructions):
                if "HARD LIMIT of 5" in instruction:
                    base_instructions[i] = (
                        "- You have a HARD LIMIT of 8 total tool calls (searches) per query"
                    )
                    break

        return base_instructions
    
    async def arun_with_fallback(
        self,
        query: str,
        stream: bool = True,
        stream_intermediate_steps: bool = True
    ) -> AsyncIterator[Any]:
        """
        Run agent with automatic model fallback on errors.
        
        Args:
            query: Research query
            stream: Whether to stream response
            stream_intermediate_steps: Whether to stream tool calls
            
        Yields:
            Agent response events
        """
        max_retries = len(self.model_manager.all_models)
        retry_count = 0
        
        while retry_count < max_retries:
            try:
                logger.info(f"Running agent with query: {query}")
                
                # Run agent
                response_stream = self.agent.arun(
                    input=query,
                    stream=stream,
                    stream_intermediate_steps=stream_intermediate_steps
                )
                
                # Yield all events
                async for event in response_stream:
                    yield event
                
                # Success - reset to primary model for next run
                self.model_manager.reset_to_primary()
                return
                
            except Exception as e:
                error_type = type(e).__name__
                logger.error(f"Agent error ({error_type}): {str(e)}")
                
                # Check if we should fallback
                should_fallback = any([
                    'rate' in str(e).lower(),
                    'timeout' in str(e).lower(),
                    '429' in str(e),
                    '503' in str(e),
                    '404' in str(e),
                    'tool use' in str(e).lower(),
                    'unavailable' in str(e).lower()
                ])
                
                if should_fallback and self.model_manager.fallback_to_next_model():
                    retry_count += 1
                    # Recreate agent with new model
                    self.agent = self._create_agent()
                    logger.info(f"Retrying with fallback model (attempt {retry_count}/{max_retries})")
                    continue
                else:
                    # Non-recoverable error or no more fallbacks
                    raise
    
    def run(self, query: str) -> str:
        """
        Synchronous run method.
        
        Args:
            query: Research query
            
        Returns:
            Research response
        """
        import asyncio
        
        async def _run():
            result = ""
            async for event in self.arun_with_fallback(query, stream=False):
                if hasattr(event, 'content'):
                    result = event.content
            return result
        
        return asyncio.run(_run())
