"""Deep research agent using Agno framework with unified search tool."""
from typing import AsyncIterator, Any, List, Optional
from agno.agent import Agent
from agno.models.openai import OpenAIChat
from tools import KnowledgeIngestionTool, KnowledgeSearchTool, SearchTool
from agent.model_manager import ModelManager
from utils.logger import setup_logger
from core import get_knowledge_manager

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

        self.knowledge_manager = get_knowledge_manager()

        # Initialize tools
        self.search_tool = SearchTool(
            searxng_url=searxng_url,
            max_results=max_search_results,
            max_concurrent_scrapes=max_concurrent_scrapes
        )
        self.knowledge_search_tool = KnowledgeSearchTool()
        self.knowledge_tool = KnowledgeIngestionTool()

        # Shared database resources
        self.db = self.knowledge_manager.async_db
        self.vector_store = self.knowledge_manager.vector_db
        self.knowledge_base = self.knowledge_manager.knowledge

        # Create agent
        self.agent = self._create_agent()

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
            tools=[self.knowledge_search_tool, self.search_tool, self.knowledge_tool],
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
            add_knowledge_to_context=False,  # Disabled - using explicit knowledge_search tool instead
            debug_mode=True  # Enable debug logging
        )
        
        logger.info(
            f"Created agent with provider '{self.model_provider}' and model: {current_model}"
        )
        return agent

    def _build_instructions(self) -> List[str]:
        """Build base and provider-specific instructions for the agent."""
        base_instructions: List[str] = [
            "You are a deep research agent that combines an internal knowledge base with live web research.",

            "# Tool Priority and Usage",
            "1. **knowledge_search** - ALWAYS use this FIRST to search uploaded documents and stored content",
            "2. **web_search** - Use this for live web information or when knowledge_search returns no results",
            "3. **knowledge_ingestion** - Use only when user explicitly asks to 'remember' or 'store' a URL",

            "# Knowledge Base Search (Most Important)",
            "- ALWAYS call knowledge_search tool FIRST before any web search",
            "- When the user references an uploaded file (PDFs, documents) or stored URL, use knowledge_search",
            "- The knowledge_search tool returns structured results with [1], [2], [3] source numbers",
            "- CITE these sources properly: 'According to [1], ...' or 'As stated in [2], ...'",
            "- Include the document name from the source header when referencing it",
            "- If knowledge_search returns 'No results found', acknowledge this and then use web_search",

            "# Web Search Strategy",
            "- Limit yourself to at most 5 web searches per query (8 for Gemini).",
            "- Use web search to augment or validate knowledge-base findings or when no relevant knowledge exists.",
            "- Prefer 1-2 targeted searches; expand only if key information is missing.",
            "- Web search also returns structured results with sources - cite these using [1], [2], [3] format.",

            "# Citation Requirements",
            "- ALWAYS cite sources using [1], [2], [3] format",
            "- For knowledge base results: '[1] {document_name}' or '[2] {file_name}.pdf'",
            "- For web results: '[1] {page_title}' with URL provided in the sources section",
            "- Mix knowledge and web citations if using both: '[1] from KB, [2] from web, [3] from KB'",
            "- At the end of your response, provide a 'References' section listing what [1], [2], [3] refer to",

            "# Response Guidelines",
            "- Synthesize information from knowledge results first, then web results if used.",
            "- Present information in structured sections and note any gaps or limitations.",
            "- Be explicit about which sources are from internal knowledge vs external web",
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

        base_instructions.extend([
            "# Knowledge Management",
            "- When the user explicitly asks to 'remember', 'store', or 'add to knowledge base', call the knowledge_ingestion tool with the provided URL.",
            "- Confirm successful storage and summarize what was captured.",
            "- Do not ingest URLs without an explicit user request.",
        ])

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
