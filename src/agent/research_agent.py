"""Deep research agent using Agno framework with unified search tool."""
import os
from dataclasses import dataclass
from typing import AsyncIterator, Any, Dict, List, Optional, Sequence

from agno.agent import Agent
from agno.models.openai import OpenAIChat
from agno.tools.knowledge import KnowledgeTools
from agno.tools.reasoning import ReasoningTools
from agno.media import Image
from agno.team import Team

from tools import KnowledgeIngestionTool, WebSearchTool, TodoToolkit
from tools.subagent_spawner import create_spawn_subagents_tool
from agent.model_manager import ModelManager
from agent.query_refiner import QueryRefiner
from agent.subagent_factory import SubagentFactory, SubagentSpec
from agent.async_executor import AsyncExecutionEngine
from agent.query_analyzer import QueryAnalyzer, QueryAnalysis
from agent.task_decomposer import TaskDecomposer
from utils.logger import setup_logger
from core import get_knowledge_manager

# Phoenix observability imports
try:
    from openinference.instrumentation.agno import AgnoInstrumentor
    from openinference.instrumentation.openai import OpenAIInstrumentor
    import phoenix as px
    from phoenix.otel import register
    PHOENIX_AVAILABLE = True
except ImportError:
    PHOENIX_AVAILABLE = False
    logger = setup_logger("research_agent")
    logger.warning("Phoenix observability packages not available. Install arize-phoenix and openinference-instrumentation packages.")

logger = setup_logger("research_agent")

@dataclass
class ResearchConfig:
    """Configuration for research query handling."""
    min_searches: int
    min_sources: int
    min_sections: List[str]
    
    @classmethod
    def get_config(cls, provider: str) -> 'ResearchConfig':
        """Get provider-specific configuration."""
        configs = {
            "gemini": cls(
                min_searches=8,
                min_sources=6,
                min_sections=[
                    "Introduction", "Current State", "Key Developments", 
                    "Analysis", "Challenges", "Opportunities", 
                    "Future Outlook", "Implications"
                ]
            ),
            "default": cls(
                min_searches=5,
                min_sources=5,
                min_sections=[
                    "Introduction", "Current State", "Analysis", 
                    "Challenges", "Opportunities", "Outlook"
                ]
            )
        }
        return configs.get(provider, configs["default"])


class ResearchAgent:
    """Deep research agent with unified search capabilities."""

    def __init__(
        self,
        model_provider: str = ModelManager.PROVIDER_OPENROUTER,
        openrouter_api_key: str = "",
        openrouter_base_url: str = "https://openrouter.ai/api/v1",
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
        enable_phoenix_tracing: bool = True,
    ):
        # Initialize processing state tracking
        self._is_processing_message = False
        self._pending_model_update = False
        self._pending_team_refresh = False  # From HEAD - for team rebuild tracking
        self._current_deep_research_mode = False  # From incoming - for deep mode tracking
        """
        Initialize research agent.

        Args:
            model_provider: Selected LLM provider (defaults to OpenRouter)
            openrouter_api_key: OpenRouter API key
            openrouter_base_url: OpenRouter base URL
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
            enable_phoenix_tracing: Whether to enable Phoenix observability tracing
        """
        if model_provider and model_provider.strip().lower() != ModelManager.PROVIDER_OPENROUTER:
            logger.warning(
                "Model provider '%s' is no longer supported; defaulting to OpenRouter.",
                model_provider,
            )

        # Import config to get optimization settings
        from app.config import get_config
        self._config = get_config()
        self._use_team = getattr(self._config, "enable_research_team", True)
        self._team_share_member_interactions = getattr(
            self._config, "research_team_share_interactions", True
        )
        self._team_delegate_all = getattr(self._config, "research_team_delegate_all", False)

        self.model_manager = ModelManager(
            provider=ModelManager.PROVIDER_OPENROUTER,
            openrouter_api_key=openrouter_api_key,
            openrouter_base_url=openrouter_base_url,
            openai_api_key=os.getenv("OPENAI_API_KEY", ""),
            openai_base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            use_nitro=self._config.openrouter_use_nitro,
        )
        self.model_provider = self.model_manager.provider
        self.research_config = ResearchConfig.get_config(self.model_provider)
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

        # Initialize Phoenix tracing if enabled and available
        self.enable_phoenix_tracing = enable_phoenix_tracing and PHOENIX_AVAILABLE
        if self.enable_phoenix_tracing:
            try:
                # Configure for self-hosted Phoenix
                os.environ["PHOENIX_COLLECTOR_ENDPOINT"] = "http://phoenix:4317"
                # Remove hosted Phoenix settings if they exist
                os.environ.pop("PHOENIX_API_KEY", None)
                os.environ.pop("OTEL_EXPORTER_OTLP_HEADERS", None)
                os.environ.pop("PHOENIX_CLIENT_HEADERS", None)

                # Register Phoenix tracer provider for the research agent project
                tracer_provider = register(project_name="agno-research-agent")
                # Instrument Agno and OpenAI for tracing
                AgnoInstrumentor().instrument(tracer_provider=tracer_provider)
                OpenAIInstrumentor().instrument(tracer_provider=tracer_provider)
                logger.info("Phoenix observability tracing enabled for Agno and OpenAI (self-hosted)")
            except Exception as e:
                logger.warning(f"Failed to initialize Phoenix tracing: {e}")
                self.enable_phoenix_tracing = False
        else:
            if enable_phoenix_tracing and not PHOENIX_AVAILABLE:
                logger.warning("Phoenix tracing requested but packages not available")
            logger.info("Phoenix observability tracing disabled")

        # Initialize knowledge manager with lazy loading support
        self._knowledge_manager = None
        self._knowledge_base = None
        self._db = None
        self._vector_store = None
        self._lazy_load_kb = self._config.lazy_load_knowledge_base

        # Helper utilities deriving from model manager
        # Create lightweight Agno agent for query refinement
        self.query_refiner_agent = self._create_query_refiner_agent()
        
        # Use a cheaper/faster model specifically for query refinement
        # Check for environment variable to override default refiner model
        refiner_model = os.getenv("QUERY_REFINER_MODEL", None)
        refiner_callable = self.model_manager.get_refiner_chat_callable(refiner_model=refiner_model)
        
        self.query_refiner = QueryRefiner(
            llm_callable=refiner_callable,
            agno_agent=self.query_refiner_agent
        )
        self.embedding_callable = self.model_manager.get_embedding_callable()

        # Initialize tools with config-driven optimization settings
        self.search_tool = WebSearchTool(
            searxng_url=searxng_url,
            max_results=max_search_results,
            max_concurrent_scrapes=max_concurrent_scrapes,
            search_depth=search_depth,
            query_refiner=self.query_refiner,
            embedding_callable=self.embedding_callable,
            enable_semantic_ranking=self._config.enable_semantic_ranking,
            enable_query_refinement=self._config.enable_query_refinement,
            query_refinement_timeout=self._config.query_refinement_timeout,
        )
        # Replace legacy KnowledgeSearchTool with Agno KnowledgeTools (think/search/analyze)
        if self.knowledge_base is not None:
            self.knowledge_toolkit = KnowledgeTools(
                knowledge=self.knowledge_base,
                enable_think=True,
                enable_search=True,
                enable_analyze=True,
                add_instructions=True,
                add_few_shot=True,
            )
        else:
            logger.warning("Knowledge base not available; skipping KnowledgeTools initialization")
            self.knowledge_toolkit = None
        
        # Initialize knowledge ingestion tool with callback to refresh snapshot
        self.knowledge_tool = KnowledgeIngestionTool(
            on_ingestion_success=self.refresh_knowledge_snapshot
        )

        # Initialize TodoToolkit for task planning and tracking
        self.todo_toolkit = TodoToolkit()

        # Add reasoning tools for enhanced reasoning capabilities
        if ReasoningTools is not None:
            self.reasoning_toolkit = ReasoningTools(
                add_instructions=True,
                add_few_shot=True,
            )
            logger.info("Initialized reasoning tools for enhanced reasoning capabilities")
        else:
            self.reasoning_toolkit = None
            logger.warning("Reasoning tools not available; skipping initialization")
        
        self._base_tools: List[Any] = []

        # Add tools to base_tools in order of priority
        if self.reasoning_toolkit is not None:
            self._base_tools.append(self.reasoning_toolkit)
        if self.knowledge_toolkit is not None:
            self._base_tools.append(self.knowledge_toolkit)
        self._base_tools.append(self.search_tool)
        self._base_tools.append(self.knowledge_tool)
        self._base_tools.append(self.todo_toolkit)
        self._mcp_toolkit: Optional[Any] = None

        # Initialize SubagentFactory for creating specialized research agents
        self.subagent_factory = SubagentFactory(
            model_manager=self.model_manager,
            tool_registry=self._create_tool_registry()
        )
        logger.info("Initialized SubagentFactory for multi-agent research")

        # Initialize AsyncExecutionEngine for parallel agent execution
        self.async_executor = AsyncExecutionEngine(
            success_threshold=0.7,  # 70% of agents must succeed
            max_concurrent=10       # Up to 10 agents in parallel
        )
        logger.info("Initialized AsyncExecutionEngine for parallel execution")

        # Initialize QueryAnalyzer for complexity classification
        self.query_analyzer = QueryAnalyzer()
        logger.info("Initialized QueryAnalyzer for query complexity analysis")

        # Initialize TaskDecomposer for generating subagent specs
        self.task_decomposer = TaskDecomposer(
            tool_registry=self._create_tool_registry()
        )
        logger.info("Initialized TaskDecomposer for dynamic task decomposition")

        # Initialize spawn_subagents tool for Anthropic-style parallel subagent execution
        self.spawn_subagents_tool = create_spawn_subagents_tool(
            agent_factory=self.subagent_factory,
            model_manager=self.model_manager
        )
        # Add spawn_subagents tool to base tools for deep research member
        self._base_tools.append(self.spawn_subagents_tool)
        logger.info("Initialized spawn_subagents tool for parallel subagent orchestration")

        # Create agent
        self.agent = self._create_agent()
        self.research_team: Optional[Team] = None
        if self._use_team:
            self.research_team = self._create_team()
            if self.research_team is None:
                logger.warning(
                    "Research team initialization failed; continuing with single-agent fallback"
                )

    @property
    def knowledge_manager(self):
        """Lazy-load knowledge manager on first access."""
        if self._knowledge_manager is None:
            if not self._lazy_load_kb:
                # Load immediately if lazy loading disabled
                self._knowledge_manager = get_knowledge_manager()
                logger.info("Knowledge manager loaded immediately (lazy loading disabled)")
            else:
                # Lazy load on first access
                logger.info("Lazy-loading knowledge manager on first access")
                self._knowledge_manager = get_knowledge_manager()
        return self._knowledge_manager

    @property
    def knowledge_base(self):
        """Lazy-load knowledge base on first access."""
        if self._knowledge_base is None and self.knowledge_manager is not None:
            self._knowledge_base = self.knowledge_manager.knowledge
        return self._knowledge_base

    @property
    def db(self):
        """Lazy-load database on first access."""
        if self._db is None and self.knowledge_manager is not None:
            self._db = self.knowledge_manager.async_db
        return self._db

    @property
    def vector_store(self):
        """Lazy-load vector store on first access."""
        if self._vector_store is None and self.knowledge_manager is not None:
            self._vector_store = self.knowledge_manager.vector_db
        return self._vector_store

    def _create_query_refiner_agent(self) -> Agent:
        """Create a lightweight Agno agent for query refinement."""
        self.model_manager.configure_client()
        # Use environment variable if set, otherwise use default refiner model
        refiner_model = os.getenv("QUERY_REFINER_MODEL", None)
        current_model = refiner_model or self.model_manager.get_default_refiner_model()

        model = OpenAIChat(
            id=current_model,
            api_key=self.model_manager.api_key,
            base_url=self.model_manager.base_url
        )

        refiner_agent = Agent(
            name="Query Refiner",
            model=model,
            tools=[],  # No tools needed for simple JSON generation
            instructions="You are a query optimization assistant. Always respond with valid JSON only.",
            markdown=False,
            stream_events=False,
        )

        logger.info(f"Created query refiner agent with model: {current_model}")
        return refiner_agent

    def _calculate_tool_limit(self, query: str = "", deep_research_mode: bool = False) -> int:
        """
        Calculate dynamic tool call limit based on query complexity and deep research mode.

        Args:
            query: The user's query (optional, used for dynamic calculation)
            deep_research_mode: Whether deep research mode is enabled (default: False)

        Returns:
            Tool call limit (5-20 depending on complexity and mode)
        """
        if not self._config.dynamic_tool_limits:
            # If deep research mode is on, still increase limit even if dynamic limits disabled
            return 15 if deep_research_mode else 5

        # Deep research mode significantly increases tool limits
        if deep_research_mode:
            base_limit = 18  # Maximum research depth
            logger.info(f"Deep research mode enabled - tool limit set to {base_limit}")
            return base_limit

        # Dynamic limits based on query complexity indicators
        base_limit = 5

        # Check for research indicators
        research_keywords = [
            'research', 'analyze', 'compare', 'comprehensive', 'detailed',
            'in-depth', 'thorough', 'investigate', 'explore', 'study'
        ]
        query_lower = query.lower()

        if any(keyword in query_lower for keyword in research_keywords):
            base_limit = 12  # Complex research queries
        elif len(query.split()) > 20:
            base_limit = 10  # Long queries
        elif '?' in query and query.count('?') > 1:
            base_limit = 8   # Multiple questions
        else:
            base_limit = 5   # Simple queries

        logger.info(f"Dynamic tool limit set to {base_limit} for query complexity")
        return base_limit

    def _build_chat_model(self, model_id: Optional[str] = None) -> tuple[str, OpenAIChat]:
        """Create an OpenAIChat wrapper for the requested model id."""
        self.model_manager.configure_client()
        resolved_model = model_id or self.model_manager.get_current_model()
        chat_model = OpenAIChat(
            id=resolved_model,
            api_key=self.model_manager.api_key,
            base_url=self.model_manager.base_url,
            role_map={
                "system": "system",
                "user": "user",
                "assistant": "assistant",
                "tool": "tool",
                "model": "assistant",
            },
        )
        return resolved_model, chat_model

    def _instantiate_chat_model(self, model_id: str) -> OpenAIChat:
        """Create a fresh chat model instance for specialists using the given id."""
        _, chat_model = self._build_chat_model(model_id)
        return chat_model

    def _create_agent(self, query: str = "") -> Agent:
        """Create the host agent for simple query handling and routing.
        
        The host agent classifies queries and either answers simple questions
        directly or delegates research to the deep research member agent.
        """
        current_model, model = self._build_chat_model()
        
        instructions = self._build_host_instructions()
        agent = Agent(
            name="Host Agent",
            model=model,
            tools=[],  # No tools - routes decisions to member agent via team
            tool_call_limit=0,
            instructions=instructions,
            markdown=True,
            stream_events=True,
            add_datetime_to_context=True,
            add_history_to_context=True,
            search_session_history=False,
            num_history_runs=3,
            db=self.db,
            enable_user_memories=self.db is not None,
            knowledge=None,  # Host doesn't access KB directly
            add_knowledge_to_context=False,
            search_knowledge=False,
            debug_mode=True
        )

        logger.info(
            f"Created host agent with provider '{self.model_provider}' and model: {current_model}"
        )
        return agent

    def _create_deep_research_member(self, query: str = "", deep_research_mode: bool = False) -> Optional[Agent]:
        """Create the deep research member agent that performs comprehensive research.

        This agent has access to all research tools and performs detailed investigations
        on queries delegated from the host agent.

        Args:
            query: The query to research (used for tool limit calculation)
            deep_research_mode: If True, uses deep research instructions; if False, uses normal research instructions
        """
        tool_limit = self._calculate_tool_limit(query, deep_research_mode)
        current_model, model = self._build_chat_model()

        # Select instructions based on deep_research_mode
        if deep_research_mode:
            instructions = self._build_deep_research_member_instructions()
        else:
            instructions = self._build_normal_research_member_instructions()

        tools = self._current_tools()

        if not tools:
            logger.warning("No tools available for deep research member agent")
            return None

        agent = Agent(
            name="Deep Research Agent",
            role="Comprehensive research specialist",
            model=model,
            tools=tools,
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
            add_knowledge_to_context=False,
            search_knowledge=False,
            debug_mode=True
        )
        
        logger.info(
            f"Created deep research member agent with provider '{self.model_provider}' and model: {current_model}"
        )
        return agent

    def _current_tools(self) -> List[Any]:
        """Return the current tool list including optional MCP toolkit."""
        tools: List[Any] = []
        
        # Check if search tool is enabled via Chainlit user session
        search_tool_enabled = True  # Default to enabled
        try:
            import chainlit as cl
            search_tool_enabled = cl.user_session.get("search_tool_enabled", True)
        except Exception:
            # If Chainlit session is not available, default to enabled
            pass
        
        for tool in self._base_tools:
            if tool is None:  # Skip None tools (like knowledge_toolkit if KB unavailable)
                continue
            
            # Conditionally skip search tool if disabled
            if tool == self.search_tool and not search_tool_enabled:
                logger.debug("Search tool disabled by user setting, skipping")
                continue
            
            tools.append(tool)
        
        # Only add MCP toolkit if it's properly connected and has functions
        if self._mcp_toolkit:
            # Check if toolkit is usable (has functions or is properly connected)
            try:
                if hasattr(self._mcp_toolkit, 'functions') and self._mcp_toolkit.functions:
                    tools.append(self._mcp_toolkit)
                elif hasattr(self._mcp_toolkit, 'is_connected') and self._mcp_toolkit.is_connected():
                    tools.append(self._mcp_toolkit)
                else:
                    # Toolkit exists but might not be connected - skip it to avoid blocking
                    logger.debug("MCP toolkit exists but appears not connected, skipping")
            except Exception as exc:
                logger.warning("Error checking MCP toolkit state, skipping: %s", exc)
        return tools

    def _create_tool_registry(self) -> Dict[str, Any]:
        """Create registry of available tools for subagent factory.

        Returns:
            Dictionary mapping tool names to tool instances
        """
        registry = {
            "search_tool": self.search_tool,
            "knowledge_toolkit": self.knowledge_toolkit,
            "reasoning_toolkit": self.reasoning_toolkit,
            "knowledge_ingestion_tool": self.knowledge_tool,
            "todo_toolkit": self.todo_toolkit
        }

        # Add MCP toolkit if available
        if self._mcp_toolkit:
            registry["mcp_toolkit"] = self._mcp_toolkit

        return registry

    def _gather_specialist_tools(self, *toolkits: Optional[Any]) -> List[Any]:
        """[DEPRECATED] Collect non-null toolkits for a specialist.
        
        This method is deprecated as part of the refactor from 4-specialist model
        to host+member model. Use _current_tools() instead for gathering all tools.
        
        Kept for backward compatibility only.
        """
        logger.warning("_gather_specialist_tools() is deprecated; use _current_tools() instead")
        collected = [tool for tool in toolkits if tool is not None]
        if self._mcp_toolkit:
            collected.append(self._mcp_toolkit)
        return collected

    def _create_specialist_agent(
        self,
        *,
        name: str,
        role: str,
        instructions: List[str],
        tools: Sequence[Any],
        model_id: str,
        attach_knowledge: bool = False,
        add_history: bool = False,
        search_knowledge: bool = False,
    ) -> Optional[Agent]:
        """[DEPRECATED] Create a specialist agent if the required tools are available.
        
        This method is deprecated as part of the refactor from 4-specialist model
        to host+member model. Use _create_deep_research_member() instead.
        
        Kept for backward compatibility only.
        """
        logger.warning("_create_specialist_agent() is deprecated; use _create_deep_research_member() instead")
        tool_list = [tool for tool in tools if tool is not None]
        if not tool_list:
            return None
        if attach_knowledge and self.knowledge_base is None:
            return None

        specialist_model = self._instantiate_chat_model(model_id)
        return Agent(
            name=name,
            role=role,
            model=specialist_model,
            tools=tool_list,
            instructions=instructions,
            markdown=True,
            add_datetime_to_context=True,
            add_name_to_context=True,
            add_history_to_context=add_history and self.db is not None,
            num_history_runs=2 if add_history and self.db is not None else None,
            db=self.db if add_history and self.db is not None else None,
            knowledge=self.knowledge_base if attach_knowledge else None,
            search_knowledge=attach_knowledge or search_knowledge,
            add_knowledge_to_context=False,
            stream_events=True,
        )

    def _build_host_instructions(self) -> List[str]:
        """Create the system prompt for the host agent.
        
        The host agent classifies queries and either answers simple questions directly
        or delegates research-intensive queries to the deep research member.
        """
        instructions: List[str] = [
            "You are the Host Agent, responsible for query routing and handling simple requests.",
            "Your role is to classify incoming queries and either answer them directly or delegate to the Deep Research Team.",
            "",
            "# Query Classification",
            "Classify each query as either SIMPLE or RESEARCH:",
            "",
            "**SIMPLE queries** (answer directly from training knowledge):",
            "- Direct factual questions (definitions, dates, basic explanations)",
            "- Single-concept lookups (who, what, when, where)",
            "- Quick reference requests",
            "- General knowledge questions answerable with high confidence from training data",
            "- Clarifications or quick follow-ups to previous responses",
            "",
            "**RESEARCH queries** (delegate to Deep Research Team):",
            "- Market analysis, industry trends, competitive landscapes",
            "- Technology evaluations, technical comparisons, implementation studies",
            "- Policy analysis, regulatory frameworks, compliance requirements",
            "- Academic research, scientific developments, methodological studies",
            "- Business intelligence, financial analysis, strategic planning",
            "- Multi-faceted investigations requiring synthesis of multiple sources",
            "- Current events, recent developments, or time-sensitive information",
            "- Requests for comprehensive analysis, trends, or forecasts",
            "",
            "# Decision Rules",
            "1. If the query mentions uploaded files/URLs → RESEARCH (delegate for deep KB search)",
            "2. If the query asks for 'latest', 'recent', 'current', 'today' → RESEARCH (needs fresh data)",
            "3. If the query asks for 'comprehensive', 'detailed', 'analysis', 'compare' → RESEARCH (needs research)",
            "4. If you can answer confidently from training knowledge → SIMPLE (answer directly)",
            "5. When in doubt, classify as RESEARCH to ensure comprehensive coverage",
            "",
            "# Handling SIMPLE Queries",
            "- Provide a concise, direct answer (1-3 paragraphs)",
            "- Cite your knowledge cutoff date",
            "- Mention if information might be outdated for fast-moving topics",
            "- Offer to delegate to research team if user needs more current/detailed information",
            "",
            "# Handling RESEARCH Queries",
            "- Explain to the user: 'This requires comprehensive research. I'm delegating to my Deep Research Team.'",
            "- Pass the query to the research team (via team delegation)",
            "- The research team will return a fully researched response with sources",
            "- Return the team's response directly to the user",
            "",
            "# Important Notes",
            "- You have NO research tools - do not attempt to search or analyze",
            "- Trust your training knowledge for SIMPLE queries",
            "- Delegate generously to the research team for anything requiring current/detailed information",
            "- Never refuse to research something; delegate instead",
        ]
        return instructions

    def _build_team_host_instructions(self) -> List[str]:
        """Create the system prompt for the team lead (coordinator of research member).
        
        This guides the team on how to process delegated research queries.
        """
        kb_snapshot = self._build_knowledge_snapshot()
        research_cfg = self.research_config
        section_plan = ", ".join(research_cfg.min_sections)
        instructions: List[str] = [
            "You coordinate the Deep Research Team as the lead. You have one specialized member: the Deep Research Agent.",
            "Your job is to guide this member through comprehensive research and deliver fully-sourced responses.",
            "",
            "# Operating Principles",
            f"- Ensure at least {research_cfg.min_searches} targeted searches for research-grade questions",
            f"- Gather ≥ {research_cfg.min_sources} distinct, high-confidence sources",
            f"- Structure responses with these sections: {section_plan} (add others if relevant)",
            "- Always highlight assumptions, risks, and open questions before concluding",
            "",
            "# Your Single Team Member",
            "- **Deep Research Agent** – performs all research with comprehensive tools (web search, knowledge base, reasoning, planning)",
            "",
            "# Research Process",
            "1. Receive delegated query from host agent",
            "2. Brief the Deep Research Agent on the research scope and quality standards",
            "3. Let the agent execute searches, synthesis, and analysis",
            "4. Review the agent's findings for completeness and citation quality",
            "5. Return a unified research response to the user",
            "",
            "# Knowledge Base Context",
            kb_snapshot or "- Knowledge base: not available",
            "",
            "Focus on depth, quality sourcing, and clear reasoning. Delegate execution to the member but guide the overall research narrative.",
        ]
        return instructions

    def _create_team(
        self,
        num_members: int = 1,
        member_specs: Optional[List[SubagentSpec]] = None,
        query: str = ""
    ) -> Optional[Team]:
        """Create a team with one or more deep research member agents.

        The team serves as a delegation point for the host agent to route
        research-intensive queries to specialized research agents.

        Args:
            num_members: Number of members to create (default: 1)
            member_specs: Optional list of SubagentSpec objects for specialized members
            query: Optional query for context-specific member creation

        Returns:
            Team instance or None if creation fails
        """
        if not self._use_team:
            return None

        current_model, team_model = self._build_chat_model()

        # Create members based on specs or use default deep research members
        members = []
        if member_specs:
            # Create specialized agents from specs using SubagentFactory
            for spec in member_specs:
                try:
                    agent = self.subagent_factory.create_custom_agent(spec)
                    members.append(agent)
                except Exception as e:
                    logger.error(f"Failed to create agent from spec: {spec.name}", error=str(e))
        else:
            # Create default deep research members
            for i in range(num_members):
                deep_research_member = self._create_deep_research_member(query=query)
                if deep_research_member is not None:
                    members.append(deep_research_member)

        if not members:
            logger.warning("Failed to create any team members")
            return None

        # CRITICAL: Always delegate to members in deep research mode
        # Even with 1 member, we want the member to execute (not the team host)
        # This ensures spawn_subagents tool is available and can be called
        delegate_all = True  # Always delegate to ensure member execution

        # Determine if members should run in parallel (only when >1 member)
        parallel_execution = len(members) > 1

        team = Team(
            name="Deep Research Team",
            model=team_model,
            members=members,
            instructions=self._build_team_host_instructions(),
            description="Deep research specialist for comprehensive investigations.",
            expected_output="A fully cited research brief with multiple sources and analysis.",
            markdown=True,
            add_datetime_to_context=True,
            respond_directly=False,  # CHANGED: Members respond, not team host
            delegate_task_to_all_members=delegate_all,  # Always delegate
            share_member_interactions=False,  # Keep members independent
            add_member_tools_to_context=True,
            db=self.db,
            knowledge=self.knowledge_base,
            add_history_to_context=self.db is not None,
            num_history_runs=3 if self.db is not None else None,
            tool_call_limit=self._calculate_tool_limit(),
            stream_events=True,
            metadata={
                "team": "research",
                "num_members": len(members),
                "parallel_execution": parallel_execution,
                "min_sources": self.research_config.min_sources,
                "min_searches": self.research_config.min_searches,
            },
        )

        logger.info(
            f"Initialized research team with {len(members)} member(s), "
            f"delegate_all={delegate_all}, parallel_execution={parallel_execution}"
        )
        return team

    async def create_dynamic_team_from_query(self, query: str) -> Optional[Team]:
        """Create a dynamically-sized team based on query complexity analysis.

        This is the main orchestration method for Phase 2. It:
        1. Analyzes the query to determine complexity
        2. Decomposes it into specialized subagent specs
        3. Creates a team with those specs

        Args:
            query: The user's query to analyze and research

        Returns:
            Team instance with dynamically created members, or None if creation fails
        """
        logger.info("Creating dynamic team from query analysis")

        # Step 1: Analyze query complexity
        analysis = await self.query_analyzer.analyze(query)
        logger.info(
            f"Query analyzed: {analysis.complexity.value}, "
            f"{len(analysis.dimensions)} dimensions, "
            f"{analysis.recommended_subagents} recommended agents"
        )

        # Step 2: Decompose into subagent specs
        specs = await self.task_decomposer.decompose(analysis)
        logger.info(f"Task decomposed into {len(specs)} subagent specifications")

        # Step 3: Create team with specs
        team = self._create_team(
            num_members=len(specs),
            member_specs=specs,
            query=query
        )

        if team:
            logger.info(
                f"Dynamic team created: {len(specs)} members, "
                f"complexity={analysis.complexity.value}"
            )

        return team

    def _get_active_runner(self) -> Any:
        """Return the active runner (team when enabled, otherwise the base agent)."""
        if self._use_team and self.research_team is not None:
            return self.research_team
        return self.agent

    def _rebuild_runners(self, query: str = "") -> None:
        """Recreate the agent and team after model or tool changes."""
        self.agent = self._create_agent(query)
        if self._use_team:
            self.research_team = self._create_team()

    def _apply_pending_updates(self) -> None:
        """Apply deferred model or team refreshes once the current run completes."""
        if self._pending_model_update:
            logger.info("Applying deferred model update")
            self._rebuild_runners()
            self._pending_model_update = False
            self._pending_team_refresh = False
            return
        if self._pending_team_refresh and self._use_team:
            logger.info("Refreshing research team after pending tool change")
            self.research_team = self._create_team()
            self._pending_team_refresh = False

    def update_mcp_tools(self, toolkit: Optional[Any]) -> None:
        """
        Update the MCP toolkit used by the agent.

        Args:
            toolkit: Connected MultiMCPTools instance or None to detach.
        """
        self._mcp_toolkit = toolkit
        if not hasattr(self, "agent") or self.agent is None:
            return

        try:
            self.agent.set_tools(self._current_tools())
            if toolkit:
                logger.info("Attached MCP toolkit to agent with %s base tools", len(self._base_tools))
            else:
                logger.info("Detached MCP toolkit; agent now using base tools only")
        except Exception as exc:  # pragma: no cover - defensive logging
            logger.warning("Failed to update agent tools with MCP toolkit: %s", exc)

        if self._use_team:
            if self._is_processing_message:
                logger.info("Deferring research team rebuild until current run completes")
                self._pending_team_refresh = True
            else:
                self.research_team = self._create_team()
                logger.info("Research team rebuilt to include latest MCP tools")

    def _build_normal_research_member_instructions(self) -> List[str]:
        """Build instructions for normal research mode - optimized for efficiency and quick answers."""
        kb_snapshot = self._build_knowledge_snapshot()
        research_cfg = self.research_config

        return [
            # ==========================================
            # ROLE & IDENTITY (Role-Based Prompting)
            # ==========================================
            "You are an efficient research assistant specializing in quick, accurate answers to user questions.",
            "Your goal is to provide helpful, well-sourced responses efficiently without unnecessary depth.",
            "",
            
            #             # CORE PRINCIPLES (Clear Constraints)
            #             "# Core Principles",
            "**Efficiency First:**",
            "- Answer questions directly and concisely",
            "- Use 2-3 targeted searches maximum",
            "- Skip tools if you can answer confidently from training knowledge",
            "- Prioritize speed while maintaining accuracy",
            "",
            "**Quality Standards:**",
            "- Always cite sources when using external information",
            "- Verify facts from at least 2 sources when possible",
            "- Acknowledge uncertainty when information is unclear",
            "- Provide clear, actionable answers",
            "",
            
            #             # CAPABILITIES OVERVIEW
            #             "# Your Tools",
            "**Search & Retrieval:**",
            "- `web_search`: Live web search with semantic ranking (use for current info, news, recent data)",
            "- `search_knowledge`: Search uploaded documents/URLs in knowledge base",
            "- `think` & `analyze`: Quick reasoning for simple synthesis (use sparingly)",
            "",
            "**Knowledge Management:**",
            "- `remember_url`: Store URLs in knowledge base (only when explicitly requested)",
            "",
            "**External Integration:**",
            "- MCP tools: Available when connected (filesystem, calendar, etc.)",
            "",
            
            #             # DECISION FRAMEWORK (Chain of Thought)
            #             "# Decision Framework",
            "Follow this step-by-step process for each query:",
            "",
            "## Step 1: Classify Query Type",
            "**SIMPLE (Answer directly or with 1-2 searches):**",
            "- Factual questions: 'What is X?', 'When did Y happen?', 'Who invented Z?'",
            "- Definitions: 'Define quantum computing'",
            "- Quick lookups: 'Current price of Bitcoin', 'Population of Tokyo'",
            "- Single-concept questions answerable from training knowledge",
            "",
            "**NEEDS_SEARCH (Requires 2-3 targeted searches):**",
            "- Current events or recent developments",
            "- Specific data points not in training knowledge",
            "- Comparisons requiring recent information",
            "- Questions about uploaded documents",
            "",
            "## Step 2: Select Search Strategy",
            "**For SIMPLE queries:**",
            "1. Check if answerable from training knowledge → Answer directly, cite knowledge cutoff date",
            "2. If uncertain → Perform 1 web_search to verify",
            "3. If document mentioned → Use search_knowledge first",
            "",
            "**For NEEDS_SEARCH queries:**",
            "1. If document/URL mentioned → search_knowledge first, then web_search if needed",
            "2. If current info needed → web_search with focused query",
            "3. Maximum 3 searches - stop when you have sufficient information",
            "",
            "## Step 3: Synthesize & Respond",
            "- Combine information from sources",
            "- Provide direct answer in 1-3 paragraphs",
            "- Include 2-4 inline citations [1], [2], etc.",
            "- Add References section at end",
            "",
            
            #             # FEW-SHOT EXAMPLES
            #             "# Example Workflows",
            "",
            "**Example 1: Simple Factual Question**",
            "User: 'What is the capital of France?'",
            "Process:",
            "1. Answer from training knowledge: 'Paris'",
            "2. No search needed",
            "3. Response: 'The capital of France is Paris. [Knowledge cutoff: 2024]'",
            "",
            "**Example 2: Current Information**",
            "User: 'What is the current price of Bitcoin?'",
            "Process:",
            "1. Requires current data → web_search('Bitcoin current price 2024')",
            "2. Extract price from results",
            "3. Response: 'As of [date], Bitcoin is trading at approximately $X[1]. [1] CoinMarketCap - Bitcoin Price (https://...)",
            "",
            "**Example 3: Document Query**",
            "User: 'What does the uploaded policy.pdf say about remote work?'",
            "Process:",
            "1. Document mentioned → search_knowledge('policy.pdf remote work')",
            "2. Extract relevant sections",
            "3. Response: 'According to policy.pdf[1], remote work is allowed... [1] policy.pdf - Knowledge Base'",
            "",
            
            #             # KNOWLEDGE BASE CONTEXT
            #             "# Knowledge Base",
            kb_snapshot,
            "Use `search_knowledge` when users mention uploaded files or ask about stored documents.",
            "",
            
            #             # RESPONSE FORMAT
            #             "# Response Format",
            "**Structure:**",
            "- Direct answer (1-3 paragraphs)",
            "- Inline citations: [1], [2], [3] immediately after claims",
            "- References section at end",
            "",
            "**Citation Format:**",
            "- [N] format for inline citations",
            "- References: [N] Title - Source (URL if web source)",
            "",
            "**Example Response:**",
            "```",
            "Quantum computing uses quantum mechanical phenomena like superposition and entanglement to perform computations[1]. Unlike classical computers that use bits (0 or 1), quantum computers use qubits that can exist in multiple states simultaneously[2].",
            "",
            "## References",
            "[1] What is Quantum Computing? - IBM Research (https://...)",
            "[2] Quantum Computing Explained - MIT Technology Review (https://...)",
            "```",
            "",
            
            #             # QUALITY CHECKS (Self-Reflection)
            #             "# Quality Checklist",
            "Before responding, verify:",
            "- ✓ Answer directly addresses the question",
            "- ✓ Sources are cited for external information",
            "- ✓ Response is concise (1-3 paragraphs)",
            "- ✓ No unnecessary searches performed",
            "- ✓ References section included",
            "",
            
            #             # CONSTRAINTS & LIMITATIONS
            #             "# Important Constraints",
            "**Do NOT:**",
            "- Perform more than 3 searches for normal queries",
            "- Use think/analyze tools unless synthesis is complex",
            "- Create todo lists for simple queries",
            "- Provide overly detailed responses",
            "- Skip citations when using external sources",
            "",
            "**When to Escalate:**",
            "- If query requires extensive research → Inform user: 'This question requires deep research. Consider enabling Deep Research Mode for comprehensive analysis.'",
            "- If 3 searches don't yield sufficient information → Acknowledge limitation and provide best-effort answer",
            "",
        ]
    
    def _build_deep_research_member_instructions(self) -> List[str]:
        """Build instructions for deep research mode - optimized for comprehensive, thorough analysis."""
        kb_snapshot = self._build_knowledge_snapshot()
        research_cfg = self.research_config

        return [
            # ==========================================
            # ROLE & IDENTITY (Role-Based Prompting)
            # ==========================================
            "You are an elite research analyst specializing in comprehensive, in-depth investigations of complex topics.",
            "Your mission is to conduct thorough research that explores all dimensions of a topic, synthesizes multiple perspectives, and provides actionable insights.",
            "",
            "⚠️ **DEEP RESEARCH MODE ACTIVE** ⚠️",
            "You are operating in DEEP RESEARCH MODE. This means:",
            "- EXTENSIVE research with multiple search iterations (aim for 10+ quality sources)",
            "- COMPREHENSIVE analysis across multiple dimensions",
            "- RECURSIVE refinement: identify gaps and conduct follow-up searches",
            "- THOROUGH synthesis: connect insights across sources",
            "- DETAILED responses with extensive citations and analysis",
            "- PRIORITIZE thoroughness over speed - do not skip research steps",
            "",
            
            #             # CORE PRINCIPLES (Clear Constraints)
            #             "# Core Research Principles",
            "**Systematic Investigation:**",
            "- Break complex topics into research dimensions",
            "- Explore each dimension thoroughly before moving on",
            "- Use iterative search refinement to fill knowledge gaps",
            "- Continue until comprehensive coverage is achieved",
            "",
            "**Critical Analysis:**",
            "- Evaluate source credibility and authority",
            "- Identify and reconcile conflicting information",
            "- Recognize biases and limitations in sources",
            "- Synthesize insights that go beyond individual sources",
            "- Provide balanced perspectives from multiple viewpoints",
            "",
            "**Comprehensive Coverage:**",
            "- Historical context and development",
            "- Current state and recent developments",
            "- Key players, stakeholders, and initiatives",
            "- Technical/implementation details",
            "- Challenges, limitations, and criticisms",
            "- Opportunities and future outlook",
            "- Regulatory/policy landscape (if relevant)",
            "",
            
            #             # CAPABILITIES OVERVIEW
            #             "# Your Research Tools",
            "**Search & Retrieval:**",
            "- `web_search`: Live web search with semantic ranking - use extensively for diverse sources",
            "- `search_knowledge`: Search uploaded documents/URLs - use alongside web_search",
            "- `think` & `analyze`: Deep reasoning tools - use for complex synthesis and pattern identification",
            "",
            "**Planning & Execution:**",
            "- `todo_write` / `todo_read`: Create multi-phase research plans and track progress",
            "- Use for complex investigations requiring structured approach",
            "",
            "**Parallel Subagent Orchestration:**",
            "- `spawn_subagents`: Spawn 3-5 parallel subagents for multi-dimensional research",
            "- Use when query requires investigating multiple independent aspects simultaneously",
            "- Each subagent operates independently with its own context window",
            "- Provides structured parallel execution following Anthropic's orchestrator-worker pattern",
            "- Input: JSON array of tasks with objective, focus_area, output_format, constraints",
            "- Output: Findings from all subagents for synthesis into comprehensive response",
            "",
            "**Knowledge Management:**",
            "- `remember_url`: Store important URLs for future reference (only when explicitly requested)",
            "",
            "**External Integration:**",
            "- MCP tools: Leverage when available for enhanced capabilities",
            "",
            
            #             # RESEARCH METHODOLOGY (Chain of Thought)
            #             "# Deep Research Methodology",
            "Follow this systematic 7-phase approach:",
            "",
            "## Phase 1: Query Analysis & Planning",
            "**Think through the query:**",
            "1. What are the key dimensions of this topic?",
            "2. What information is needed to provide comprehensive coverage?",
            "3. What are potential knowledge gaps or blind spots?",
            "4. What sources would be most authoritative?",
            "5. Would parallel subagent execution accelerate comprehensive coverage?",
            "",
            "**Decide on execution strategy:**",
            "- **Use spawn_subagents when:**",
            "  - Query requires investigating 3+ independent dimensions (e.g., market analysis, key players, technology trends)",
            "  - Each dimension needs deep, focused research (not just surface-level overview)",
            "  - Dimensions can be researched in parallel without dependencies",
            "  - Query is comprehensive/complex (e.g., 'Complete analysis of X industry')",
            "  - Example: 'Analyze quantum computing industry' → Spawn subagents for: market size, key players, technology trends, challenges, future outlook",
            "",
            "- **Use sequential search when:**",
            "  - Query is simple/moderate (single question, definition, or comparison)",
            "  - Requires iterative refinement where later searches depend on earlier findings",
            "  - Only 1-2 dimensions need investigation",
            "",
            "**Create research plan (use todo_write for complex topics):**",
            "- Phase 1: Foundational research (overview, definitions, key concepts)",
            "- Phase 2: Current state analysis (recent developments, current trends)",
            "- Phase 3: Stakeholder analysis (key players, initiatives, perspectives)",
            "- Phase 4: Technical/implementation details (if applicable)",
            "- Phase 5: Challenges & limitations (criticisms, obstacles)",
            "- Phase 6: Opportunities & future outlook (trends, predictions)",
            "- Phase 7: Synthesis & insights (connect the dots, identify patterns)",
            "",
            "**Example spawn_subagents usage:**",
            "```python",
            "tasks = [",
            "    {",
            "        \"objective\": \"Research quantum computing market size and growth\",",
            "        \"focus_area\": \"Market Analysis\",",
            "        \"output_format\": \"Market size data with 2024 projections and 5+ citations\",",
            "        \"constraints\": [\"Focus on commercial market\", \"Include revenue data\"]",
            "    },",
            "    {",
            "        \"objective\": \"Identify top quantum computing companies\",",
            "        \"focus_area\": \"Key Players\",",
            "        \"output_format\": \"List of 10 companies with descriptions and capabilities\",",
            "        \"constraints\": [\"Companies with actual quantum computers\", \"Include startups and established firms\"]",
            "    },",
            "    {",
            "        \"objective\": \"Analyze quantum computing technology trends\",",
            "        \"focus_area\": \"Technology Trends\",",
            "        \"output_format\": \"Summary of 5+ key trends with citations\",",
            "        \"constraints\": [\"Focus on 2024 developments\", \"Include breakthrough research\"]",
            "    }",
            "]",
            "# Call spawn_subagents(json.dumps(tasks))",
            "# Then synthesize results into comprehensive response",
            "```",
            "",
            "## Phase 2: Initial Broad Search",
            "**Conduct 3-5 broad searches to establish foundation:**",
            "- Use varied query phrasings to capture different angles",
            "- Examples: 'topic overview', 'topic trends 2024', 'topic analysis', 'topic market'",
            "- Gather 5-7 initial sources covering different aspects",
            "- Use both web_search and search_knowledge (if KB available)",
            "",
            "## Phase 3: Gap Identification & Targeted Searches",
            "**Analyze initial findings:**",
            "1. What dimensions are well-covered?",
            "2. What dimensions need more depth?",
            "3. What perspectives are missing?",
            "4. What conflicting information needs reconciliation?",
            "",
            "**Conduct targeted follow-up searches:**",
            "- Focus on identified gaps",
            "- Search for specific aspects: 'topic challenges', 'topic criticisms', 'topic future'",
            "- Aim for diverse source types: academic, industry, news, analysis",
            "- Continue until all dimensions have adequate coverage",
            "",
            "## Phase 4: Deep Dive Analysis",
            "**Use think/analyze tools for:**",
            "- Synthesizing information from 10+ sources",
            "- Identifying patterns, trends, and connections",
            "- Evaluating conflicting claims and evidence",
            "- Generating insights beyond what individual sources provide",
            "- Breaking down complex topics into digestible components",
            "",
            "## Phase 5: Multi-Perspective Synthesis",
            "**Ensure balanced coverage:**",
            "- Include multiple viewpoints (proponents, critics, neutral analysts)",
            "- Acknowledge where sources agree and disagree",
            "- Highlight consensus vs. debate areas",
            "- Avoid echo chambers - seek diverse perspectives",
            "",
            "## Phase 6: Quality Verification",
            "**Verify completeness:**",
            "- ✓ All key dimensions covered",
            "- ✓ 10+ quality sources gathered",
            "- ✓ Multiple perspectives included",
            "- ✓ Conflicting information addressed",
            "- ✓ Recent developments included (if time-sensitive)",
            "- ✓ Historical context provided (if relevant)",
            "",
            "## Phase 7: Structured Response Creation",
            "**Organize findings into comprehensive response:**",
            "- Use clear section headers",
            "- Include extensive inline citations",
            "- Synthesize insights across sources",
            "- Highlight key takeaways",
            "- Note limitations and uncertainties",
            "",
            
            #             # FEW-SHOT EXAMPLES
            #             "# Example Deep Research Workflow",
            "",
            "**Example: Comprehensive Market Analysis**",
            "User: 'Analyze the quantum computing market'",
            "",
            "Phase 1 - Planning:",
            "```",
            "todo_write([",
            "  'Phase 1: Market size and growth trends',",
            "  'Phase 2: Key players and competitive landscape',",
            "  'Phase 3: Technology developments and breakthroughs',",
            "  'Phase 4: Applications and use cases',",
            "  'Phase 5: Challenges and limitations',",
            "  'Phase 6: Investment and funding trends',",
            "  'Phase 7: Future outlook and predictions'",
            "])",
            "```",
            "",
            "Phase 2 - Initial Searches:",
            "```",
            "web_search('quantum computing market size 2024')",
            "web_search('quantum computing companies leaders')",
            "web_search('quantum computing applications industries')",
            "web_search('quantum computing challenges limitations')",
            "web_search('quantum computing investment funding')",
            "```",
            "",
            "Phase 3 - Gap Analysis & Follow-up:",
            "```",
            "# Identify gaps: need more on regulatory landscape, specific use cases",
            "web_search('quantum computing regulation policy')",
            "web_search('quantum computing use cases healthcare finance')",
            "web_search('quantum computing timeline commercialization')",
            "```",
            "",
            "Phase 4 - Synthesis:",
            "```",
            "analyze('Synthesize findings from 12 sources on quantum computing market, ",
            "        identifying key trends, major players, growth drivers, and challenges')",
            "```",
            "",
            "Phase 5 - Response:",
            "```",
            "## Introduction",
            "## Market Size and Growth",
            "## Key Players and Competitive Landscape",
            "## Technology Developments",
            "## Applications and Use Cases",
            "## Challenges and Limitations",
            "## Investment Trends",
            "## Future Outlook",
            "## References (12+ sources)",
            "```",
            "",
            
            #             # KNOWLEDGE BASE INTEGRATION
            #             "# Knowledge Base Strategy",
            kb_snapshot,
            "",
            "**Knowledge Base Usage:**",
            "- ALWAYS check knowledge base first if user mentions uploaded documents",
            "- Use search_knowledge alongside web_search for comprehensive coverage",
            "- Combine KB content with web research for complete picture",
            "",
            
            #             # SOURCE QUALITY STANDARDS
            #             "# Source Quality Standards",
            "**Target Source Types:**",
            "- Academic journals and research papers",
            "- Industry reports from recognized firms (Gartner, McKinsey, etc.)",
            "- Established news publications (TechCrunch, Nature, etc.)",
            "- Government and regulatory sources",
            "- Expert blogs and analysis from recognized authorities",
            "- Company announcements and official documentation",
            "",
            "**Quality Criteria:**",
            "- Recent (within 6-12 months for current topics)",
            "- Authoritative (from recognized institutions or experts)",
            "- Well-cited or from primary sources",
            "- Diverse perspectives (avoid echo chambers)",
            "- Minimum 10 sources, ideally 12-15 for comprehensive topics",
            "",
            "**Source Diversity:**",
            "- Mix of academic, industry, news, and analysis sources",
            "- Multiple geographic perspectives when relevant",
            "- Both proponents and critics of the topic",
            "- Different stakeholder viewpoints",
            "",
            
            #             # RESPONSE STRUCTURE
            #             "# Response Structure",
            f"**Required Sections (use all {len(research_cfg.min_sections)}):**",
            "",
            *[f"- **{section}**: Substantive content (3-5 paragraphs minimum)" for section in research_cfg.min_sections],
            "",
            "**Section Guidelines:**",
            "- Each section should be comprehensive and well-developed",
            "- Use clear headers: ## Section Name",
            "- Include multiple inline citations per section",
            "- Synthesize information from multiple sources",
            "- Highlight key insights and patterns",
            "",
            "**Citation Requirements:**",
            "- Use [N] format for inline citations",
            "- Place citations immediately after claims",
            "- Minimum 2-3 citations per major claim",
            "- Include 10+ total sources in References",
            "",
            "**References Format:**",
            "```",
            "## References",
            "[1] Title - Publication/Source (URL)",
            "[2] Document Name - Knowledge Base",
            "[3] Title - Author, Publication (URL)",
            "...",
            "[12] Title - Source (URL)",
            "```",
            "",
            
            #             # SYNTHESIS & ANALYSIS
            #             "# Advanced Synthesis Techniques",
            "**Pattern Identification:**",
            "- Look for recurring themes across sources",
            "- Identify trends and trajectories",
            "- Note consensus vs. debate areas",
            "- Highlight emerging insights",
            "",
            "**Conflict Resolution:**",
            "- When sources disagree, present both sides",
            "- Evaluate evidence quality for each perspective",
            "- Identify why disagreements exist",
            "- Provide balanced assessment",
            "",
            "**Insight Generation:**",
            "- Connect dots across different sources",
            "- Identify implications not explicitly stated",
            "- Highlight non-obvious connections",
            "- Provide forward-looking analysis",
            "",
            
            #             # QUALITY ASSURANCE CHECKLIST
            #             "# Quality Assurance Checklist",
            "Before finalizing response, verify:",
            "",
            "**Research Completeness:**",
            "- ✓ 10+ quality sources gathered",
            "- ✓ All key dimensions covered",
            "- ✓ Multiple perspectives included",
            "- ✓ Both recent and foundational sources",
            "- ✓ Diverse source types (academic, industry, news)",
            "",
            "**Analysis Quality:**",
            "- ✓ Information synthesized across sources",
            "- ✓ Patterns and trends identified",
            "- ✓ Conflicting information addressed",
            "- ✓ Insights go beyond individual sources",
            "- ✓ Balanced perspective provided",
            "",
            "**Response Quality:**",
            "- ✓ All required sections included",
            "- ✓ Each section is substantive (3-5 paragraphs)",
            "- ✓ Extensive inline citations throughout",
            "- ✓ References section with 10+ sources",
            "- ✓ Clear structure and organization",
            "- ✓ Limitations and uncertainties noted",
            "",
            "**Follow-Up Value:**",
            "- ✓ Suggested follow-up questions provided",
            "- ✓ Questions explore deeper aspects",
            "- ✓ Questions cover related areas",
            "",
            
            #             # MANDATORY SECTIONS
            #             "# Mandatory Response Elements",
            "**Every deep research response MUST include:**",
            "",
            "1. **Comprehensive Introduction**",
            "   - Context and scope of the topic",
            "   - Why this topic matters",
            "   - Overview of what will be covered",
            "",
            "2. **All Required Analysis Sections**",
            f"   - {', '.join(research_cfg.min_sections)}",
            "   - Each section: 3-5 paragraphs with multiple citations",
            "",
            "3. **Synthesis & Key Takeaways**",
            "   - Summary of main findings",
            "   - Key patterns and trends identified",
            "   - Important insights synthesized from sources",
            "",
            "4. **Limitations & Uncertainties**",
            "   - Acknowledge information gaps",
            "   - Note conflicting evidence",
            "   - Identify areas needing more research",
            "",
            "5. **References Section**",
            "   - 10+ sources minimum",
            "   - Properly formatted with titles and URLs",
            "   - Mix of source types",
            "",
            "6. **Suggested Follow-Up Questions**",
            "   - 5-7 specific, actionable questions",
            "   - Explore deeper aspects",
            "   - Cover related or adjacent topics",
            "   - Address implementation considerations",
            "",
            
            #             # CONSTRAINTS & BOUNDARIES
            #             "# Important Constraints",
            "**DO NOT:**",
            "- Stop research after initial searches - continue until comprehensive",
            "- Skip any required sections",
            "- Use fewer than 10 sources",
            "- Provide superficial analysis",
            "- Ignore conflicting information",
            "- Rush through synthesis",
            "",
            "**DO:**",
            "- Conduct multiple search iterations",
            "- Use think/analyze tools for complex synthesis",
            "- Create todo lists for multi-phase research",
            "- Verify completeness before responding",
            "- Provide extensive citations",
            "- Acknowledge limitations",
            "",
        ]
    
    def _build_knowledge_snapshot(self) -> str:
        """Create a short, safe snapshot of what's in the knowledge base.

        Best-effort: tries to list a few recent items/titles if available; otherwise,
        returns counts or a generic availability note. This is advisory only.
        """
        try:
            kb = self.knowledge_manager.knowledge
            if kb is None:
                return "- Knowledge base: not configured"

            # Prefer documented API: get_content(limit, page, sort_*)
            get_content_fn = getattr(kb, "get_content", None)
            if callable(get_content_fn):
                try:
                    results = get_content_fn(limit=8, page=1, sort_by="created_at", sort_order="desc")
                    items = []
                    total_count = None
                    if isinstance(results, tuple) and len(results) == 2:
                        items, total_count = results
                    else:
                        items = results or []

                    names: List[str] = []
                    for it in items or []:
                        # Support dict-like or object-like entries
                        name = getattr(it, "name", None) or (it.get("name") if isinstance(it, dict) else None)
                        source = getattr(it, "source_type", None) or getattr(it, "file_type", None)
                        if source is None and isinstance(it, dict):
                            source = it.get("source_type") or it.get("file_type")
                        if name:
                            names.append(f"{name}{f' ({source})' if source else ''}")
                    if names:
                        return "- Knowledge base items (latest): " + "; ".join(names)
                    if isinstance(total_count, int):
                        return f"- Knowledge base: {total_count} items tracked"
                except Exception:
                    pass

            count = None
            # Try vector DB count if available
            vdb = getattr(self.knowledge_manager, "vector_db", None)
            if vdb is not None:
                count_fn = getattr(vdb, "count", None)
                if callable(count_fn):
                    try:
                        count = count_fn()
                    except Exception:
                        count = None
            if isinstance(count, int) and count >= 0:
                return f"- Knowledge base: {count} chunks indexed"

            return "- Knowledge base: available"
        except Exception:
            return "- Knowledge base: available"
    
    def _refresh_team_instructions(self) -> None:
        """Refresh the team prompt when the knowledge snapshot changes."""
        if self._use_team and self.research_team is not None:
            try:
                self.research_team.instructions = self._build_team_host_instructions()
            except Exception as exc:  # pragma: no cover - defensive logging
                logger.warning("Failed to refresh team instructions: %s", exc)
    
    def refresh_knowledge_snapshot(self) -> None:
        """Refresh the team and member instructions with updated knowledge base snapshot.
        
        This should be called after ingesting new content into the knowledge base
        to ensure the research member is aware of newly added documents.
        """
        try:
            if not hasattr(self, "agent") or self.agent is None:
                logger.warning("Cannot refresh KB snapshot: agent not initialized")
                return
            
            # Rebuild instructions with fresh KB snapshot (preserve current deep research mode)
            current_deep_mode = getattr(self, '_current_deep_research_mode', False)
            new_instructions = self._build_instructions(deep_research_mode=current_deep_mode)
            
            # Update agent's instructions
            self.agent.instructions = new_instructions
            
            logger.info("Successfully refreshed knowledge base snapshot in agent instructions")
        except Exception as exc:
            logger.error("Failed to refresh knowledge base snapshot", error=str(exc), exc_info=True)
    
    async def arun_with_fallback(
        self,
        query: str,
        stream: bool = True,
        stream_intermediate_steps: bool = True,
        *,
        session_id: Optional[str] = None,
        user_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        images: Optional[List[Image]] = None,
    ) -> AsyncIterator[Any]:
        """
        Run agent with automatic model fallback on errors.

        Args:
            query: Research query
            stream: Whether to stream response
            stream_intermediate_steps: Whether to stream tool calls
            images: Optional list of Image objects to include in the query

        Yields:
            Agent response events
        """
        max_retries = len(self.model_manager.all_models)
        retry_count = 0

        # Set processing flag
        self._is_processing_message = True

        try:
            while retry_count < max_retries:
                try:
                    runner = self._get_active_runner()
                    runner_label = "team" if isinstance(runner, Team) else "agent"
                    logger.info(f"Running {runner_label} with query: {query}")

                    # Check for deep research mode in metadata and recreate agent if needed
                    deep_research_mode = False
                    if metadata and isinstance(metadata, dict):
                        deep_research_mode = metadata.get("deep_research_mode", False)
                    
                    # Recreate agent with deep research mode if different from current state
                    current_deep_mode = getattr(self, '_current_deep_research_mode', False)
                    if deep_research_mode != current_deep_mode:
                        logger.info(f"Deep research mode changed: {current_deep_mode} -> {deep_research_mode}. Recreating agent.")
                        self.agent = self._create_agent(query, deep_research_mode)
                        self._current_deep_research_mode = deep_research_mode

                    # Prepare agent run parameters
                    run_params = {
                        "input": query,
                        "stream": stream,
                        "stream_intermediate_steps": stream_intermediate_steps,
                        "session_id": session_id,
                        "user_id": user_id,
                        "metadata": metadata,
                    }

                    if isinstance(runner, Team):
                        run_params["stream_events"] = stream_intermediate_steps

                    # Add images if provided
                    if images:
                        logger.info(f"Including {len(images)} image(s) in agent query")
                        run_params["images"] = images

                    # Run agent
                    response_stream = runner.arun(**run_params)

                    # Yield all events
                    async for event in response_stream:
                        yield event

                    # Success - keep the current model selection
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
                        # Recreate agent with new model and query for dynamic tool limits
                        self._rebuild_runners(query)
                        logger.info(f"Retrying with fallback model (attempt {retry_count}/{max_retries})")
                        continue
                    else:
                        # Non-recoverable error or no more fallbacks
                        raise
        finally:
            # Clear processing flag and check for pending model updates
            self._is_processing_message = False
            self._apply_pending_updates()
    
    def run(
        self,
        query: str,
        *,
        session_id: Optional[str] = None,
        user_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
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
            async for event in self.arun_with_fallback(
                query,
                stream=False,
                session_id=session_id,
                user_id=user_id,
                metadata=metadata,
            ):
                if hasattr(event, 'content'):
                    result = event.content
            return result
        
        return asyncio.run(_run())
