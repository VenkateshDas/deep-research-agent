"""Factory for creating specialized research subagents.

This module provides a factory for creating different types of specialized
research agents optimized for specific tasks in the multi-agent research system.
"""

from typing import Dict, List, Optional, Any
from dataclasses import dataclass
from agno.agent import Agent
from agno.models.openai import OpenAIChat
from utils.logger import setup_logger

logger = setup_logger(__name__)


@dataclass
class SubagentSpec:
    """Specification for creating a subagent.

    Attributes:
        name: Unique name for the subagent
        role: Short description of the agent's role
        objective: Specific research goal
        tools: List of tools available to this agent
        output_format: Expected structure of the response
        boundaries: List of constraints (what NOT to do)
        max_tool_calls: Maximum number of tool calls allowed
    """
    name: str
    role: str
    objective: str
    tools: List[Any]
    output_format: str
    boundaries: List[str]
    max_tool_calls: int


class SubagentFactory:
    """Creates specialized subagents for parallel research execution.

    This factory creates different types of research agents optimized for
    specific tasks in the multi-agent research workflow.
    """

    def __init__(self, model_manager, tool_registry: Dict[str, Any]):
        """Initialize the subagent factory.

        Args:
            model_manager: ModelManager instance for creating chat models
            tool_registry: Dictionary mapping tool names to tool instances
        """
        self.model_manager = model_manager
        self.tool_registry = tool_registry

    def create_broad_search_agent(self, topic: str, agent_index: int = 0) -> Agent:
        """Create agent for initial broad search phase.

        This agent conducts reconnaissance to map the information landscape
        with short, broad queries.

        Args:
            topic: The topic to research
            agent_index: Index for naming (e.g., 0 for first agent)

        Returns:
            Agent configured for broad search
        """
        spec = SubagentSpec(
            name=f"BroadSearch_{agent_index}_{topic[:20].replace(' ', '_')}",
            role="Initial reconnaissance researcher",
            objective=f"Conduct broad search on '{topic}' to map information landscape",
            tools=[self.tool_registry.get("search_tool")],
            output_format="List of 5-7 key subtopics with brief descriptions",
            boundaries=[
                "Use short, broad queries (2-4 words)",
                "Avoid deep dives into any single aspect",
                "Focus on identifying dimensions, not answering them"
            ],
            max_tool_calls=5
        )
        return self._build_agent(spec)

    def create_deep_dive_agent(
        self,
        subtopic: str,
        context: str,
        agent_index: int = 0
    ) -> Agent:
        """Create agent for deep investigation of specific subtopic.

        This agent performs focused, comprehensive research on a single dimension.

        Args:
            subtopic: Specific subtopic to investigate
            context: Context from previous research
            agent_index: Index for naming

        Returns:
            Agent configured for deep dive research
        """
        spec = SubagentSpec(
            name=f"DeepDive_{agent_index}_{subtopic[:20].replace(' ', '_')}",
            role="Specialized subtopic researcher",
            objective=f"Investigate '{subtopic}' in depth. Context: {context[:100]}",
            tools=[
                self.tool_registry.get("search_tool"),
                self.tool_registry.get("knowledge_toolkit")
            ],
            output_format="Comprehensive analysis (500-800 words) with 5+ citations",
            boundaries=[
                f"Focus ONLY on {subtopic}",
                "Find 5+ quality sources minimum",
                "Prioritize authoritative sources (academic, industry reports)",
                "Include specific data points and examples"
            ],
            max_tool_calls=15
        )
        return self._build_agent(spec)

    def create_synthesis_agent(self, num_sources: int, agent_index: int = 0) -> Agent:
        """Create agent for synthesizing multiple findings.

        This agent combines findings from multiple subagents into a coherent response.

        Args:
            num_sources: Number of source agents to synthesize from
            agent_index: Index for naming

        Returns:
            Agent configured for synthesis
        """
        spec = SubagentSpec(
            name=f"Synthesizer_{agent_index}",
            role="Research synthesizer",
            objective=f"Synthesize findings from {num_sources} research agents",
            tools=[self.tool_registry.get("reasoning_toolkit")],
            output_format="Unified report with cross-referenced insights",
            boundaries=[
                "Identify common themes across sources",
                "Reconcile conflicting information",
                "Fill gaps between findings",
                "Maintain citation integrity"
            ],
            max_tool_calls=5
        )
        return self._build_agent(spec)

    def create_verification_agent(self, claims: List[str], agent_index: int = 0) -> Agent:
        """Create agent for source verification.

        This agent verifies claims and assesses source credibility.

        Args:
            claims: List of claims to verify
            agent_index: Index for naming

        Returns:
            Agent configured for verification
        """
        spec = SubagentSpec(
            name=f"Verifier_{agent_index}",
            role="Source verification specialist",
            objective=f"Verify {len(claims)} claims from multiple sources",
            tools=[
                self.tool_registry.get("search_tool"),
                self.tool_registry.get("reasoning_toolkit")
            ],
            output_format="Verification report with credibility assessment",
            boundaries=[
                "Check each claim against 2+ independent sources",
                "Assess source credibility (academic > industry > news > blogs)",
                "Flag conflicts and uncertainties",
                "Provide confidence scores"
            ],
            max_tool_calls=10
        )
        return self._build_agent(spec)

    def create_custom_agent(self, spec: SubagentSpec) -> Agent:
        """Create agent from custom specification.

        Args:
            spec: SubagentSpec with full configuration

        Returns:
            Agent built from the specification
        """
        return self._build_agent(spec)

    def _build_agent(self, spec: SubagentSpec) -> Agent:
        """Build agent from specification.

        Args:
            spec: SubagentSpec defining the agent configuration

        Returns:
            Configured Agent instance
        """
        # Get current model from model manager
        self.model_manager.configure_client()
        current_model = self.model_manager.get_current_model()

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
            },
        )

        # Build instructions
        instructions = [
            f"You are a {spec.role}.",
            "",
            "# Your Task",
            f"**Objective**: {spec.objective}",
            "",
            f"**Output Format**: {spec.output_format}",
            "",
            "# Boundaries (What NOT to do)",
        ]

        for boundary in spec.boundaries:
            instructions.append(f"- {boundary}")

        instructions.extend([
            "",
            f"# Tool Budget",
            f"You have a maximum of {spec.max_tool_calls} tool calls.",
            "Use them efficiently to achieve your objective.",
            "",
            "# Instructions",
            "1. Plan your approach before making tool calls",
            "2. Use broad queries first, then narrow based on findings",
            "3. Cite all sources with inline citations [1], [2], etc.",
            "4. End with a References section listing all sources",
            "5. Stay within your boundaries - focus on your specific objective",
        ])

        # Filter out None tools
        active_tools = [tool for tool in spec.tools if tool is not None]

        agent = Agent(
            name=spec.name,
            role=spec.role,
            model=model,
            tools=active_tools,
            tool_call_limit=spec.max_tool_calls,
            instructions=instructions,
            markdown=True,
            stream_events=True,
            add_datetime_to_context=False,  # Keep subagent context minimal
            add_history_to_context=False,    # No history for subagents
            debug_mode=False
        )

        logger.info(
            "Created subagent",
            name=spec.name,
            role=spec.role,
            tools=len(active_tools),
            max_calls=spec.max_tool_calls
        )

        return agent
