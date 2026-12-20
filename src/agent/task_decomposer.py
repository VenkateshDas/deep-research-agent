"""Task decomposer for generating specialized subagent specifications.

This module decomposes research tasks into specialized subagent specifications
based on query analysis, enabling dynamic orchestration of multi-agent research.
"""

from typing import List, Dict, Any, Optional
from agent.query_analyzer import QueryAnalysis, QueryComplexity, ResearchDimension
from agent.subagent_factory import SubagentSpec
from utils.logger import setup_logger

logger = setup_logger(__name__)


class TaskDecomposer:
    """Decomposes research tasks into specialized subagent specifications.

    This decomposer takes a QueryAnalysis and generates a list of SubagentSpec
    objects that can be used to create specialized research agents.
    """

    def __init__(self, tool_registry: Dict[str, Any]):
        """Initialize the task decomposer.

        Args:
            tool_registry: Dictionary mapping tool names to tool instances
        """
        self.tool_registry = tool_registry

        # Define dimension-specific research templates
        self.dimension_templates = {
            ResearchDimension.OVERVIEW: {
                "role": "Overview researcher",
                "objective_template": "Provide comprehensive overview of {topic}",
                "tools": ["search_tool", "knowledge_toolkit"],
                "output_format": "2-3 paragraph overview with key definitions and context",
                "boundaries": [
                    "Focus on high-level introduction",
                    "Define key terms and concepts",
                    "Avoid deep technical details"
                ]
            },
            ResearchDimension.CURRENT_STATE: {
                "role": "Current state analyst",
                "objective_template": "Analyze current state and recent developments in {topic}",
                "tools": ["search_tool", "reasoning_toolkit"],
                "output_format": "Detailed current state analysis with recent data",
                "boundaries": [
                    "Focus on 2024-2025 information",
                    "Include specific metrics and data points",
                    "Cite recent sources"
                ]
            },
            ResearchDimension.KEY_PLAYERS: {
                "role": "Market player analyst",
                "objective_template": "Identify and analyze key players in {topic}",
                "tools": ["search_tool", "reasoning_toolkit"],
                "output_format": "Analysis of 5-10 key companies/organizations with market positions",
                "boundaries": [
                    "Focus on leading companies/organizations",
                    "Include market share or position data",
                    "Highlight competitive advantages"
                ]
            },
            ResearchDimension.TECHNOLOGY: {
                "role": "Technology specialist",
                "objective_template": "Analyze technical aspects and architecture of {topic}",
                "tools": ["search_tool", "knowledge_toolkit", "reasoning_toolkit"],
                "output_format": "Technical analysis with architecture details and capabilities",
                "boundaries": [
                    "Focus on how it works technically",
                    "Include architecture diagrams descriptions",
                    "Explain technical innovations"
                ]
            },
            ResearchDimension.MARKET_SIZE: {
                "role": "Market size analyst",
                "objective_template": "Research market size, growth, and financial metrics for {topic}",
                "tools": ["search_tool", "reasoning_toolkit"],
                "output_format": "Market sizing analysis with growth projections",
                "boundaries": [
                    "Find current market size (revenue/TAM)",
                    "Include growth rate (CAGR)",
                    "Cite market research sources"
                ]
            },
            ResearchDimension.TRENDS: {
                "role": "Trend analyst",
                "objective_template": "Identify emerging trends and innovations in {topic}",
                "tools": ["search_tool", "reasoning_toolkit"],
                "output_format": "Analysis of 5-7 key trends with supporting evidence",
                "boundaries": [
                    "Focus on emerging/recent trends",
                    "Explain significance of each trend",
                    "Support with industry reports"
                ]
            },
            ResearchDimension.CHALLENGES: {
                "role": "Challenge analyst",
                "objective_template": "Identify challenges, obstacles, and risks in {topic}",
                "tools": ["search_tool", "reasoning_toolkit"],
                "output_format": "Analysis of major challenges with potential impact",
                "boundaries": [
                    "Focus on current and near-term challenges",
                    "Explain impact and severity",
                    "Include mitigation approaches if mentioned"
                ]
            },
            ResearchDimension.OPPORTUNITIES: {
                "role": "Opportunity analyst",
                "objective_template": "Identify opportunities and growth areas in {topic}",
                "tools": ["search_tool", "reasoning_toolkit"],
                "output_format": "Analysis of key opportunities with potential impact",
                "boundaries": [
                    "Focus on growth opportunities",
                    "Explain market potential",
                    "Include investment areas"
                ]
            },
            ResearchDimension.FUTURE_OUTLOOK: {
                "role": "Future outlook analyst",
                "objective_template": "Research future predictions, roadmap, and long-term outlook for {topic}",
                "tools": ["search_tool", "reasoning_toolkit"],
                "output_format": "Future outlook with 3-5 year predictions",
                "boundaries": [
                    "Focus on expert predictions",
                    "Include industry roadmaps",
                    "Cite analyst forecasts"
                ]
            },
            ResearchDimension.REGULATION: {
                "role": "Regulatory analyst",
                "objective_template": "Research regulatory landscape, compliance, and policy for {topic}",
                "tools": ["search_tool", "reasoning_toolkit"],
                "output_format": "Regulatory analysis with compliance requirements",
                "boundaries": [
                    "Focus on current regulations",
                    "Include pending legislation",
                    "Explain compliance impact"
                ]
            }
        }

    async def decompose(
        self,
        analysis: QueryAnalysis
    ) -> List[SubagentSpec]:
        """Decompose a query into specialized subagent specifications.

        Args:
            analysis: QueryAnalysis with complexity and dimensions

        Returns:
            List of SubagentSpec objects for creating specialized agents
        """
        specs = []

        # Handle SIMPLE queries - single generalist agent
        if analysis.complexity == QueryComplexity.SIMPLE:
            specs.append(self._create_simple_spec(analysis))

        # Handle MODERATE queries - single focused agent
        elif analysis.complexity == QueryComplexity.MODERATE:
            specs.append(self._create_moderate_spec(analysis))

        # Handle COMPLEX queries - multiple specialized agents
        elif analysis.complexity == QueryComplexity.COMPLEX:
            specs = self._create_complex_specs(analysis)

        # Handle COMPREHENSIVE queries - full team of specialists
        elif analysis.complexity == QueryComplexity.COMPREHENSIVE:
            specs = self._create_comprehensive_specs(analysis)

        logger.info(
            "Task decomposed",
            complexity=analysis.complexity.value,
            num_specs=len(specs),
            dimensions=len(analysis.dimensions)
        )

        return specs

    def _create_simple_spec(self, analysis: QueryAnalysis) -> SubagentSpec:
        """Create spec for SIMPLE query.

        Args:
            analysis: QueryAnalysis

        Returns:
            Single SubagentSpec for quick answer
        """
        tools = self._get_tools(["search_tool"])

        return SubagentSpec(
            name=f"QuickAnswer_{analysis.query[:20].replace(' ', '_')}",
            role="Quick answer researcher",
            objective=f"Provide concise answer to: {analysis.query}",
            tools=tools,
            output_format="1-2 paragraph answer with 2-3 citations",
            boundaries=[
                "Answer directly and concisely",
                "Use 1-2 searches maximum",
                "Focus on accuracy over depth"
            ],
            max_tool_calls=analysis.tool_budget
        )

    def _create_moderate_spec(self, analysis: QueryAnalysis) -> SubagentSpec:
        """Create spec for MODERATE query.

        Args:
            analysis: QueryAnalysis

        Returns:
            Single SubagentSpec for focused research
        """
        tools = self._get_tools(["search_tool", "knowledge_toolkit"])

        return SubagentSpec(
            name=f"FocusedResearch_{analysis.query[:20].replace(' ', '_')}",
            role="Focused researcher",
            objective=f"Conduct focused research on: {analysis.query}",
            tools=tools,
            output_format="3-4 paragraph analysis with 4-5 citations",
            boundaries=[
                "Perform 2-3 targeted searches",
                "Check knowledge base if available",
                "Provide clear, well-sourced answer"
            ],
            max_tool_calls=analysis.tool_budget
        )

    def _create_complex_specs(self, analysis: QueryAnalysis) -> List[SubagentSpec]:
        """Create specs for COMPLEX query.

        Args:
            analysis: QueryAnalysis

        Returns:
            List of SubagentSpec for specialized agents
        """
        specs = []

        # Create specialist for each dimension
        for idx, dimension in enumerate(analysis.dimensions):
            spec = self._create_dimension_spec(
                dimension=dimension,
                topic=analysis.query,
                agent_index=idx,
                tool_budget=analysis.tool_budget
            )
            specs.append(spec)

        # Add synthesis agent if multiple specialists
        if len(specs) > 1:
            specs.append(self._create_synthesis_spec(
                num_sources=len(specs),
                topic=analysis.query
            ))

        return specs

    def _create_comprehensive_specs(
        self,
        analysis: QueryAnalysis
    ) -> List[SubagentSpec]:
        """Create specs for COMPREHENSIVE query.

        Args:
            analysis: QueryAnalysis

        Returns:
            List of SubagentSpec for full research team
        """
        specs = []

        # Create specialist for each dimension
        for idx, dimension in enumerate(analysis.dimensions):
            spec = self._create_dimension_spec(
                dimension=dimension,
                topic=analysis.query,
                agent_index=idx,
                tool_budget=analysis.tool_budget
            )
            specs.append(spec)

        # Add verification agent for comprehensive queries
        if analysis.requires_verification:
            specs.append(self._create_verification_spec(
                topic=analysis.query,
                agent_index=len(specs)
            ))

        # Add synthesis agent
        specs.append(self._create_synthesis_spec(
            num_sources=len(specs),
            topic=analysis.query
        ))

        return specs

    def _create_dimension_spec(
        self,
        dimension: ResearchDimension,
        topic: str,
        agent_index: int,
        tool_budget: int
    ) -> SubagentSpec:
        """Create spec for a specific research dimension.

        Args:
            dimension: ResearchDimension to research
            topic: The topic to research
            agent_index: Index for naming
            tool_budget: Tool call limit

        Returns:
            SubagentSpec for this dimension
        """
        template = self.dimension_templates.get(dimension, self.dimension_templates[ResearchDimension.OVERVIEW])

        # Get tools for this dimension
        tools = self._get_tools(template["tools"])

        # Format objective with topic
        objective = template["objective_template"].format(topic=topic)

        return SubagentSpec(
            name=f"{dimension.value.title()}_{agent_index}",
            role=template["role"],
            objective=objective,
            tools=tools,
            output_format=template["output_format"],
            boundaries=template["boundaries"],
            max_tool_calls=tool_budget
        )

    def _create_synthesis_spec(
        self,
        num_sources: int,
        topic: str
    ) -> SubagentSpec:
        """Create synthesis agent spec.

        Args:
            num_sources: Number of source agents to synthesize
            topic: The topic being researched

        Returns:
            SubagentSpec for synthesis
        """
        tools = self._get_tools(["reasoning_toolkit"])

        return SubagentSpec(
            name=f"Synthesizer_{topic[:15].replace(' ', '_')}",
            role="Research synthesizer",
            objective=f"Synthesize findings from {num_sources} specialist agents on: {topic}",
            tools=tools,
            output_format="Unified comprehensive report with cross-referenced insights",
            boundaries=[
                "Combine findings from all specialists",
                "Identify common themes and conflicts",
                "Maintain citation integrity",
                "Create cohesive narrative"
            ],
            max_tool_calls=10
        )

    def _create_verification_spec(
        self,
        topic: str,
        agent_index: int
    ) -> SubagentSpec:
        """Create verification agent spec.

        Args:
            topic: The topic being researched
            agent_index: Index for naming

        Returns:
            SubagentSpec for verification
        """
        tools = self._get_tools(["search_tool", "reasoning_toolkit"])

        return SubagentSpec(
            name=f"Verifier_{agent_index}",
            role="Source verification specialist",
            objective=f"Verify key claims and assess source credibility for: {topic}",
            tools=tools,
            output_format="Verification report with credibility ratings",
            boundaries=[
                "Cross-check major claims against multiple sources",
                "Assess source quality (academic > industry > news)",
                "Flag conflicts and uncertainties",
                "Provide confidence scores"
            ],
            max_tool_calls=10
        )

    def _get_tools(self, tool_names: List[str]) -> List[Any]:
        """Get tool instances from registry.

        Args:
            tool_names: List of tool names to retrieve

        Returns:
            List of tool instances (excluding None)
        """
        tools = []
        for name in tool_names:
            tool = self.tool_registry.get(name)
            if tool is not None:
                tools.append(tool)
            else:
                logger.warning(f"Tool '{name}' not found in registry")

        return tools
