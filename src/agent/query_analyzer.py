"""Query analyzer for determining research complexity and strategy.

This module analyzes user queries to determine their complexity level and
the appropriate research strategy, enabling right-sized research effort.
"""

from typing import List, Optional, Dict, Any
from dataclasses import dataclass
from enum import Enum
from utils.logger import setup_logger

logger = setup_logger(__name__)


class QueryComplexity(str, Enum):
    """Query complexity levels."""
    SIMPLE = "simple"           # Direct factual questions, definitions
    MODERATE = "moderate"       # Recent developments, single-document queries
    COMPLEX = "complex"         # Comparisons, market analysis, multi-faceted
    COMPREHENSIVE = "comprehensive"  # Deep industry analysis, multi-dimensional


class ResearchDimension(str, Enum):
    """Research dimensions for comprehensive queries."""
    OVERVIEW = "overview"                   # General introduction
    CURRENT_STATE = "current_state"         # Present situation
    KEY_PLAYERS = "key_players"             # Companies, organizations
    TECHNOLOGY = "technology"               # Technical details
    MARKET_SIZE = "market_size"             # Market analysis
    TRENDS = "trends"                       # Current trends
    CHALLENGES = "challenges"               # Obstacles, issues
    OPPORTUNITIES = "opportunities"         # Potential, growth areas
    FUTURE_OUTLOOK = "future_outlook"       # Predictions, roadmap
    REGULATION = "regulation"               # Legal, compliance


@dataclass
class QueryAnalysis:
    """Analysis result for a query.

    Attributes:
        query: The original query
        complexity: Classified complexity level
        dimensions: List of research dimensions needed
        recommended_subagents: Recommended number of subagents
        tool_budget: Recommended tool call limit per agent
        reasoning: Explanation of the classification
        requires_verification: Whether source verification is needed
    """
    query: str
    complexity: QueryComplexity
    dimensions: List[ResearchDimension]
    recommended_subagents: int
    tool_budget: int
    reasoning: str
    requires_verification: bool = False


class QueryAnalyzer:
    """Analyzes queries to determine research complexity and strategy.

    This analyzer uses heuristic rules to classify queries and determine
    the appropriate research approach. In a full implementation, this could
    be enhanced with an LLM-based classifier.
    """

    def __init__(self):
        """Initialize the query analyzer."""
        # Keywords that indicate different complexity levels
        self.simple_indicators = [
            "what is", "who is", "when was", "define", "meaning of",
            "capital of", "population of", "invented", "founded"
        ]

        self.moderate_indicators = [
            "latest", "recent", "current", "today", "now", "price of",
            "what does", "summary of", "explain", "describe"
        ]

        self.complex_indicators = [
            "compare", "versus", "vs", "difference between",
            "analyze", "analysis", "evaluate", "assessment",
            "top 5", "top 10", "best", "pros and cons"
        ]

        self.comprehensive_indicators = [
            "comprehensive", "complete analysis", "full report",
            "deep dive", "in-depth", "thorough", "detailed study",
            "industry analysis", "market analysis", "landscape"
        ]

        # Dimension keywords
        self.dimension_keywords = {
            ResearchDimension.KEY_PLAYERS: ["companies", "organizations", "players", "leaders", "vendors"],
            ResearchDimension.TECHNOLOGY: ["technology", "technical", "how it works", "architecture"],
            ResearchDimension.MARKET_SIZE: ["market size", "revenue", "growth", "market share"],
            ResearchDimension.TRENDS: ["trends", "trending", "emerging", "innovations"],
            ResearchDimension.CHALLENGES: ["challenges", "problems", "issues", "obstacles", "barriers"],
            ResearchDimension.OPPORTUNITIES: ["opportunities", "potential", "future", "growth areas"],
            ResearchDimension.REGULATION: ["regulation", "regulatory", "compliance", "legal", "policy"]
        }

    async def analyze(self, query: str) -> QueryAnalysis:
        """Analyze a query to determine research strategy.

        Args:
            query: The user's query

        Returns:
            QueryAnalysis with complexity and recommendations
        """
        query_lower = query.lower()

        # Classify complexity
        complexity = self._classify_complexity(query_lower)

        # Identify dimensions
        dimensions = self._identify_dimensions(query_lower, complexity)

        # Determine resource allocation
        subagents, tool_budget = self._allocate_resources(complexity, len(dimensions))

        # Check if verification needed
        requires_verification = self._needs_verification(query_lower, complexity)

        # Generate reasoning
        reasoning = self._generate_reasoning(complexity, dimensions, subagents)

        analysis = QueryAnalysis(
            query=query,
            complexity=complexity,
            dimensions=dimensions,
            recommended_subagents=subagents,
            tool_budget=tool_budget,
            reasoning=reasoning,
            requires_verification=requires_verification
        )

        logger.info(
            "Query analyzed",
            complexity=complexity.value,
            dimensions=len(dimensions),
            subagents=subagents,
            verification=requires_verification
        )

        return analysis

    def _classify_complexity(self, query_lower: str) -> QueryComplexity:
        """Classify query complexity using heuristic rules.

        Args:
            query_lower: Lowercased query

        Returns:
            QueryComplexity level
        """
        # Check for comprehensive indicators first (most specific)
        for indicator in self.comprehensive_indicators:
            if indicator in query_lower:
                return QueryComplexity.COMPREHENSIVE

        # Check for complex indicators
        for indicator in self.complex_indicators:
            if indicator in query_lower:
                return QueryComplexity.COMPLEX

        # Check for moderate indicators
        for indicator in self.moderate_indicators:
            if indicator in query_lower:
                return QueryComplexity.MODERATE

        # Check for simple indicators
        for indicator in self.simple_indicators:
            if indicator in query_lower:
                return QueryComplexity.SIMPLE

        # Default based on length and structure
        word_count = len(query_lower.split())

        if word_count <= 5:
            return QueryComplexity.SIMPLE
        elif word_count <= 10:
            return QueryComplexity.MODERATE
        else:
            return QueryComplexity.COMPLEX

    def _identify_dimensions(
        self,
        query_lower: str,
        complexity: QueryComplexity
    ) -> List[ResearchDimension]:
        """Identify research dimensions needed for the query.

        Args:
            query_lower: Lowercased query
            complexity: Classified complexity

        Returns:
            List of ResearchDimension needed
        """
        dimensions = []

        # For SIMPLE/MODERATE queries, minimal dimensions
        if complexity in [QueryComplexity.SIMPLE, QueryComplexity.MODERATE]:
            return [ResearchDimension.OVERVIEW]

        # For COMPLEX/COMPREHENSIVE, identify specific dimensions
        for dimension, keywords in self.dimension_keywords.items():
            for keyword in keywords:
                if keyword in query_lower:
                    if dimension not in dimensions:
                        dimensions.append(dimension)

        # Default dimensions for COMPREHENSIVE if none identified
        if complexity == QueryComplexity.COMPREHENSIVE and not dimensions:
            dimensions = [
                ResearchDimension.OVERVIEW,
                ResearchDimension.CURRENT_STATE,
                ResearchDimension.KEY_PLAYERS,
                ResearchDimension.TRENDS,
                ResearchDimension.FUTURE_OUTLOOK
            ]
        # Default dimensions for COMPLEX if none identified
        elif complexity == QueryComplexity.COMPLEX and not dimensions:
            dimensions = [
                ResearchDimension.OVERVIEW,
                ResearchDimension.CURRENT_STATE
            ]

        # Always include overview for multi-dimensional queries
        if dimensions and ResearchDimension.OVERVIEW not in dimensions:
            dimensions.insert(0, ResearchDimension.OVERVIEW)

        return dimensions

    def _allocate_resources(
        self,
        complexity: QueryComplexity,
        num_dimensions: int
    ) -> tuple[int, int]:
        """Determine resource allocation based on complexity.

        Args:
            complexity: Query complexity level
            num_dimensions: Number of research dimensions

        Returns:
            Tuple of (recommended_subagents, tool_budget_per_agent)
        """
        if complexity == QueryComplexity.SIMPLE:
            return (1, 5)  # 1 agent, 5 tool calls
        elif complexity == QueryComplexity.MODERATE:
            return (1, 10)  # 1 agent, 10 tool calls
        elif complexity == QueryComplexity.COMPLEX:
            # 2-4 agents based on dimensions
            subagents = min(4, max(2, num_dimensions))
            return (subagents, 12)  # 12 tool calls each
        else:  # COMPREHENSIVE
            # 5-10 agents based on dimensions
            subagents = min(10, max(5, num_dimensions))
            return (subagents, 15)  # 15 tool calls each

    def _needs_verification(
        self,
        query_lower: str,
        complexity: QueryComplexity
    ) -> bool:
        """Determine if source verification is needed.

        Args:
            query_lower: Lowercased query
            complexity: Query complexity

        Returns:
            True if verification recommended
        """
        # Verification for complex/comprehensive queries
        if complexity in [QueryComplexity.COMPLEX, QueryComplexity.COMPREHENSIVE]:
            return True

        # Verification for factual claims
        verification_keywords = ["fact", "true", "accurate", "verify", "reliable"]
        for keyword in verification_keywords:
            if keyword in query_lower:
                return True

        return False

    def _generate_reasoning(
        self,
        complexity: QueryComplexity,
        dimensions: List[ResearchDimension],
        subagents: int
    ) -> str:
        """Generate human-readable reasoning for the classification.

        Args:
            complexity: Classified complexity
            dimensions: Identified dimensions
            subagents: Recommended number of subagents

        Returns:
            Reasoning string
        """
        dimension_names = [d.value.replace('_', ' ').title() for d in dimensions]

        if complexity == QueryComplexity.SIMPLE:
            return (
                f"Classified as SIMPLE query. Single agent with minimal research "
                f"should suffice for direct factual answer."
            )
        elif complexity == QueryComplexity.MODERATE:
            return (
                f"Classified as MODERATE query. Single agent with targeted research "
                f"should provide adequate coverage."
            )
        elif complexity == QueryComplexity.COMPLEX:
            return (
                f"Classified as COMPLEX query requiring {subagents} specialized agents. "
                f"Dimensions: {', '.join(dimension_names)}. "
                f"Parallel research will improve coverage and speed."
            )
        else:  # COMPREHENSIVE
            return (
                f"Classified as COMPREHENSIVE query requiring {subagents} specialized agents. "
                f"Dimensions: {', '.join(dimension_names)}. "
                f"Extensive parallel research needed for thorough analysis."
            )
