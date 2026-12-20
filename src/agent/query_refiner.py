"""Query refinement utilities for improving web search quality."""
from __future__ import annotations

import json
import re
import textwrap
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from utils.logger import setup_logger

logger = setup_logger("query_refiner")

LLMMessages = Sequence[Dict[str, str]]
LLMCallable = Callable[[LLMMessages], str]

# Check if agno is available for agent-based refinement
try:
    from agno import Agent
    AGNO_AVAILABLE = True
except ImportError:
    AGNO_AVAILABLE = False
    Agent = None  # type: ignore


@dataclass
class RefinedQuery:
    """Structured representation of refined query data."""

    should_search: bool
    canonical_query: str
    expanded_queries: List[str] = field(default_factory=list)
    direct_urls: List[str] = field(default_factory=list)
    intent: str = "general"
    rationale: str = ""
    notes: Dict[str, str] = field(default_factory=dict)

    def iter_search_queries(self) -> List[str]:
        """Return ordered list of queries to execute."""
        queries: List[str] = []
        canonical = (self.canonical_query or "").strip()
        if canonical:
            queries.append(canonical)
        for candidate in self.expanded_queries:
            clean = (candidate or "").strip()
            if clean and clean not in queries:
                queries.append(clean)
        return queries


class QueryRefiner:
    """Refines user queries using heuristic and optional LLM strategies."""

    _SMALL_TALK_PATTERNS = [
        r"^(hi|hello|hey|how are you)\b",
        r"\b(thank you|thanks)\b",
        r"\bwhat.*time\b",
    ]

    url_pattern = re.compile(
        r"(https?://[^\s]+)",
        re.IGNORECASE,
    )

    def __init__(
        self,
        llm_callable: Optional[LLMCallable] = None,
        agno_agent: Optional[any] = None,
    ) -> None:
        self._llm_callable = llm_callable
        self._agno_agent = agno_agent

    def refine(
        self,
        query: str,
        conversation: Optional[str] = None,
    ) -> RefinedQuery:
        """
        Generate refined query data. Falls back to heuristics if LLM not available.
        """
        sanitized = (query or "").strip()
        if not sanitized:
            logger.debug("Empty query provided to QueryRefiner.")
            return RefinedQuery(
                should_search=False,
                canonical_query="",
                rationale="Empty query",
            )

        urls = self._extract_urls(sanitized)
        if urls and sanitized.lower().startswith(("summarize", "analyze", "review")):
            logger.debug("Direct URL request detected; bypassing web search.")
            return RefinedQuery(
                should_search=False,
                canonical_query=sanitized,
                expanded_queries=[],
                direct_urls=urls,
                intent="direct_url",
                rationale="User supplied URL(s) for direct processing.",
            )

        if any(re.search(pattern, sanitized.lower()) for pattern in self._SMALL_TALK_PATTERNS):
            logger.debug("Query determined to be small talk; skipping web search.")
            return RefinedQuery(
                should_search=False,
                canonical_query=sanitized,
                intent="small_talk",
                rationale="Identified as small-talk or greeting.",
            )

        # Priority 1: Use Agno agent if available (non-blocking, reliable)
        if self._agno_agent:
            try:
                return self._agno_refine(
                    sanitized,
                    conversation=conversation,
                    fallback_urls=urls,
                )
            except Exception as exc:  # pragma: no cover - defensive
                logger.warning("Agno agent query refinement failed: %s", exc)

        # Priority 2: Use LLM callable if available
        if self._llm_callable:
            try:
                return self._llm_refine(
                    sanitized,
                    conversation=conversation,
                    fallback_urls=urls,
                )
            except Exception as exc:  # pragma: no cover - defensive
                logger.warning("LLM query refinement failed: %s", exc)

        # Priority 3: Fall back to heuristics
        logger.debug("Using heuristic refinement strategy.")
        return self._heuristic_refine(sanitized, urls)

    def _agno_refine(
        self,
        query: str,
        conversation: Optional[str],
        fallback_urls: List[str],
    ) -> RefinedQuery:
        """Use Agno agent to refine the query (non-blocking)."""
        prompt = textwrap.dedent(
            """
            You are a query optimization assistant that prepares user questions for
            a multi-step web research pipeline.

            Respond in compact JSON with the following keys:
              should_search (bool)
              canonical_query (string)
              expanded_queries (array of strings)
              direct_urls (array of strings)
              intent (one of: general, news, science, community, financial, technical, direct_url)
              rationale (string)

            Rules:
            - Avoid duplicate queries.
            - Include specific follow-up angles in expanded_queries when deeper coverage is helpful.
            - Preserve user-supplied URLs in direct_urls.
            - If the user only wants a summary of provided URLs, set should_search to false and intent to direct_url.
            - When unsure, default should_search to true with intent=general.
            """
        ).strip()

        conversation_snippet = (conversation or "").strip()
        if conversation_snippet:
            conversation_snippet = conversation_snippet[-2000:]

        input_data = {
            "conversation": conversation_snippet,
            "query": query,
            "detected_urls": fallback_urls,
        }

        full_prompt = f"{prompt}\n\nInput: {json.dumps(input_data)}\n\nRespond with JSON only:"

        logger.debug("Submitting query refinement to Agno agent")
        try:
            response = self._agno_agent.run(full_prompt)
            raw_response = response.content if hasattr(response, 'content') else str(response)

            if not raw_response:
                raise ValueError("Empty response from query refiner agent.")

            parsed = self._parse_response(raw_response)
            if not parsed:
                raise ValueError("Unable to parse agent response.")

            logger.debug("Agno agent query refinement succeeded with intent '%s'.", parsed.intent)
            return parsed
        except Exception as exc:
            logger.warning("Agno agent refinement call failed: %s", exc)
            raise

    def _llm_refine(
        self,
        query: str,
        conversation: Optional[str],
        fallback_urls: List[str],
    ) -> RefinedQuery:
        """Use LLM callable to refine the query."""
        prompt = textwrap.dedent(
            """
            You are a query optimization assistant that prepares user questions for
            a multi-step web research pipeline.

            Respond in compact JSON with the following keys:
              should_search (bool)
              canonical_query (string)
              expanded_queries (array of strings)
              direct_urls (array of strings)
              intent (one of: general, news, science, community, financial, technical, direct_url)
              rationale (string)

            Rules:
            - Avoid duplicate queries.
            - Include specific follow-up angles in expanded_queries when deeper coverage is helpful.
            - Preserve user-supplied URLs in direct_urls.
            - If the user only wants a summary of provided URLs, set should_search to false and intent to direct_url.
            - When unsure, default should_search to true with intent=general.
            """
        ).strip()

        conversation_snippet = (conversation or "").strip()
        if conversation_snippet:
            conversation_snippet = conversation_snippet[-2000:]

        messages = [
            {"role": "system", "content": prompt},
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "conversation": conversation_snippet,
                        "query": query,
                        "detected_urls": fallback_urls,
                    }
                ),
            },
        ]
        raw_response = self._llm_callable(messages)
        if not raw_response:
            raise ValueError("Empty response from query refiner LLM.")

        parsed = self._parse_response(raw_response)
        if not parsed:
            raise ValueError("Unable to parse LLM response.")

        logger.debug("LLM query refinement succeeded with intent '%s'.", parsed.intent)
        return parsed

    def _parse_response(self, response: str) -> Optional[RefinedQuery]:
        """Parse JSON response into RefinedQuery."""
        cleaned = response.strip()
        if not cleaned:
            return None
        try:
            data = json.loads(cleaned)
        except json.JSONDecodeError:
            # Attempt to locate JSON within text
            start = cleaned.find("{")
            end = cleaned.rfind("}")
            if start == -1 or end == -1 or end <= start:
                logger.debug("Failed to locate JSON in LLM output: %s", cleaned)
                return None
            try:
                data = json.loads(cleaned[start : end + 1])
            except json.JSONDecodeError:
                logger.debug("Failed to parse JSON substring in LLM output.")
                return None

        return RefinedQuery(
            should_search=bool(data.get("should_search", True)),
            canonical_query=(data.get("canonical_query") or "").strip(),
            expanded_queries=[q.strip() for q in data.get("expanded_queries", []) if isinstance(q, str)],
            direct_urls=[u.strip() for u in data.get("direct_urls", []) if isinstance(u, str)],
            intent=(data.get("intent") or "general").strip() or "general",
            rationale=(data.get("rationale") or "").strip(),
            notes={
                k: str(v)
                for k, v in data.items()
                if k
                not in {
                    "should_search",
                    "canonical_query",
                    "expanded_queries",
                    "direct_urls",
                    "intent",
                    "rationale",
                }
            },
        )

    def _heuristic_refine(self, query: str, urls: List[str]) -> RefinedQuery:
        """Fallback heuristic refinement."""
        lowered = query.lower()
        intent = "general"
        expanded: List[str] = []

        if any(keyword in lowered for keyword in ("latest", "news", "today", "breaking")):
            intent = "news"
        elif any(keyword in lowered for keyword in ("study", "research", "clinical", "paper", "arxiv", "pubmed")):
            intent = "science"
        elif any(keyword in lowered for keyword in ("reddit", "discussion", "opinions", "community")):
            intent = "community"
        elif any(keyword in lowered for keyword in ("market", "valuation", "forecast", "revenue", "funding")):
            intent = "financial"
        elif any(keyword in lowered for keyword in ("how to", "tutorial", "implementation", "technical")):
            intent = "technical"

        if intent == "news":
            expanded.append(f"latest developments {query}")
            expanded.append(f"{query} 2024 updates")
        elif intent == "science":
            expanded.append(f"{query} peer-reviewed studies")
            expanded.append(f"{query} clinical trials results")
        elif intent == "community":
            expanded.append(f"{query} reddit discussion")
        elif intent == "financial":
            expanded.append(f"{query} market outlook")
            expanded.append(f"{query} investment landscape")
        elif intent == "technical":
            expanded.append(f"{query} implementation best practices")

        expanded = [candidate for candidate in expanded if candidate.strip() and candidate.strip() != query.strip()]

        return RefinedQuery(
            should_search=True,
            canonical_query=query,
            expanded_queries=expanded,
            direct_urls=urls,
            intent=intent,
            rationale="Heuristic refinement without LLM.",
        )

    def _extract_urls(self, text: str) -> List[str]:
        """Extract URLs from text."""
        matches = self.url_pattern.findall(text)
        if not matches:
            return []
        unique: Dict[str, None] = {}
        for match in matches:
            token = match.rstrip(".,);")
            unique[token] = None
        return list(unique.keys())


__all__ = ["QueryRefiner", "RefinedQuery"]
