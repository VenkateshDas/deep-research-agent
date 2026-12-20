"""Async execution engine for parallel subagent execution.

This module provides asynchronous execution of multiple research subagents with
progressive result streaming - a key enhancement over Anthropic's synchronous approach.
"""

import asyncio
from typing import List, Dict, Any, AsyncIterator, Optional, Callable
from dataclasses import dataclass, field
from datetime import datetime
from utils.logger import setup_logger

logger = setup_logger(__name__)


@dataclass
class AgentResult:
    """Result from a single agent execution.

    Attributes:
        agent_name: Name of the agent that produced this result
        content: The agent's response content
        success: Whether the execution succeeded
        error: Error message if execution failed
        metadata: Additional metadata (tokens, duration, etc.)
        timestamp: When the result was produced
    """
    agent_name: str
    content: str
    success: bool
    error: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.now)


@dataclass
class ExecutionPhase:
    """A phase of execution with multiple agents.

    Attributes:
        name: Phase name (e.g., "Reconnaissance", "Deep Dive")
        agents: List of agents to execute in this phase
        phase_index: Index of this phase (0, 1, 2, ...)
    """
    name: str
    agents: List[Any]
    phase_index: int


class AsyncExecutionEngine:
    """Executes multiple research agents in parallel with async streaming.

    This engine provides the core parallelization capability, enabling:
    - Concurrent execution of multiple subagents
    - Progressive streaming of results as they arrive
    - Error isolation (one agent failure doesn't crash others)
    - Configurable success threshold (e.g., 70% agents must succeed)
    """

    def __init__(
        self,
        success_threshold: float = 0.7,
        max_concurrent: int = 10,
        stream_callback: Optional[Callable] = None
    ):
        """Initialize the async execution engine.

        Args:
            success_threshold: Minimum fraction of agents that must succeed (0.0-1.0)
            max_concurrent: Maximum number of agents to run concurrently
            stream_callback: Optional callback for streaming updates
        """
        self.success_threshold = success_threshold
        self.max_concurrent = max_concurrent
        self.stream_callback = stream_callback

    async def execute_agents_parallel(
        self,
        agents: List[Any],
        query: str,
        phase_name: str = "Research"
    ) -> List[AgentResult]:
        """Execute multiple agents in parallel.

        This is the core parallelization method. Agents run concurrently and
        results are collected as they complete.

        Args:
            agents: List of Agent instances to execute
            query: The query to execute
            phase_name: Name of this execution phase

        Returns:
            List of AgentResult objects (one per agent)
        """
        logger.info(
            "Starting parallel execution",
            phase=phase_name,
            num_agents=len(agents),
            max_concurrent=self.max_concurrent
        )

        # Create tasks for all agents
        tasks = []
        for i, agent in enumerate(agents):
            task = asyncio.create_task(
                self._execute_single_agent(agent, query, i, phase_name)
            )
            tasks.append(task)

        # Wait for all tasks to complete
        results = []
        for completed_task in asyncio.as_completed(tasks):
            try:
                result = await completed_task
                results.append(result)

                # Stream result immediately as it arrives
                if self.stream_callback:
                    await self.stream_callback(result)

                logger.info(
                    "Agent completed",
                    agent=result.agent_name,
                    success=result.success,
                    progress=f"{len(results)}/{len(agents)}"
                )

            except Exception as e:
                logger.error(
                    "Agent execution failed",
                    error=str(e),
                    exc_info=True
                )
                # Create failure result
                failure_result = AgentResult(
                    agent_name=f"Unknown_Agent_{len(results)}",
                    content="",
                    success=False,
                    error=str(e)
                )
                results.append(failure_result)

        # Check success threshold
        success_count = sum(1 for r in results if r.success)
        success_rate = success_count / len(results) if results else 0

        logger.info(
            "Parallel execution complete",
            phase=phase_name,
            total=len(results),
            succeeded=success_count,
            failed=len(results) - success_count,
            success_rate=f"{success_rate:.1%}"
        )

        # Validate success threshold
        if success_rate < self.success_threshold:
            logger.warning(
                "Below success threshold",
                threshold=f"{self.success_threshold:.1%}",
                actual=f"{success_rate:.1%}"
            )

        return results

    async def execute_phases_sequential(
        self,
        phases: List[ExecutionPhase],
        query: str
    ) -> Dict[str, List[AgentResult]]:
        """Execute multiple phases sequentially, with parallelism within each phase.

        This enables workflows like:
        Phase 1: Broad search (2 agents in parallel)
        Phase 2: Deep dive (5 agents in parallel, using Phase 1 results)
        Phase 3: Synthesis (1 agent, using all previous results)

        Args:
            phases: List of ExecutionPhase objects
            query: The query to execute

        Returns:
            Dictionary mapping phase name to list of results
        """
        all_results = {}

        for phase in phases:
            logger.info(
                "Starting phase",
                phase=phase.name,
                index=phase.phase_index,
                num_agents=len(phase.agents)
            )

            # Execute this phase in parallel
            phase_results = await self.execute_agents_parallel(
                agents=phase.agents,
                query=query,
                phase_name=phase.name
            )

            all_results[phase.name] = phase_results

            # Stream phase completion
            if self.stream_callback:
                await self.stream_callback({
                    "type": "phase_complete",
                    "phase": phase.name,
                    "results_count": len(phase_results)
                })

        return all_results

    async def _execute_single_agent(
        self,
        agent: Any,
        query: str,
        agent_index: int,
        phase_name: str
    ) -> AgentResult:
        """Execute a single agent and capture its result.

        Args:
            agent: Agent instance to execute
            query: Query to execute
            agent_index: Index of this agent
            phase_name: Name of the execution phase

        Returns:
            AgentResult with execution outcome
        """
        agent_name = getattr(agent, 'name', f'Agent_{agent_index}')
        start_time = datetime.now()

        try:
            logger.info(
                "Executing agent",
                agent=agent_name,
                phase=phase_name
            )

            # Execute agent and collect full response
            full_content = ""
            metadata = {}

            # Stream agent execution
            async for event in agent.arun(query):
                # Accumulate content
                if hasattr(event, 'content') and event.content:
                    full_content += str(event.content)

                # Capture metadata
                if hasattr(event, 'metrics') and event.metrics:
                    metadata.update(event.metrics)

            duration = (datetime.now() - start_time).total_seconds()
            metadata['duration_seconds'] = duration

            logger.info(
                "Agent execution successful",
                agent=agent_name,
                duration=f"{duration:.2f}s",
                content_length=len(full_content)
            )

            return AgentResult(
                agent_name=agent_name,
                content=full_content,
                success=True,
                metadata=metadata
            )

        except Exception as e:
            duration = (datetime.now() - start_time).total_seconds()
            logger.error(
                "Agent execution failed",
                agent=agent_name,
                error=str(e),
                duration=f"{duration:.2f}s",
                exc_info=True
            )

            return AgentResult(
                agent_name=agent_name,
                content="",
                success=False,
                error=str(e),
                metadata={'duration_seconds': duration}
            )

    def get_successful_results(
        self,
        results: List[AgentResult]
    ) -> List[AgentResult]:
        """Filter results to only successful ones.

        Args:
            results: List of all results

        Returns:
            List of successful results only
        """
        return [r for r in results if r.success]

    def aggregate_metadata(
        self,
        results: List[AgentResult]
    ) -> Dict[str, Any]:
        """Aggregate metadata from multiple results.

        Args:
            results: List of agent results

        Returns:
            Aggregated metadata dictionary
        """
        total_duration = sum(
            r.metadata.get('duration_seconds', 0) for r in results
        )
        total_tokens = sum(
            r.metadata.get('tokens', 0) for r in results
        )
        success_count = sum(1 for r in results if r.success)

        return {
            'total_agents': len(results),
            'successful_agents': success_count,
            'failed_agents': len(results) - success_count,
            'success_rate': success_count / len(results) if results else 0,
            'total_duration_seconds': total_duration,
            'total_tokens': total_tokens,
            'avg_duration_seconds': total_duration / len(results) if results else 0
        }


# Utility function for creating execution phases
def create_phase(
    name: str,
    agents: List[Any],
    index: int = 0
) -> ExecutionPhase:
    """Create an execution phase.

    Args:
        name: Phase name
        agents: List of agents to execute
        index: Phase index

    Returns:
        ExecutionPhase instance
    """
    return ExecutionPhase(name=name, agents=agents, phase_index=index)
