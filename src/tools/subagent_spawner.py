"""Tool for spawning and coordinating subagents during research.

This implements Anthropic's orchestrator-worker pattern where the lead agent
spawns 3-5 subagents in parallel for different research dimensions.
"""

import asyncio
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
from utils.logger import setup_logger

logger = setup_logger(__name__)


@dataclass
class SubagentTask:
    """Task specification for a subagent."""
    objective: str
    focus_area: str
    output_format: str
    constraints: List[str]


@dataclass
class SubagentResult:
    """Result from a subagent execution."""
    task: SubagentTask
    findings: str
    success: bool
    error: Optional[str] = None


class SubagentSpawner:
    """Tool that allows the lead agent to spawn and coordinate subagents.

    This follows Anthropic's pattern:
    - Lead agent decomposes query into 3-5 subtasks
    - Spawns subagents in parallel
    - Each subagent has independent context
    - Results returned as structured output
    """

    def __init__(self, agent_factory, model_manager):
        """Initialize subagent spawner.

        Args:
            agent_factory: SubagentFactory for creating specialized agents
            model_manager: ModelManager for creating agent models
        """
        self.agent_factory = agent_factory
        self.model_manager = model_manager
        self.max_parallel = 5  # Anthropic uses 3-5 subagents

    async def spawn_subagents(
        self,
        tasks: List[Dict[str, Any]],
        query: str
    ) -> List[SubagentResult]:
        """Spawn multiple subagents in parallel to execute tasks.

        Args:
            tasks: List of task dictionaries with:
                - objective: What to research
                - focus_area: Specific dimension/aspect
                - output_format: Expected output structure
                - constraints: Boundaries (what NOT to do)
            query: Original query for context

        Returns:
            List of SubagentResult objects
        """
        if not tasks:
            logger.warning("No tasks provided for subagent spawning")
            return []

        # Limit to max parallel
        if len(tasks) > self.max_parallel:
            logger.warning(f"Limiting {len(tasks)} tasks to {self.max_parallel} parallel subagents")
            tasks = tasks[:self.max_parallel]

        logger.info(f"Spawning {len(tasks)} subagents in parallel")

        # Create subagent tasks
        subtasks = [
            SubagentTask(
                objective=t.get("objective", ""),
                focus_area=t.get("focus_area", ""),
                output_format=t.get("output_format", "Comprehensive analysis with citations"),
                constraints=t.get("constraints", [])
            )
            for t in tasks
        ]

        # Execute in parallel
        results = await asyncio.gather(
            *[self._execute_subagent(task, query, i) for i, task in enumerate(subtasks)],
            return_exceptions=True
        )

        # Process results
        final_results = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                logger.error(f"Subagent {i} failed: {result}")
                final_results.append(SubagentResult(
                    task=subtasks[i],
                    findings="",
                    success=False,
                    error=str(result)
                ))
            else:
                final_results.append(result)

        success_count = sum(1 for r in final_results if r.success)
        logger.info(f"Subagent execution complete: {success_count}/{len(tasks)} succeeded")

        return final_results

    async def _execute_subagent(
        self,
        task: SubagentTask,
        query: str,
        index: int
    ) -> SubagentResult:
        """Execute a single subagent.

        Args:
            task: SubagentTask specification
            query: Original query
            index: Subagent index for logging

        Returns:
            SubagentResult
        """
        logger.info(f"Executing subagent {index}: {task.focus_area}")

        try:
            # Create specialized agent
            agent = self.agent_factory.create_deep_dive_agent(
                subtopic=task.focus_area,
                context=task.objective,
                agent_index=index
            )

            # Build focused query
            focused_query = f"{task.objective}\n\nFocus on: {task.focus_area}\n\nOutput format: {task.output_format}"

            # Execute agent
            findings = ""
            async for chunk in agent.arun(focused_query):
                if hasattr(chunk, 'content') and chunk.content:
                    findings += str(chunk.content)

            logger.info(f"Subagent {index} completed: {len(findings)} chars")

            return SubagentResult(
                task=task,
                findings=findings,
                success=True
            )

        except Exception as e:
            logger.error(f"Subagent {index} execution failed", exc_info=True)
            return SubagentResult(
                task=task,
                findings="",
                success=False,
                error=str(e)
            )


def create_spawn_subagents_tool(agent_factory, model_manager):
    """Create the spawn_subagents tool for the lead agent.

    This tool allows the lead agent to decompose queries and spawn
    parallel subagents following Anthropic's pattern.

    Args:
        agent_factory: SubagentFactory instance
        model_manager: ModelManager instance

    Returns:
        Callable tool function
    """
    spawner = SubagentSpawner(agent_factory, model_manager)

    async def spawn_subagents_tool(tasks: str) -> str:
        """Spawn parallel subagents to research different aspects of the query.

        Use this when you need to research multiple dimensions in parallel.

        Args:
            tasks: JSON string containing list of task dictionaries, each with:
                - objective: What this subagent should research
                - focus_area: Specific dimension (e.g., "market size", "key players")
                - output_format: Expected structure (e.g., "bullet points with 5+ sources")
                - constraints: List of what NOT to do

        Returns:
            JSON string with results from all subagents

        Example:
            tasks = [
                {
                    "objective": "Research quantum computing market size",
                    "focus_area": "Market analysis",
                    "output_format": "Market size data with growth projections",
                    "constraints": ["Focus only on commercial market", "Include 2024 data"]
                },
                {
                    "objective": "Identify key quantum computing companies",
                    "focus_area": "Key players",
                    "output_format": "List of top 10 companies with descriptions",
                    "constraints": ["Focus on companies with actual quantum computers"]
                }
            ]
        """
        import json

        try:
            # Parse tasks
            task_list = json.loads(tasks)

            # Execute subagents
            results = await spawner.spawn_subagents(task_list, query="")

            # Format results
            output = {
                "total_subagents": len(results),
                "successful": sum(1 for r in results if r.success),
                "failed": sum(1 for r in results if not r.success),
                "findings": []
            }

            for i, result in enumerate(results):
                output["findings"].append({
                    "subagent": i + 1,
                    "focus_area": result.task.focus_area,
                    "success": result.success,
                    "findings": result.findings if result.success else None,
                    "error": result.error if not result.success else None
                })

            return json.dumps(output, indent=2)

        except json.JSONDecodeError as e:
            return json.dumps({
                "error": f"Invalid JSON format: {e}",
                "usage": "Provide tasks as a JSON array of objects"
            })
        except Exception as e:
            logger.error("Subagent spawning failed", exc_info=True)
            return json.dumps({
                "error": str(e),
                "successful": 0,
                "failed": 0
            })

    # Preserve the detailed docstring from the function definition
    # DO NOT override it - the detailed docstring with examples is critical for LLM understanding
    spawn_subagents_tool.__name__ = "spawn_subagents"

    return spawn_subagents_tool
