#!/usr/bin/env python3
"""Evaluation script for testing multi-agent research orchestration.

This script runs the 20 evaluation queries and validates that the orchestration
system correctly classifies complexity and generates appropriate agent configurations.
"""

import sys
import json
import asyncio
from typing import Dict, Any, List

sys.path.insert(0, 'src')

from agent.query_analyzer import QueryAnalyzer, QueryComplexity
from agent.task_decomposer import TaskDecomposer


async def evaluate_query(
    query_data: Dict[str, Any],
    analyzer: QueryAnalyzer,
    decomposer: TaskDecomposer
) -> Dict[str, Any]:
    """Evaluate a single query.

    Args:
        query_data: Query metadata from evaluation dataset
        analyzer: QueryAnalyzer instance
        decomposer: TaskDecomposer instance

    Returns:
        Evaluation results
    """
    query = query_data["query"]
    expected_complexity = query_data["complexity"]
    expected_agents = query_data["expected_agents"]

    # Analyze query
    analysis = await analyzer.analyze(query)

    # Decompose into specs
    specs = await decomposer.decompose(analysis)

    # Validate results
    actual_complexity = analysis.complexity.value
    actual_agents = len(specs)
    actual_dimensions = [d.value for d in analysis.dimensions]

    # Check if complexity matches
    complexity_match = actual_complexity == expected_complexity

    # Check if agent count is within ±1 of expected
    agent_count_close = abs(actual_agents - expected_agents) <= 1

    # Check dimension coverage
    expected_dims = query_data.get("expected_dimensions", [])
    dimension_coverage = 0
    if expected_dims:
        covered = sum(1 for d in expected_dims if d in actual_dimensions)
        dimension_coverage = covered / len(expected_dims)

    result = {
        "query_id": query_data["id"],
        "query": query,
        "expected_complexity": expected_complexity,
        "actual_complexity": actual_complexity,
        "complexity_match": complexity_match,
        "expected_agents": expected_agents,
        "actual_agents": actual_agents,
        "agent_count_close": agent_count_close,
        "dimensions": actual_dimensions,
        "dimension_coverage": dimension_coverage,
        "tool_budget": analysis.tool_budget,
        "requires_verification": analysis.requires_verification,
        "reasoning": analysis.reasoning,
        "pass": complexity_match and agent_count_close
    }

    return result


async def run_evaluation():
    """Run full evaluation suite."""

    # Load evaluation dataset
    with open('evaluation_dataset.json', 'r') as f:
        dataset = json.load(f)

    queries = dataset["queries"]

    # Initialize components
    analyzer = QueryAnalyzer()
    tool_registry = {
        "search_tool": None,
        "knowledge_toolkit": None,
        "reasoning_toolkit": None
    }
    decomposer = TaskDecomposer(tool_registry)

    print("=" * 80)
    print("EVALUATION SUITE: 20 QUERY ORCHESTRATION TEST")
    print("=" * 80)
    print()

    results = []

    # Run each query
    for i, query_data in enumerate(queries, 1):
        print(f"[{i}/20] Testing: {query_data['query'][:60]}...")
        result = await evaluate_query(query_data, analyzer, decomposer)
        results.append(result)

        # Print result
        status = "✓" if result["pass"] else "✗"
        print(f"  {status} {result['actual_complexity']:15} | "
              f"Agents: {result['actual_agents']:2} (exp: {result['expected_agents']:2}) | "
              f"Dims: {len(result['dimensions'])}")

    # Calculate statistics
    print()
    print("=" * 80)
    print("RESULTS BY COMPLEXITY")
    print("=" * 80)

    by_complexity = {"simple": [], "moderate": [], "complex": [], "comprehensive": []}
    for result in results:
        by_complexity[result["expected_complexity"]].append(result)

    for complexity, items in by_complexity.items():
        passed = sum(1 for r in items if r["pass"])
        total = len(items)
        avg_agents = sum(r["actual_agents"] for r in items) / total if total else 0

        print(f"{complexity.upper():15} | {passed}/{total} passed | "
              f"Avg agents: {avg_agents:.1f}")

    # Overall statistics
    print()
    print("=" * 80)
    print("OVERALL STATISTICS")
    print("=" * 80)

    total_queries = len(results)
    passed = sum(1 for r in results if r["pass"])
    complexity_match = sum(1 for r in results if r["complexity_match"])
    agent_count_match = sum(1 for r in results if r["agent_count_close"])

    print(f"Total queries: {total_queries}")
    print(f"Passed: {passed}/{total_queries} ({100*passed/total_queries:.1f}%)")
    print(f"Complexity match: {complexity_match}/{total_queries} ({100*complexity_match/total_queries:.1f}%)")
    print(f"Agent count match: {agent_count_match}/{total_queries} ({100*agent_count_match/total_queries:.1f}%)")

    # Dimension coverage
    avg_coverage = sum(r["dimension_coverage"] for r in results) / total_queries
    print(f"Avg dimension coverage: {100*avg_coverage:.1f}%")

    # Agent distribution
    agent_counts = [r["actual_agents"] for r in results]
    print(f"Agent range: {min(agent_counts)}-{max(agent_counts)}")
    print(f"Avg agents: {sum(agent_counts)/len(agent_counts):.1f}")

    # Target validation
    print()
    print("=" * 80)
    target_met = passed >= 16  # 80% target
    print(f"TARGET: {'✓ MET' if target_met else '✗ NOT MET'} (16/20 required, {passed}/20 achieved)")
    print("=" * 80)

    # Failed queries
    if passed < total_queries:
        print()
        print("FAILED QUERIES:")
        for result in results:
            if not result["pass"]:
                print(f"  ✗ Q{result['query_id']}: {result['query'][:60]}")
                print(f"    Expected: {result['expected_complexity']}, {result['expected_agents']} agents")
                print(f"    Actual: {result['actual_complexity']}, {result['actual_agents']} agents")

    return results, target_met


async def main():
    """Main entry point."""
    try:
        results, success = await run_evaluation()
        sys.exit(0 if success else 1)
    except FileNotFoundError:
        print("Error: evaluation_dataset.json not found")
        print("Please run this script from the project root directory")
        sys.exit(1)
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
