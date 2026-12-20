#!/usr/bin/env python3
"""Test actual research execution with 3 queries."""

import sys
import asyncio
import os
from datetime import datetime

sys.path.insert(0, 'src')

from agent import ResearchAgent


async def test_query(agent: ResearchAgent, query: str, complexity: str):
    """Test a single query with actual execution."""
    print("=" * 80)
    print(f"QUERY ({complexity.upper()}): {query}")
    print("=" * 80)

    try:
        # Create dynamic team
        print("\n[1] Creating dynamic team from query...")
        team = await agent.create_dynamic_team_from_query(query)

        if team is None:
            print("✗ Failed to create team")
            return None

        print(f"✓ Team created: {len(team.members)} members")
        for i, member in enumerate(team.members):
            print(f"  - Member {i+1}: {member.name}")

        # Execute research
        print("\n[2] Executing research...")
        start_time = datetime.now()

        response_content = ""
        async for chunk in team.arun(query):
            if hasattr(chunk, 'content') and chunk.content:
                response_content += str(chunk.content)

        duration = (datetime.now() - start_time).total_seconds()

        print(f"✓ Research completed in {duration:.1f}s")
        print(f"✓ Response length: {len(response_content)} characters")

        # Analyze response
        print("\n[3] Response Analysis:")

        # Check for citations
        citation_count = response_content.count('[') + response_content.count('](')
        print(f"  - Citations found: {citation_count}")

        # Check structure
        has_sections = '##' in response_content
        print(f"  - Has sections: {has_sections}")

        # Check for references
        has_references = 'reference' in response_content.lower() or 'source' in response_content.lower()
        print(f"  - Has references: {has_references}")

        # Word count
        word_count = len(response_content.split())
        print(f"  - Word count: {word_count}")

        # First 500 chars preview
        print("\n[4] Response Preview (first 500 chars):")
        print("-" * 80)
        print(response_content[:500])
        print("-" * 80)

        result = {
            "query": query,
            "complexity": complexity,
            "team_size": len(team.members),
            "duration": duration,
            "response_length": len(response_content),
            "word_count": word_count,
            "citations": citation_count,
            "has_sections": has_sections,
            "has_references": has_references,
            "response": response_content
        }

        return result

    except Exception as e:
        print(f"✗ Error: {e}")
        import traceback
        traceback.print_exc()
        return None


async def main():
    """Run tests on 3 queries."""

    # Check environment
    searxng_url = os.getenv('SEARXNG_URL', 'http://localhost:8080')
    openrouter_key = os.getenv('OPENROUTER_API_KEY')

    if not openrouter_key:
        print("ERROR: OPENROUTER_API_KEY not set")
        print("Please set environment variable: export OPENROUTER_API_KEY=your_key")
        return

    print("=" * 80)
    print("ACTUAL RESEARCH EXECUTION TEST - 3 QUERIES")
    print("=" * 80)
    print(f"SearXNG: {searxng_url}")
    print(f"API Key: {'✓' if openrouter_key else '✗'}")
    print()

    # Initialize agent
    print("Initializing ResearchAgent...")
    agent = ResearchAgent(
        searxng_url=searxng_url,
        openrouter_api_key=openrouter_key
    )
    print("✓ Agent initialized\n")

    # Test queries
    queries = [
        ("What is quantum computing?", "simple"),
        ("Compare Rust vs Go for backend web development", "complex"),
        ("Analyze the electric vehicle charging infrastructure in the United States", "complex")
    ]

    results = []

    for query, complexity in queries:
        result = await test_query(agent, query, complexity)
        if result:
            results.append(result)
        print()

    # Summary
    print("=" * 80)
    print("SUMMARY")
    print("=" * 80)

    for i, result in enumerate(results, 1):
        print(f"\n{i}. {result['complexity'].upper()}: {result['query'][:60]}")
        print(f"   Team: {result['team_size']} agents | Duration: {result['duration']:.1f}s")
        print(f"   Words: {result['word_count']} | Citations: {result['citations']}")
        print(f"   Sections: {'✓' if result['has_sections'] else '✗'} | References: {'✓' if result['has_references'] else '✗'}")

    print()
    print("=" * 80)

    # Save detailed results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = f"research_test_results_{timestamp}.txt"

    with open(output_file, 'w') as f:
        f.write("ACTUAL RESEARCH EXECUTION TEST RESULTS\n")
        f.write("=" * 80 + "\n\n")

        for result in results:
            f.write(f"QUERY ({result['complexity'].upper()}): {result['query']}\n")
            f.write("=" * 80 + "\n")
            f.write(f"Team size: {result['team_size']} agents\n")
            f.write(f"Duration: {result['duration']:.1f} seconds\n")
            f.write(f"Response length: {result['response_length']} characters\n")
            f.write(f"Word count: {result['word_count']}\n")
            f.write(f"Citations: {result['citations']}\n")
            f.write(f"Has sections: {result['has_sections']}\n")
            f.write(f"Has references: {result['has_references']}\n")
            f.write("\nFULL RESPONSE:\n")
            f.write("-" * 80 + "\n")
            f.write(result['response'])
            f.write("\n\n" + "=" * 80 + "\n\n")

    print(f"✓ Detailed results saved to: {output_file}")
    print()


if __name__ == "__main__":
    asyncio.run(main())
