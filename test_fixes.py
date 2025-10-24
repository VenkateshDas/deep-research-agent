#!/usr/bin/env python3
"""Test script to verify agent fixes."""
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from agent import ResearchAgent
from app.config import config
import asyncio


async def test_agent():
    """Test agent with simple query."""
    print("=" * 80)
    print("Testing Research Agent Fixes")
    print("=" * 80)

    # Create agent
    print("\n1. Creating agent...")
    agent = ResearchAgent(
        model_provider=config.model_provider,
        openrouter_api_key=config.openrouter_api_key,
        openrouter_base_url=config.openrouter_base_url,
        gemini_api_key=config.gemini_api_key,
        gemini_base_url=config.gemini_base_url,
        searxng_url=config.searxng_url,
        max_search_results=config.max_search_results,
        max_concurrent_scrapes=config.max_concurrent_scrapes,
        search_depth=config.search_depth
    )
    print("✓ Agent created successfully")
    print(f"   - Model: {agent.model_manager.get_current_model()}")
    print(f"   - Max results: {config.max_search_results}")
    print(f"   - Tool call limit: 5 (hardcoded)")

    # Test query
    print("\n2. Running test query...")
    query = "What is artificial intelligence?"
    print(f"   Query: {query}")

    tool_call_count = 0
    content_chunks = []

    try:
        async for event in agent.arun_with_fallback(
            query=query,
            stream=True,
            stream_intermediate_steps=True
        ):
            event_type = getattr(event, 'event', 'Unknown')

            if event_type == "ToolCallStarted":
                tool_call_count += 1
                print(f"   [Tool Call {tool_call_count}] Started")

            elif event_type == "ToolCallCompleted":
                print(f"   [Tool Call {tool_call_count}] Completed")

            elif event_type == "RunContent":
                if hasattr(event, 'content'):
                    content_chunks.append(event.content)

            elif event_type == "RunCompleted":
                print(f"   [Run] Completed")

        print(f"\n✓ Query completed successfully")
        print(f"   - Total tool calls: {tool_call_count}")
        print(f"   - Content chunks: {len(content_chunks)}")
        print(f"   - Total content length: {len(''.join(content_chunks))} chars")

        # Verify fixes
        print("\n3. Verifying fixes...")
        checks = []

        # Check 1: Tool call limit
        if tool_call_count <= 5:
            print(f"   ✓ Tool call limit respected ({tool_call_count} ≤ 5)")
            checks.append(True)
        else:
            print(f"   ✗ Tool call limit exceeded ({tool_call_count} > 5)")
            checks.append(False)

        # Check 2: Content received
        if content_chunks:
            print(f"   ✓ Content streaming works ({len(content_chunks)} chunks)")
            checks.append(True)
        else:
            print(f"   ✗ No content received")
            checks.append(False)

        # Check 3: No "assistant" prefix
        full_content = ''.join(content_chunks)
        if not full_content.startswith("assistant"):
            print(f"   ✓ No 'assistant' prefix in output")
            checks.append(True)
        else:
            print(f"   ✗ 'assistant' prefix found in output")
            checks.append(False)

        # Check 4: Content length reasonable
        if len(full_content) > 0 and len(full_content) < 50000:
            print(f"   ✓ Content length reasonable ({len(full_content)} chars)")
            checks.append(True)
        else:
            print(f"   ✗ Content length issue ({len(full_content)} chars)")
            checks.append(False)

        print("\n" + "=" * 80)
        if all(checks):
            print("✓ ALL CHECKS PASSED - Fixes are working!")
        else:
            print(f"✗ {len([c for c in checks if not c])}/{len(checks)} CHECKS FAILED")
        print("=" * 80)

        # Show sample output
        if full_content:
            print("\n4. Sample output (first 500 chars):")
            print("-" * 80)
            print(full_content[:500])
            if len(full_content) > 500:
                print("...[truncated]")
            print("-" * 80)

        return all(checks)

    except Exception as e:
        print(f"\n✗ Error during test: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Main test function."""
    # Check environment
    if config.model_provider == "openrouter":
        if not config.openrouter_api_key:
            print("ERROR: OPENROUTER_API_KEY not set")
            return 1
    elif config.model_provider == "gemini":
        if not config.gemini_api_key:
            print("ERROR: GEMINI_API_KEY not set")
            return 1

    # Run test
    success = asyncio.run(test_agent())
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
