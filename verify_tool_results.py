#!/usr/bin/env python3
"""Verify tool result extraction is working correctly."""
import asyncio
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from agent import ResearchAgent
from app.config import config


async def test_tool_result_extraction():
    """Test that tool results are being extracted properly from events."""
    print("=" * 80)
    print("Testing Tool Result Extraction Fix")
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
        max_search_results=5,
        max_concurrent_scrapes=5,
        search_depth=1
    )
    print(f"✓ Agent created with model: {agent.model_manager.get_current_model()}")

    # Test query - using a simple query
    print("\n2. Running test query...")
    query = "What is Python programming language?"
    print(f"   Query: {query}")

    tool_results = []
    tool_call_count = 0

    try:
        async for event in agent.arun_with_fallback(
            query=query,
            stream=True,
            stream_intermediate_steps=True
        ):
            event_type = getattr(event, 'event', 'Unknown')

            if event_type == "ToolCallStarted":
                tool_call_count += 1
                print(f"\n   [Tool Call {tool_call_count}] Started")

            elif event_type == "ToolCallCompleted":
                print(f"   [Tool Call {tool_call_count}] Completed")

                # Try to extract result (same logic as main.py)
                result = None

                # Check event.tool.result (ToolExecution object)
                if hasattr(event, 'tool'):
                    tool_obj = event.tool
                    if hasattr(tool_obj, 'result'):
                        result = tool_obj.result
                    elif hasattr(tool_obj, 'tool_result'):
                        result = tool_obj.tool_result

                # Fallback locations
                if not result and hasattr(event, 'tool_call') and hasattr(event.tool_call, 'function'):
                    result = getattr(event.tool_call.function, 'result', None)
                if not result and hasattr(event, 'result'):
                    result = event.result

                if result:
                    result_str = str(result)
                    tool_results.append(result_str)
                    print(f"   ✓ Result extracted ({len(result_str)} chars)")
                    print(f"   Preview: {result_str[:100]}...")
                else:
                    print(f"   ✗ No result found in event")
                    print(f"   Event attributes: {list(vars(event).keys())}")

        print(f"\n3. Verification Results:")
        print(f"   - Total tool calls: {tool_call_count}")
        print(f"   - Results extracted: {len(tool_results)}")

        success = len(tool_results) == tool_call_count
        if success:
            print("\n✓ SUCCESS: All tool results were extracted correctly!")
        else:
            print(f"\n✗ FAILURE: {tool_call_count - len(tool_results)} results were not extracted")

        return success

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
    success = asyncio.run(test_tool_result_extraction())
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
