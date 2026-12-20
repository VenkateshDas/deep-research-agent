#!/usr/bin/env python3
"""Test spawn_subagents tool registration and schema."""

import sys
import json
import inspect
sys.path.insert(0, 'src')

from agent import ResearchAgent
try:
    from agno.utils.functions import get_function_schema
except ImportError:
    get_function_schema = None

def main():
    print("=" * 80)
    print("SPAWN_SUBAGENTS TOOL ANALYSIS")
    print("=" * 80)

    # Initialize agent
    print("\n[1] Initializing ResearchAgent...")
    agent = ResearchAgent(
        searxng_url='http://localhost:8080',
        openrouter_api_key='test_key'
    )
    print("✓ Agent initialized")

    # Check tool exists
    print("\n[2] Checking spawn_subagents_tool attribute...")
    if hasattr(agent, 'spawn_subagents_tool'):
        print("✓ spawn_subagents_tool exists")
        tool = agent.spawn_subagents_tool
    else:
        print("✗ spawn_subagents_tool NOT FOUND")
        return

    # Check tool properties
    print("\n[3] Tool Properties:")
    print(f"  - Type: {type(tool)}")
    print(f"  - Name: {tool.__name__ if hasattr(tool, '__name__') else 'NO NAME'}")
    print(f"  - Has docstring: {bool(tool.__doc__)}")
    if tool.__doc__:
        print(f"  - Docstring length: {len(tool.__doc__)} chars")
        print(f"  - Docstring preview:")
        print("    " + "\n    ".join(tool.__doc__.split('\n')[:5]))

    # Check signature
    print("\n[4] Function Signature:")
    sig = inspect.signature(tool)
    print(f"  Parameters: {list(sig.parameters.keys())}")
    for param_name, param in sig.parameters.items():
        print(f"    - {param_name}: {param.annotation if param.annotation != inspect.Parameter.empty else 'no type hint'}")
    print(f"  Return type: {sig.return_annotation if sig.return_annotation != inspect.Signature.empty else 'no type hint'}")

    # Check if it's in _base_tools
    print("\n[5] Tool Registration:")
    if tool in agent._base_tools:
        print("✓ spawn_subagents in _base_tools")
        index = agent._base_tools.index(tool)
        print(f"  - Position: {index + 1} of {len(agent._base_tools)}")
    else:
        print("✗ spawn_subagents NOT in _base_tools")

    # Get Agno function schema
    print("\n[6] Agno Function Schema:")
    if get_function_schema:
        try:
            schema = get_function_schema(tool)
            print(f"✓ Schema generated successfully")
            print(json.dumps(schema, indent=2))
        except Exception as e:
            print(f"✗ Schema generation failed: {e}")
            import traceback
            traceback.print_exc()
    else:
        print("  ⚠ get_function_schema not available, checking tool callable schema instead")
        # Try to call the tool's schema method if it exists
        if hasattr(tool, 'get_definition'):
            try:
                definition = tool.get_definition()
                print(f"  ✓ Tool definition:")
                print(json.dumps(definition, indent=2))
            except Exception as e:
                print(f"  ✗ Failed to get definition: {e}")

    # Check deep research member tools
    print("\n[7] Deep Research Member Tools:")
    if agent.research_team and len(agent.research_team.members) > 0:
        member = agent.research_team.members[0]
        print(f"  - Member name: {member.name}")
        print(f"  - Member has tools: {hasattr(member, 'tools')}")
        if hasattr(member, 'tools') and member.tools:
            print(f"  - Number of tools: {len(member.tools)}")
            for t in member.tools:
                if hasattr(t, '__name__'):
                    print(f"    - {t.__name__}")
                elif hasattr(t, 'name'):
                    print(f"    - {t.name}")
                else:
                    print(f"    - {type(t)}")
    else:
        print("  ✗ No team members found")

    print("\n" + "=" * 80)
    print("ANALYSIS COMPLETE")
    print("=" * 80)

if __name__ == "__main__":
    main()
