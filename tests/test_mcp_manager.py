from typing import Any, List, Optional

import pytest

from agent.mcp_manager import MCPServerConfig, MultiMCPServerManager


class DummyMultiMCPTools:
    instances: List["DummyMultiMCPTools"] = []

    def __init__(self, **kwargs: Any):
        self.kwargs = kwargs
        self.closed = False
        DummyMultiMCPTools.instances.append(self)

    async def connect(self) -> None:
        return None

    async def close(self) -> None:
        self.closed = True


@pytest.mark.asyncio
async def test_multi_mcp_manager_builds_mixed_connections():
    callbacks: List[Optional[Any]] = []

    manager = MultiMCPServerManager(
        on_toolkit_changed=lambda toolkit: callbacks.append(toolkit),
        mcp_tools_cls=DummyMultiMCPTools,
        timeout_seconds=15,
    )

    cfg_stdio = MCPServerConfig(
        name="airbnb",
        transport="stdio",
        command="npx",
        args=["-y", "@openbnb/mcp-server-airbnb"],
        env={"A": "1"},
    )
    cfg_http = MCPServerConfig(
        name="calendar",
        transport="streamable-http",
        url="https://example.com/mcp",
        env={"B": "2"},
    )

    await manager.upsert_connection(cfg_stdio)
    await manager.upsert_connection(cfg_http)

    assert callbacks, "callback should be invoked when toolkit changes"
    toolkit_instance = callbacks[-1]
    assert isinstance(toolkit_instance, DummyMultiMCPTools)

    kwargs = toolkit_instance.kwargs
    assert kwargs["commands"] == ["npx -y @openbnb/mcp-server-airbnb"]
    assert kwargs["urls"] == ["https://example.com/mcp"]
    assert kwargs["urls_transports"] == ["streamable-http"]
    assert kwargs["env"] == {"A": "1", "B": "2"}
    assert kwargs["timeout_seconds"] == 15
    assert kwargs["allow_partial_failure"] is True

    # Removing remaining connections should close toolkit and emit None
    await manager.remove_connection("airbnb")
    await manager.remove_connection("calendar")

    assert toolkit_instance.closed is True
    assert callbacks[-1] is None


def test_build_config_from_chainlit_with_client_type():
    payload = {
        "name": "filesystem",
        "clientType": "stdio",
        "command": "npx",
        "args": ["-y", "@modelcontextprotocol/server-filesystem", "/tmp"],
    }

    config = MultiMCPServerManager.build_config_from_chainlit(payload)
    assert config is not None
    assert config.name == "filesystem"
    assert config.transport == "stdio"
    assert config.command == "npx"
    assert list(config.args) == ["-y", "@modelcontextprotocol/server-filesystem", "/tmp"]
