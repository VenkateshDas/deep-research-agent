"""MCP (Model Context Protocol) handler for connection management."""

from __future__ import annotations

import asyncio
from typing import Any, Dict, List, Optional
from dataclasses import dataclass

import chainlit as cl

# Removed circular imports - simplified exception handling
from typing import Optional

@dataclass
class ErrorContext:
    """Simple error context without circular dependency."""
    component: str = ""
    operation: str = ""
    input_parameters: Optional[dict] = None
from utils.logger import get_enhanced_logger
from app.state.agent_state import get_agent_state_manager


class MCPConnectionHandler:
    """Handles MCP connections and tool management."""
    
    def __init__(self):
        self.logger = get_enhanced_logger("mcp_handler")
        self.state_manager = get_agent_state_manager()
    
    async def handle_connection(self, connection: Any, session: Any) -> None:
        """Handle MCP connection established from Chainlit UI."""
        config = None
        try:
            state_manager = self.state_manager
            mcp_manager = state_manager.mcp_manager

            if not mcp_manager:
                # Try to initialize MCP manager if it doesn't exist
                self.logger.warning("Received MCP connection but no manager is available, attempting to initialize")
                try:
                    from app.lifecycle.agent_lifecycle import get_agent_lifecycle_manager
                    lifecycle_manager = get_agent_lifecycle_manager()
                    agent = state_manager.agent
                    if agent:
                        await lifecycle_manager._setup_mcp_manager(agent, "anonymous")
                        mcp_manager = state_manager.mcp_manager
                except Exception as init_error:
                    self.logger.error("Failed to initialize MCP manager", error=str(init_error), exc_info=True)
                
                if not mcp_manager:
                    self.logger.warning("MCP manager still not available after initialization attempt")
                    # Don't send error message - Chainlit will handle the error display
                    return

            # Build and register connection
            config = mcp_manager.build_config_from_chainlit(connection)
            if not config:
                self.logger.warning("Unable to parse MCP connection payload", payload=str(connection))
                # Don't send error message - let Chainlit handle it
                return

            self.logger.info("Attempting MCP connection", connection_name=config.name, transport=config.transport, command=config.command)

            # Handle connection with timeout and graceful cancellation handling
            # Don't use asyncio.shield() as it can cause cross-task cancellation issues
            try:
                await mcp_manager.upsert_connection(config)
            except asyncio.CancelledError:
                self.logger.warning("MCP connection was cancelled - agent will continue without MCP tools", connection_name=config.name)
                # Don't re-raise - allow agent to continue without this MCP connection
                # The MCP manager will handle this gracefully and continue without tools
                return

            # Cache tool metadata for later use (non-blocking)
            try:
                await self._cache_tool_metadata(config.name, session)
            except Exception as cache_error:
                # Don't fail the connection if caching fails
                self.logger.warning("Failed to cache tool metadata", connection_name=config.name, error=str(cache_error))

            # Notify user of successful connection
            await self._send_connection_notification(config, session)

        except asyncio.CancelledError:
            # Don't re-raise - Chainlit's internal code may have already failed
            # Allow graceful degradation - agent can continue without MCP tools
            config_name = getattr(config, 'name', 'unknown') if config else 'unknown'
            self.logger.warning("MCP connection handler was cancelled - continuing without MCP tools", config_name=config_name)
            # Don't re-raise - let the system continue
            return
        except Exception as exc:
            config_name = getattr(config, 'name', 'unknown') if config else 'unknown'
            self.logger.error("Failed to register MCP connection", config_name=config_name, error=str(exc), exc_info=True)
            # Only send error message for non-cancellation errors
            if not isinstance(exc, asyncio.CancelledError):
                try:
                    await cl.Message(
                        content=(
                            f"⚠️ **MCP connection failed**: Could not connect to `{config_name}`.\n"
                            f"Details: {str(exc)}"
                        )
                    ).send()
                except Exception:
                    # Ignore errors sending message
                    pass
    
    async def handle_disconnection(self, name: str, _session: Any) -> None:
        """Handle MCP disconnection."""
        try:
            state_manager = self.state_manager
            mcp_manager = state_manager.mcp_manager
            
            if not mcp_manager:
                self.logger.warning("Received MCP disconnect without active manager", mcp_name=name)
                return
            
            # Remove connection
            await mcp_manager.remove_connection(name)
            
            # Clean up cached metadata
            tool_metadata = state_manager.mcp_tool_metadata
            if name in tool_metadata:
                del tool_metadata[name]
            
            # Notify user - DISABLED to avoid cluttering the UI
            # await cl.Message(content=f"🔌 **MCP disconnected:** `{name}`").send()
            
            self.logger.info("MCP disconnection handled", mcp_name=name)
            
        except Exception as exc:
            self.logger.error("Failed to handle MCP disconnection", mcp_name=name, error=str(exc))
    
    async def _cache_tool_metadata(self, config_name: str, session: Any) -> None:
        """Cache tool metadata for later use."""
        try:
            # For Chainlit MCP sessions, we need to get tools from the toolkit, not the session
            # The session.list_tools() is not the right method for Chainlit's MCP integration
            state_manager = self.state_manager
            mcp_manager = state_manager.mcp_manager

            if mcp_manager and mcp_manager.toolkit:
                toolkit = mcp_manager.toolkit
                # Get tools from the MultiMCPTools toolkit
                if hasattr(toolkit, 'functions') and toolkit.functions:
                    formatted_tools = []
                    for func_name, func_obj in toolkit.functions.items():
                        tool_info = {
                            "name": func_name,
                            "description": getattr(func_obj, 'description', ''),
                            "parameters": getattr(func_obj, 'parameters', {}),
                        }
                        formatted_tools.append(tool_info)

                    # Update state
                    tool_metadata = state_manager.mcp_tool_metadata
                    tool_metadata[config_name] = formatted_tools

                    # Extract tool names for user notification
                    tool_names = [tool.get("name") for tool in formatted_tools if isinstance(tool, dict) and tool.get("name")]

                    self.logger.info("Cached MCP tool metadata from toolkit", config_name=config_name, tools_count=len(tool_names))
                    return

            # Fallback to session.list_tools() if toolkit approach doesn't work
            # Note: This may fail if Chainlit's internal code already cancelled the session
            if session and hasattr(session, 'list_tools'):
                try:
                    # Use timeout but don't use shield to avoid cross-task cancellation issues
                    tool_result = await asyncio.wait_for(
                        session.list_tools(),
                        timeout=10.0
                    )
                    tool_entries = []

                    if tool_result is not None:
                        if hasattr(tool_result, "tools"):
                            tool_entries = list(getattr(tool_result, "tools") or [])
                        elif isinstance(tool_result, dict) and "tools" in tool_result:
                            tool_entries = list(tool_result.get("tools") or [])

                    # Format tools for storage
                    formatted_tools = []
                    for tool in tool_entries:
                        if hasattr(tool, "model_dump"):
                            formatted_tools.append(tool.model_dump())
                        elif hasattr(tool, "dict"):
                            formatted_tools.append(tool.dict())
                        elif hasattr(tool, "__dict__"):
                            formatted_tools.append(
                                {k: v for k, v in tool.__dict__.items() if not k.startswith("_")}
                            )

                    # Update state
                    tool_metadata = state_manager.mcp_tool_metadata
                    tool_metadata[config_name] = formatted_tools

                    # Extract tool names for user notification
                    tool_names = [tool.get("name") for tool in formatted_tools if isinstance(tool, dict) and tool.get("name")]

                    self.logger.info("Cached MCP tool metadata from session", config_name=config_name, tools_count=len(tool_names))
                except asyncio.CancelledError:
                    self.logger.debug("Session list_tools was cancelled, skipping tool metadata caching", config_name=config_name)
                    # This is expected if Chainlit's internal code cancelled the operation
                except asyncio.TimeoutError:
                    self.logger.warning("Timeout retrieving MCP tool metadata", config_name=config_name)
            else:
                self.logger.debug("No session or session does not have list_tools method, skipping tool metadata caching", config_name=config_name, session_type=type(session).__name__ if session else "None")

        except asyncio.CancelledError:
            # Expected if Chainlit cancelled the operation
            self.logger.debug("Tool metadata caching was cancelled", config_name=config_name)
        except asyncio.TimeoutError:
            self.logger.warning("Timeout retrieving MCP tool metadata", config_name=config_name)
        except Exception as exc:
            self.logger.error("Failed to retrieve MCP tool metadata", config_name=config_name, error=str(exc), exc_info=True)
    
    async def _send_connection_notification(self, config: Any, session: Any) -> None:
        """Send connection notification to user."""
        try:
            # Get tool names
            tool_names = []
            tool_metadata = self.state_manager.mcp_tool_metadata
            if config.name in tool_metadata:
                tools = tool_metadata[config.name]
                tool_names = [tool.get("name") for tool in tools if isinstance(tool, dict) and tool.get("name")]
            
            # Send notification - DISABLED to avoid cluttering the UI
            # notification_content = (
            #     f"🔌 **MCP connected:** `{config.name}` ({getattr(config, 'transport', 'unknown')})"
            # )
            # if tool_names:
            #     notification_content += f"\nTools available: {', '.join(tool_names)}"
            
            # await cl.Message(content=notification_content).send()
            
        except Exception as error:
            self.logger.error("Failed to send connection notification", error=str(error))
    
    def get_available_tools(self) -> List[str]:
        """Get list of all available MCP tools."""
        try:
            tool_metadata = self.state_manager.mcp_tool_metadata
            all_tools = []
            
            for config_name, tools in tool_metadata.items():
                if isinstance(tools, list):
                    config_tools = [tool.get("name") for tool in tools if isinstance(tool, dict) and tool.get("name")]
                    all_tools.extend(config_tools)
            
            return all_tools
            
        except Exception as error:
            self.logger.error("Failed to get available tools", error=str(error))
            return []
    
    def get_tool_metadata(self, tool_name: str) -> Optional[Dict[str, Any]]:
        """Get metadata for a specific tool."""
        try:
            tool_metadata = self.state_manager.mcp_tool_metadata
            
            for config_name, tools in tool_metadata.items():
                if isinstance(tools, list):
                    for tool in tools:
                        if isinstance(tool, dict) and tool.get("name") == tool_name:
                            return tool
            
            return None
            
        except Exception as error:
            self.logger.error("Failed to get tool metadata", tool_name=tool_name, error=str(error))
            return None


# Global MCP handler instance
_mcp_handler: Optional[MCPConnectionHandler] = None


def get_mcp_handler() -> MCPConnectionHandler:
    """Get the global MCP handler instance."""
    global _mcp_handler
    if _mcp_handler is None:
        _mcp_handler = MCPConnectionHandler()
    return _mcp_handler


# Backward compatibility functions
async def on_mcp_connect(connection: Any, session: Any) -> None:
    """Handle MCP connection (Chainlit event handler)."""
    handler = get_mcp_handler()
    await handler.handle_connection(connection, session)


async def on_mcp_disconnect(name: str, _session: Any) -> None:
    """Handle MCP disconnection (Chainlit event handler)."""
    handler = get_mcp_handler()
    await handler.handle_disconnection(name, _session)


def get_mcp_tool_names() -> List[str]:
    """Get available MCP tool names."""
    handler = get_mcp_handler()
    return handler.get_available_tools()


def get_mcp_tool_info(tool_name: str) -> Optional[Dict[str, Any]]:
    """Get MCP tool information."""
    handler = get_mcp_handler()
    return handler.get_tool_metadata(tool_name)