"""Utilities for managing multiple MCP server connections for the research agent."""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Type, Union

try:
    from agno.tools.mcp import MultiMCPTools, MCPTools, StreamableHTTPClientParams  # type: ignore
except ImportError:  # pragma: no cover - Agno is an application dependency
    MultiMCPTools = None  # type: ignore[misc, assignment]
    MCPTools = None  # type: ignore[misc, assignment]
    StreamableHTTPClientParams = None  # type: ignore[misc, assignment]

from utils.logger import get_enhanced_logger


logger = get_enhanced_logger("mcp_manager")


@dataclass
class MCPServerConfig:
    """Normalized configuration for an MCP connection provided by Chainlit."""

    name: str
    transport: str
    url: Optional[str] = None
    command: Optional[str] = None
    args: Sequence[str] = field(default_factory=list)
    env: Dict[str, str] = field(default_factory=dict)
    headers: Dict[str, str] = field(default_factory=dict)

    def command_string(self) -> Optional[str]:
        """Return the executable command string for stdio transports."""
        if not self.command:
            return None

        parts: List[str] = [self.command]
        parts.extend([arg for arg in self.args if arg])
        command = " ".join(parts).strip()
        return command or None


class MultiMCPServerManager:
    """
    Aggregate multiple Chainlit-provided MCP servers into a single Agno MultiMCPTools instance.
    """

    def __init__(
        self,
        on_toolkit_changed: Optional[Callable[[Optional[Any]], None]] = None,
        *,
        allow_partial_failure: bool = True,
        timeout_seconds: Optional[int] = 30,
        logger_instance: Optional[logging.Logger] = None,
        mcp_tools_cls: Optional[Type[Any]] = None,
    ):
        if mcp_tools_cls is None:
            if MultiMCPTools is None:  # pragma: no cover - validated at runtime
                raise ImportError(
                    "MultiMCPServerManager requires agno >= 0.3.0. "
                    "Install application dependencies to enable MCP support."
                )
            mcp_tools_cls = MultiMCPTools  # type: ignore[assignment]

        self._logger = logger_instance or get_enhanced_logger(__name__)
        self._on_toolkit_changed = on_toolkit_changed or (lambda _toolkit: None)
        self._allow_partial_failure = allow_partial_failure
        self._timeout_seconds = timeout_seconds
        self._mcp_tools_cls: Type[Any] = mcp_tools_cls

        self._connections: Dict[str, MCPServerConfig] = {}
        self._toolkit: Optional[Any] = None
        self._lock = asyncio.Lock()

    @property
    def toolkit(self) -> Optional[Any]:
        """Return the currently connected MultiMCPTools instance, if any."""
        return self._toolkit

    def list_connections(self) -> List[MCPServerConfig]:
        """Return the configured MCP connections."""
        return list(self._connections.values())

    async def upsert_connection(self, config: MCPServerConfig) -> Optional[Any]:
        """
        Add or update a connection and refresh the aggregated toolkit.
        """
        async with self._lock:
            self._logger.debug(f"Upserting MCP connection '{config.name}' (transport={config.transport})")
            self._connections[config.name] = config
            return await self._rebuild_toolkit_locked()

    async def remove_connection(self, name: str) -> None:
        """
        Remove a connection and refresh the aggregated toolkit.
        """
        async with self._lock:
            if name in self._connections:
                self._logger.debug(f"Removing MCP connection '{name}'")
                del self._connections[name]
                await self._rebuild_toolkit_locked()
            else:
                self._logger.debug(f"Attempted to remove unknown MCP connection '{name}'")

    async def clear(self) -> None:
        """Remove all connections and close any active toolkit."""
        async with self._lock:
            self._connections.clear()
            await self._close_toolkit_locked()
            self._notify_toolkit_change(None)

    async def _close_toolkit_locked(self) -> None:
        """Close the active toolkit. Caller must hold the lock."""
        if self._toolkit is None:
            return

        try:
            await self._toolkit.close()
        except RuntimeError as exc:
            # Suppress "Attempted to exit cancel scope in a different task" errors
            # This happens when cleanup occurs after cancellation in a different task context
            error_msg = str(exc)
            if "cancel scope" in error_msg.lower() or "different task" in error_msg.lower():
                self._logger.debug("Suppressed cross-task cancellation error during MCP cleanup: %s", exc)
            else:
                self._logger.warning("Error closing MCP toolkit: %s", exc)
        except asyncio.CancelledError:
            # If we're being cancelled, don't try to clean up - it will cause cross-task errors
            self._logger.debug("MCP toolkit cleanup was cancelled - skipping close()")
            raise
        except Exception as exc:  # pragma: no cover - defensive logging
            self._logger.warning("Error closing MCP toolkit: %s", exc)
        finally:
            self._toolkit = None

    async def _rebuild_toolkit_locked(self) -> Optional[Any]:
        """Rebuild the MultiMCPTools aggregate based on current connections."""
        await self._close_toolkit_locked()

        if not self._connections:
            self._logger.info("MCP connection list empty; clearing toolkit")
            self._notify_toolkit_change(None)
            return None

        commands: List[str] = []
        urls_without_headers: List[str] = []
        url_transports_without_headers: List[str] = []
        individual_toolkits: List[Any] = []  # Individual MCPTools instances for URLs with headers
        merged_env: Dict[str, str] = {}

        for config in self._connections.values():
            transport = (config.transport or "").strip().lower()

            if config.env:
                merged_env.update({k: v for k, v in config.env.items() if v is not None})

            if transport in {"stdio"}:
                command_string = config.command_string()
                if command_string:
                    commands.append(command_string)
                    self._logger.info(f"Added stdio command for MCP connection: {config.name} -> {command_string}")
                else:
                    self._logger.warning(
                        f"MCP connection '{config.name}' missing command string; skipping"
                    )
            elif transport in {"streamable-http", "streamable_http", "sse"}:
                if not config.url:
                    self._logger.warning(
                        f"MCP connection '{config.name}' missing URL for transport '{transport}'; skipping"
                    )
                    continue
                
                normalized_transport = transport.replace("_", "-")
                
                # If headers are provided, create individual MCPTools instance with StreamableHTTPClientParams
                if config.headers and StreamableHTTPClientParams is not None and MCPTools is not None:
                    try:
                        # Create StreamableHTTPClientParams with headers
                        server_params = StreamableHTTPClientParams(
                            url=config.url,
                            headers=config.headers,
                            timeout=self._timeout_seconds,
                        )
                        # Create individual MCPTools instance
                        individual_toolkit = MCPTools(
                            server_params=server_params,
                            transport=normalized_transport,
                        )
                        individual_toolkits.append(individual_toolkit)
                        headers_log = ", ".join([f"{k}: ***" for k in config.headers.keys()])
                        self._logger.info(
                            f"Created individual MCPTools for {config.name} with headers: {headers_log}"
                        )
                    except Exception as e:
                        self._logger.warning(
                            f"Failed to create individual MCPTools for {config.name}: {e}. "
                            "Falling back to URL-only connection."
                        )
                        # Fall back to URL-only
                        urls_without_headers.append(config.url)
                        url_transports_without_headers.append(normalized_transport)
                else:
                    # No headers, add to MultiMCPTools list
                    urls_without_headers.append(config.url)
                    url_transports_without_headers.append(normalized_transport)
                    headers_log = "none"
                    self._logger.info(
                        f"Added URL-based connection for MCP: {config.name} -> {config.url} "
                        f"({normalized_transport}) [headers: {headers_log}]"
                    )

        # Build MultiMCPTools for connections without headers
        multi_toolkit = None
        if commands or urls_without_headers:
            kwargs: Dict[str, Any] = {}
            if commands:
                kwargs["commands"] = commands
            if urls_without_headers:
                kwargs["urls"] = urls_without_headers
                kwargs["urls_transports"] = url_transports_without_headers
            
            # Ensure PATH is set for subprocess execution
            import os
            current_path = os.environ.get("PATH", "")
            additional_paths = [
                "/usr/local/bin",
                "/usr/bin",
                "/bin",
                "/opt/homebrew/bin",
                os.path.expanduser("~/.local/bin"),
                os.path.expanduser("~/.pyenv/shims"),
                os.path.expanduser("~/.pyenv/bin"),
            ]
            path_parts = current_path.split(os.pathsep)
            for additional_path in additional_paths:
                if additional_path not in path_parts and os.path.exists(additional_path):
                    path_parts.append(additional_path)
            full_path = os.pathsep.join(path_parts)

            if merged_env:
                merged_env["PATH"] = full_path
                kwargs["env"] = merged_env
            else:
                kwargs["env"] = {"PATH": full_path}
            
            if self._timeout_seconds is not None:
                kwargs["timeout_seconds"] = self._timeout_seconds
            kwargs["allow_partial_failure"] = self._allow_partial_failure

            multi_toolkit = self._mcp_tools_cls(**kwargs)

        # Combine individual toolkits with MultiMCPTools if needed
        if individual_toolkits and multi_toolkit:
            # Need to combine both - create a wrapper toolkit
            from agno.tools import Toolkit
            _logger_ref = self._logger
            class CombinedMCPToolkit(Toolkit):
                """Wrapper toolkit that combines individual MCPTools and MultiMCPTools."""
                def __init__(self, individual_toolkits: List[Any], multi_toolkit: Any):
                    super().__init__(name="CombinedMCPTools")
                    self._individual_toolkits = individual_toolkits
                    self._multi_toolkit = multi_toolkit
                    self._all_toolkits = individual_toolkits + [multi_toolkit]
                
                async def connect(self):
                    """Connect all toolkits."""
                    for toolkit in self._all_toolkits:
                        await toolkit.connect()
                
                async def close(self):
                    """Close all toolkits."""
                    for toolkit in self._all_toolkits:
                        try:
                            await toolkit.close()
                        except RuntimeError as e:
                            # Suppress cross-task cancellation errors
                            error_msg = str(e)
                            if "cancel scope" in error_msg.lower() or "different task" in error_msg.lower():
                                _logger_ref.debug(f"Suppressed cross-task cancellation error: {e}")
                            else:
                                _logger_ref.warning(f"Error closing toolkit: {e}")
                        except Exception as e:
                            _logger_ref.warning(f"Error closing toolkit: {e}")
                
                @property
                def functions(self):
                    """Combine functions from all toolkits."""
                    combined = {}
                    for toolkit in self._all_toolkits:
                        if hasattr(toolkit, 'functions'):
                            combined.update(toolkit.functions)
                    return combined
            
            toolkit = CombinedMCPToolkit(individual_toolkits, multi_toolkit)
        elif individual_toolkits:
            # Only individual toolkits with headers
            if len(individual_toolkits) == 1:
                toolkit = individual_toolkits[0]
            else:
                # Multiple individual toolkits - combine them
                from agno.tools import Toolkit
                _logger_ref = self._logger
                class CombinedMCPToolkit(Toolkit):
                    """Wrapper toolkit that combines multiple individual MCPTools."""
                    def __init__(self, toolkits: List[Any]):
                        super().__init__(name="CombinedMCPTools")
                        self._toolkits = toolkits
                    
                    async def connect(self):
                        """Connect all toolkits."""
                        for toolkit in self._toolkits:
                            await toolkit.connect()
                    
                    async def close(self):
                        """Close all toolkits."""
                        for toolkit in self._toolkits:
                            try:
                                await toolkit.close()
                            except RuntimeError as e:
                                # Suppress cross-task cancellation errors
                                error_msg = str(e)
                                if "cancel scope" in error_msg.lower() or "different task" in error_msg.lower():
                                    _logger_ref.debug(f"Suppressed cross-task cancellation error: {e}")
                                else:
                                    _logger_ref.warning(f"Error closing toolkit: {e}")
                            except Exception as e:
                                _logger_ref.warning(f"Error closing toolkit: {e}")
                    
                    @property
                    def functions(self):
                        """Combine functions from all toolkits."""
                        combined = {}
                        for toolkit in self._toolkits:
                            if hasattr(toolkit, 'functions'):
                                combined.update(toolkit.functions)
                        return combined
                
                toolkit = CombinedMCPToolkit(individual_toolkits)
        elif multi_toolkit:
            # Only MultiMCPTools
            toolkit = multi_toolkit
        else:
            self._logger.warning("No usable MCP connections found after normalization")
            self._notify_toolkit_change(None)
            return None

        # Connect the toolkit
        try:
            # Handle connection with graceful cancellation handling
            try:
                await toolkit.connect()
                self._logger.info("Successfully connected MCP toolkit(s)")
            except asyncio.CancelledError:
                self._logger.warning("MCP toolkit connection was cancelled - continuing without MCP tools")
                try:
                    await toolkit.close()
                except RuntimeError as exc:
                    # Suppress cross-task cancellation errors during cleanup
                    error_msg = str(exc)
                    if "cancel scope" in error_msg.lower() or "different task" in error_msg.lower():
                        self._logger.debug("Suppressed cross-task cancellation error: %s", exc)
                    else:
                        self._logger.warning("Error closing toolkit after cancellation: %s", exc)
                except Exception:  # pragma: no cover - cleanup best effort
                    pass
                # Don't raise - allow agent to continue without MCP tools
                self._notify_toolkit_change(None)
                return None
        except Exception as exc:
            self._logger.error(f"Failed to connect MCP toolkit: {exc}", exc_info=True)
            try:
                await toolkit.close()
            except RuntimeError as cleanup_exc:
                # Suppress cross-task cancellation errors during cleanup
                error_msg = str(cleanup_exc)
                if "cancel scope" in error_msg.lower() or "different task" in error_msg.lower():
                    self._logger.debug("Suppressed cross-task cancellation error during cleanup: %s", cleanup_exc)
                else:
                    self._logger.warning("Error closing toolkit after connection failure: %s", cleanup_exc)
            except Exception:  # pragma: no cover - cleanup best effort
                pass
            # If allow_partial_failure is True, don't raise - continue without MCP tools
            if self._allow_partial_failure:
                self._logger.warning("Continuing without MCP tools due to connection failure (allow_partial_failure=True)")
                self._notify_toolkit_change(None)
                return None
            raise

        self._toolkit = toolkit
        self._notify_toolkit_change(toolkit)
        return toolkit

    def _notify_toolkit_change(self, toolkit: Optional[Any]) -> None:
        """Invoke the callback when the toolkit instance changes."""
        try:
            self._on_toolkit_changed(toolkit)
        except Exception as exc:  # pragma: no cover - defensive logging
            self._logger.warning(f"Error notifying toolkit change: {exc}")

    # --------------------------------------------------------------------- #
    # Connection normalization helpers
    # --------------------------------------------------------------------- #

    @staticmethod
    def build_config_from_chainlit(connection: Any) -> Optional[MCPServerConfig]:
        """
        Convert a Chainlit MCP connection into an MCPServerConfig.
        """
        data = MultiMCPServerManager._connection_to_dict(connection)

        name = (
            data.get("name")
            or getattr(connection, "name", None)
        )
        transport = (
            data.get("type")
            or data.get("transport")
            or data.get("clientType")
            or data.get("client_type")
            or getattr(connection, "type", None)
            or getattr(connection, "transport", None)
            or getattr(connection, "clientType", None)
            or getattr(connection, "client_type", None)
        )

        if not name or not transport:
            logger.warning(f"Invalid MCP connection payload: {data}")
            return None

        transport = str(transport).strip().lower().replace("_", "-")
        config_section: Dict[str, Any] = {}
        for key in ("config", "parameters", "params", "connection", "options"):
            value = data.get(key)
            if isinstance(value, dict):
                config_section = value
                break
        if not config_section and isinstance(data, dict):
            config_section = data

        url = (
            config_section.get("url")
            or config_section.get("endpoint")
            or data.get("url")
            or data.get("endpoint")
            or getattr(connection, "url", None)
        )
        command = (
            config_section.get("command")
            or data.get("command")
            or getattr(connection, "command", None)
        )

        args: Union[Sequence[str], str, None] = (
            config_section.get("args")
            or config_section.get("arguments")
            or data.get("args")
            or data.get("arguments")
            or getattr(connection, "args", None)
        )
        if isinstance(args, str):
            args = [arg for arg in args.split() if arg]
        elif not args:
            args = []

        env = (
            config_section.get("env")
            or config_section.get("environment")
            or data.get("env")
            or data.get("environment")
            or getattr(connection, "env", None)
        ) or {}
        if not isinstance(env, dict):
            env = {}

        # Extract HTTP headers from various possible locations
        headers = (
            config_section.get("headers")
            or config_section.get("httpHeaders")
            or config_section.get("http_headers")
            or config_section.get("http-headers")
            or data.get("headers")
            or data.get("httpHeaders")
            or data.get("http_headers")
            or data.get("http-headers")
            or getattr(connection, "headers", None)
            or getattr(connection, "httpHeaders", None)
            or getattr(connection, "http_headers", None)
        ) or {}
        
        # Debug: log raw headers value
        if headers:
            logger.debug(f"Raw headers extracted for {name}: {type(headers)} = {headers}")
        
        if not isinstance(headers, dict):
            # Try to parse if it's a JSON string
            if isinstance(headers, str):
                try:
                    import json
                    headers = json.loads(headers)
                    logger.debug(f"Parsed headers from JSON string for {name}")
                except (json.JSONDecodeError, ValueError) as e:
                    logger.warning(f"Failed to parse headers JSON string for {name}: {e}")
                    headers = {}
            else:
                logger.warning(f"Headers for {name} is not a dict or string: {type(headers)}")
                headers = {}
        
        # Normalize headers to string keys and values
        normalized_headers = {}
        for k, v in headers.items():
            if v is not None:
                normalized_headers[str(k)] = str(v)
        
        # Debug: log normalized headers (masking sensitive values)
        if normalized_headers:
            masked_headers = {k: "***" if k.lower() in ("authorization", "api-key", "apikey", "token") else v 
                            for k, v in normalized_headers.items()}
            logger.info(f"Extracted {len(normalized_headers)} header(s) for {name}: {masked_headers}")

        return MCPServerConfig(
            name=name,
            transport=transport,
            url=url,
            command=command,
            args=list(args),  # type: ignore[arg-type]
            env={str(k): str(v) for k, v in env.items()},
            headers=normalized_headers,
        )

    @staticmethod
    def _connection_to_dict(connection: Any) -> Dict[str, Any]:
        """Attempt to convert a Chainlit connection object to a dictionary."""
        if connection is None:
            return {}

        for attr in ("model_dump", "dict"):
            method = getattr(connection, attr, None)
            if callable(method):
                try:
                    return method()  # type: ignore[call-arg]
                except Exception:
                    continue

        if hasattr(connection, "__dict__"):
            return {
                key: value
                for key, value in connection.__dict__.items()
                if not key.startswith("_")
            }

        return {}
