"""Chainlit application main entry point."""
import json
import chainlit as cl
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterable

# Add src directory to Python path
src_path = Path(__file__).parent.parent
sys.path.insert(0, str(src_path))

from agent import ResearchAgent
from app.config import config
from utils.logger import setup_logger
import logging
from core import IngestionResult, get_ingestion_service
from agno.models.metrics import Metrics

# Ensure data layer and authentication registration runs before handlers are declared.
import core.data_layer  # noqa: F401
import core.auth  # noqa: F401

# Enable DEBUG logging if configured
log_level = logging.DEBUG if config.enable_debug_logging else logging.INFO
logger = setup_logger("chainlit_app", level=log_level)

# Global agent instance
agent: ResearchAgent = None
ingestion_service = get_ingestion_service()

COMMAND_KEYWORDS = (
    "remember",
    "remember this",
    "add to kb",
    "add this to kb",
    "add to knowledge base",
    "store in kb",
    "save to kb",
    "save in kb",
)
URL_PATTERN = re.compile(r"https?://\S+", re.IGNORECASE)


async def _ingest_uploaded_elements(message: cl.Message) -> None:
    """Process any file attachments uploaded with the user's message."""
    if not getattr(message, "elements", None):
        return

    results = []
    author = getattr(message, "author", None)

    for element in message.elements:
        file_path = getattr(element, "path", None)
        if not file_path:
            continue

        result: IngestionResult = await ingestion_service.ingest_path(
            Path(file_path),
            original_name=getattr(element, "name", None),
            mime_type=getattr(element, "mime", None),
            user_id=str(author or ""),
        )
        results.append((element, result))

    if not results:
        return

    lines = []
    for element, result in results:
        status = "✅" if result.success else "⚠️"
        display_name = getattr(element, "name", None) or Path(getattr(element, "path")).name  # type: ignore[arg-type]
        lines.append(f"{status} `{display_name}` — {result.message}")

    await cl.Message(content="\n".join(lines)).send()


async def _handle_memory_command(message: cl.Message) -> bool:
    """Detect and process explicit 'remember/add to KB' commands."""
    text = (message.content or "").strip()
    if not text:
        return False

    lower_text = text.lower()
    if not any(keyword in lower_text for keyword in COMMAND_KEYWORDS):
        return False

    match = URL_PATTERN.search(text)
    if not match:
        return False

    raw_url = match.group(0).rstrip(").,")
    description = text[match.end():].strip(" -:\n\t")
    result = await ingestion_service.ingest_url(
        raw_url,
        description=description or None,
        user_id=str(getattr(message, "author", "")),
    )

    status = "✅" if result.success else "⚠️"
    await cl.Message(content=f"{status} {raw_url} — {result.message}").send()
    return True


@cl.on_chat_start
async def on_chat_start():
    """Initialize agent when chat starts."""
    global agent
    
    try:
        # Create welcome message
        llm_stack = (
            "- **OpenRouter** with 5 free models and auto-fallback"
            if config.model_provider == "openrouter"
            else "- **Google Gemini** with gemini-2.5-flash primary and gemma-3-27b fallback"
        )
        await cl.Message(
            content="# 🔬 Deep Research Agent\n\n"
                    "**Ask me anything!** I'll perform deep research and provide detailed answers.\n\n"
                    "### Getting Started\n"
                    "- 📄 Upload PDF, DOCX, XLSX, TXT, or image files to add them to the knowledge base automatically.\n"
                    "- 🔖 Use commands like `remember https://example.com` or `add to kb: <url>` to store web content for future use.\n"
                    "- ⚙️ Current model stack:\n"
                    f"  {llm_stack}"
        ).send()
        
        # Initialize agent
        agent = ResearchAgent(
            model_provider=config.model_provider,
            openrouter_api_key=config.openrouter_api_key,
            openrouter_base_url=config.openrouter_base_url,
            gemini_api_key=config.gemini_api_key,
            gemini_base_url=config.gemini_base_url,
            searxng_url=config.searxng_url,
            max_search_results=config.max_search_results,
            max_concurrent_scrapes=config.max_concurrent_scrapes,
            search_depth=config.search_depth,
            database_url=config.database_url,
            agno_db_url=config.agno_db_url,
            agno_db_schema=config.agno_db_schema,
            agno_pgvector_db_url=config.agno_pgvector_db_url,
            agno_pgvector_schema=config.agno_pgvector_schema,
            agno_pgvector_table=config.agno_pgvector_table,
        )
        
        logger.info("Research agent initialized successfully")
        
    except Exception as e:
        logger.error(f"Failed to initialize agent: {str(e)}")
        await cl.Message(
            content=f"❌ **Error initializing agent:** {str(e)}\n\n"
                    "Please check your configuration and try again."
        ).send()


@cl.on_chat_resume
async def on_chat_resume(thread: dict):
    """
    Resume a previous chat conversation.

    This handler is called when a user selects a previous conversation from chat history.
    It restores the agent state and shows a welcome back message.

    Args:
        thread: Dictionary containing thread metadata (id, name, userId, etc.)
    """
    global agent

    try:
        logger.info(f"Resuming chat thread: {thread.get('id', 'unknown')}")

        # Initialize agent for resumed session
        agent = ResearchAgent(
            model_provider=config.model_provider,
            openrouter_api_key=config.openrouter_api_key,
            openrouter_base_url=config.openrouter_base_url,
            gemini_api_key=config.gemini_api_key,
            gemini_base_url=config.gemini_base_url,
            searxng_url=config.searxng_url,
            max_search_results=config.max_search_results,
            max_concurrent_scrapes=config.max_concurrent_scrapes,
            search_depth=config.search_depth,
            database_url=config.database_url,
            agno_db_url=config.agno_db_url,
            agno_db_schema=config.agno_db_schema,
            agno_pgvector_db_url=config.agno_pgvector_db_url,
            agno_pgvector_schema=config.agno_pgvector_schema,
            agno_pgvector_table=config.agno_pgvector_table,
        )

        # Get thread name for welcome message
        thread_name = thread.get("name", "conversation")
        await cl.Message(
            content=f"**Welcome back!** Resuming your conversation: *{thread_name}*"
        ).send()

        logger.info("Chat resumed successfully")

    except Exception as e:
        logger.error(f"Failed to resume chat: {str(e)}")
        await cl.Message(
            content=f"❌ **Error resuming chat:** {str(e)}\n\n"
                    "Starting a new conversation instead."
        ).send()


@cl.on_message
async def on_message(message: cl.Message):
    """Handle incoming messages."""
    global agent

    if not agent:
        await cl.Message(content="❌ Agent not initialized. Please restart the chat.").send()
        return

    def _extract_metrics_dict(metrics_obj: Any) -> Dict[str, Any]:
        metrics_dict: Dict[str, Any] = {}
        if metrics_obj is None:
            return metrics_dict

        try:
            if isinstance(metrics_obj, Metrics):
                metrics_dict = metrics_obj.to_dict()
            elif hasattr(metrics_obj, "to_dict"):
                metrics_dict = metrics_obj.to_dict()  # type: ignore[assignment]
            elif isinstance(metrics_obj, dict):
                metrics_dict = dict(metrics_obj)
        except Exception as metrics_error:  # pragma: no cover - defensive
            logger.warning(f"Failed to normalize metrics: {metrics_error}")
            return {}

        cleaned: Dict[str, Any] = {}
        for key, value in metrics_dict.items():
            if value in (None, "", [], {}):
                continue
            if isinstance(value, (int, float)) and value == 0:
                continue
            cleaned[key] = value
        return cleaned

    def _format_metric_value(value: Any) -> str:
        if isinstance(value, int):
            return f"{value:,}"
        if isinstance(value, float):
            return f"{value:.2f}"
        return str(value)

    def _token_parts(metrics_dict: Dict[str, Any]) -> Iterable[str]:
        token_keys = [
            ("input_tokens", "Input"),
            ("output_tokens", "Output"),
            ("total_tokens", "Total"),
            ("cache_read_tokens", "Cache read"),
            ("cache_write_tokens", "Cache write"),
            ("reasoning_tokens", "Reasoning"),
            ("audio_total_tokens", "Audio"),
        ]
        for key, label in token_keys:
            value = metrics_dict.get(key)
            if isinstance(value, (int, float)) and value:
                yield f"{label}: {_format_metric_value(value)}"

    def _time_parts(metrics_dict: Dict[str, Any]) -> Iterable[str]:
        duration = metrics_dict.get("duration")
        if isinstance(duration, (int, float)) and duration > 0:
            yield f"Duration: {_format_metric_value(duration)}s"

        time_to_first = metrics_dict.get("time_to_first_token")
        if isinstance(time_to_first, (int, float)) and time_to_first > 0:
            yield f"First token: {_format_metric_value(time_to_first)}s"

        output_tokens = metrics_dict.get("output_tokens")
        if (
            isinstance(output_tokens, (int, float))
            and isinstance(duration, (int, float))
            and duration > 0
        ):
            yield f"Tokens/sec: {output_tokens / duration:.2f}"

    def _format_run_metrics(metrics_obj: Any) -> str:
        metrics_dict = _extract_metrics_dict(metrics_obj)
        if not metrics_dict:
            return ""

        lines = []
        token_summary = list(_token_parts(metrics_dict))
        if token_summary:
            lines.append("- **Tokens:** " + ", ".join(token_summary))

        timing_summary = list(_time_parts(metrics_dict))
        if timing_summary:
            lines.append("- **Timing:** " + ", ".join(timing_summary))

        provider_metrics = metrics_dict.get("provider_metrics")
        if isinstance(provider_metrics, dict) and provider_metrics:
            provider_parts = ", ".join(
                f"{key}: {_format_metric_value(value)}" for key, value in provider_metrics.items()
            )
            lines.append(f"- **Provider metrics:** {provider_parts}")

        additional_metrics = metrics_dict.get("additional_metrics")
        if isinstance(additional_metrics, dict) and additional_metrics:
            additional_parts = ", ".join(
                f"{key}: {_format_metric_value(value)}" for key, value in additional_metrics.items()
            )
            lines.append(f"- **Additional metrics:** {additional_parts}")

        return "\n".join(lines)

    def _format_message_metrics(metrics_obj: Any) -> str:
        metrics_dict = _extract_metrics_dict(metrics_obj)
        if not metrics_dict:
            return ""

        parts = []
        token_summary = list(_token_parts(metrics_dict))
        if token_summary:
            parts.append("Tokens " + ", ".join(token_summary))

        timing_summary = list(_time_parts(metrics_dict))
        if timing_summary:
            parts.append(", ".join(timing_summary))

        return " | ".join(parts)

    def _stringify_message_content(message_obj: Any) -> str:
        if hasattr(message_obj, "get_content_string"):
            try:
                candidate = message_obj.get_content_string()
                if candidate:
                    return candidate
            except Exception as content_error:  # pragma: no cover - defensive
                logger.debug(f"Failed to extract message content: {content_error}")

        content_value = getattr(message_obj, "content", "")
        if isinstance(content_value, str):
            return content_value
        if content_value is None:
            return ""
        try:
            return json.dumps(content_value, ensure_ascii=False, indent=2)
        except TypeError:
            return str(content_value)

    def _format_message_trace(messages: Iterable[Any]) -> str:
        if not messages:
            return ""

        message_list = list(messages)
        total_messages = len(message_list)
        max_messages = 8
        truncated = total_messages > max_messages
        if truncated:
            display_messages = message_list[-max_messages:]
        else:
            display_messages = message_list

        lines = []
        if truncated:
            lines.append(
                f"_Showing last {max_messages} of {total_messages} messages passed to the model._"
            )
            lines.append("")

        start_index = total_messages - len(display_messages) + 1
        for offset, message_obj in enumerate(display_messages):
            role = getattr(message_obj, "role", "unknown").capitalize()
            name = getattr(message_obj, "name", None)
            header = f"{start_index + offset}. **{role}**"
            if name:
                header += f" ({name})"
            lines.append(header)

            content_str = _stringify_message_content(message_obj).strip()
            if content_str:
                max_chars = 600
                if len(content_str) > max_chars:
                    content_str = content_str[:max_chars].rstrip() + "…"
                quoted = "\n".join(
                    f"> {line}" if line.strip() else ">"
                    for line in content_str.splitlines()
                )
                lines.append(quoted)

            tool_name = getattr(message_obj, "tool_name", None)
            if tool_name:
                lines.append(f"_Tool:_ {tool_name}")

            tool_args = getattr(message_obj, "tool_args", None)
            if tool_args:
                try:
                    serialized_args = json.dumps(tool_args, ensure_ascii=False)
                except TypeError:
                    serialized_args = str(tool_args)
                lines.append(f"_Args:_ {serialized_args}")

            message_metrics = _format_message_metrics(getattr(message_obj, "metrics", None))
            if message_metrics:
                lines.append(f"_Metrics:_ {message_metrics}")

            lines.append("")

        return "\n".join(line for line in lines).strip()

    await _ingest_uploaded_elements(message)
    if await _handle_memory_command(message):
        return

    try:
        # Create main response message
        msg = cl.Message(content="")
        await msg.send()

        # Track tool steps and content
        tool_steps = {}  # Map tool_call_id to Step object
        content_buffer = []  # Buffer for content chunks
        message_trace_text = ""
        run_metrics_text = ""
        run_metrics_dict: Dict[str, Any] = {}

        def _extract_tool_args(event_obj):
            """Best-effort extraction of tool arguments from different event shapes."""
            candidates = []
            if hasattr(event_obj, "tool") and hasattr(event_obj.tool, "tool_args"):
                candidates.append(event_obj.tool.tool_args)
            if hasattr(event_obj, "tool_args"):
                candidates.append(event_obj.tool_args)
            if hasattr(event_obj, "tool_call"):
                tool_call = getattr(event_obj, "tool_call")
                if hasattr(tool_call, "arguments"):
                    candidates.append(tool_call.arguments)
                if hasattr(tool_call, "function"):
                    func = tool_call.function
                    if hasattr(func, "arguments"):
                        candidates.append(func.arguments)
            for candidate in candidates:
                if not candidate:
                    continue
                if isinstance(candidate, dict):
                    return candidate
                # Gemini may provide JSON string payloads
                if isinstance(candidate, str):
                    import json
                    try:
                        parsed = json.loads(candidate)
                        if isinstance(parsed, dict):
                            return parsed
                    except Exception:
                        return {"raw": candidate}
            return {}

        def _extract_tool_result(event_obj):
            """Best-effort extraction of tool outputs from different event shapes."""
            result_candidates = []
            if hasattr(event_obj, "tool"):
                tool_obj = getattr(event_obj, "tool")
                for attr in ("result", "tool_result", "output", "response"):
                    if hasattr(tool_obj, attr):
                        result_candidates.append(getattr(tool_obj, attr))
            for attr in ("result", "tool_result", "tool_output", "output"):
                if hasattr(event_obj, attr):
                    result_candidates.append(getattr(event_obj, attr))
            if hasattr(event_obj, "tool_call"):
                tool_call = getattr(event_obj, "tool_call")
                for attr in ("result", "output"):
                    if hasattr(tool_call, attr):
                        result_candidates.append(getattr(tool_call, attr))
                if hasattr(tool_call, "function"):
                    func = tool_call.function
                    for attr in ("result", "output"):
                        if hasattr(func, attr):
                            result_candidates.append(getattr(func, attr))
            for candidate in result_candidates:
                if candidate:
                    return candidate
            return None

        # Stream response from agent
        async for event in agent.arun_with_fallback(
            query=message.content,
            stream=True,
            stream_intermediate_steps=True
        ):
            # Debug log all events with details
            event_type = getattr(event, 'event', 'Unknown')
            if config.enable_debug_logging:
                # Inspect event structure
                event_attrs = {k: str(v)[:100] for k, v in vars(event).items() if not k.startswith('_')}
                logger.debug(f"Event: {event_type} | Attrs: {event_attrs}")

            # Handle different event types
            if hasattr(event, 'event'):
                # Tool call started
                if event.event == "ToolCallStarted":
                    tool_obj = getattr(event, 'tool', None)
                    tool_name = getattr(tool_obj, 'tool_name', None) or "search"
                    tool_call_id = getattr(event, 'tool_call_id', None)
                    if not tool_call_id and tool_obj:
                        tool_call_id = getattr(tool_obj, 'tool_call_id', None)

                    # Create step
                    step = cl.Step(
                        name=f"🔍 {tool_name}",
                        type="tool",
                        parent_id=msg.id
                    )
                    step.input = "Searching..."

                    # Extract query from tool args
                    try:
                        args = _extract_tool_args(event)
                        if args:
                            query_value = (
                                args.get('query')
                                or args.get('q')
                                or args.get('raw')
                                or next((v for v in args.values() if isinstance(v, str)), None)
                            )
                            if query_value:
                                trimmed_query = query_value.strip()
                                if len(trimmed_query) > 80:
                                    trimmed_query = trimmed_query[:77] + "..."
                                step.input = f"Searching for: {trimmed_query}"
                        if not step.input:
                            step.input = "Searching..."
                    except:
                        step.input = "Searching..."

                    await step.send()
                    if tool_call_id:
                        tool_steps[tool_call_id] = step
                    else:
                        # Fallback: keep most recent step for completion matching
                        tool_steps["__last__"] = step
                        logger.warning("ToolCallStarted event missing tool_call_id; using fallback mapping")
                    logger.info(f"Tool started: {tool_name}")

                # Tool call completed
                elif event.event == "ToolCallCompleted":
                    tool_obj = getattr(event, 'tool', None)
                    tool_call_id = getattr(event, 'tool_call_id', None)
                    if not tool_call_id and tool_obj:
                        tool_call_id = getattr(tool_obj, 'tool_call_id', None)
                    step = tool_steps.get(tool_call_id) if tool_call_id else None
                    if not step and "__last__" in tool_steps:
                        step = tool_steps["__last__"]
                        logger.warning("ToolCallCompleted event missing matching tool_call_id; using fallback step")

                    if step:
                        try:
                            result = _extract_tool_result(event)

                            if result:
                                result_str = str(result)
                                normalized = result_str.lower()
                                if normalized.startswith("error"):
                                    step.output = f"✗ {result_str}"
                                elif "could not extract content" in normalized or "blocked access" in normalized:
                                    step.output = f"⚠️ {result_str}"
                                elif "no search results" in normalized:
                                    step.output = f"⚠️ {result_str}"
                                else:
                                    step.output = result_str
                            else:
                                step.output = "✓ Search completed"
                                logger.warning(f"No result found in ToolCallCompleted event")
                        except Exception as e:
                            logger.error(f"Error extracting tool result: {e}")
                            import traceback
                            logger.error(traceback.format_exc())
                            step.output = "✗ Error extracting result"

                        await step.update()
                        if tool_call_id and tool_call_id in tool_steps:
                            del tool_steps[tool_call_id]
                        elif "__last__" in tool_steps:
                            del tool_steps["__last__"]

                # Content chunk received
                elif event.event == "RunContent":
                    if hasattr(event, 'content') and event.content:
                        content_chunk = event.content
                        content_buffer.append(content_chunk)
                        await msg.stream_token(content_chunk)

                # Run completed
                elif event.event == "RunCompleted":
                    # Use buffered content or event content
                    if content_buffer:
                        msg.content = ''.join(content_buffer)
                    elif hasattr(event, 'content') and event.content:
                        msg.content = event.content
                    logger.info(f"Run completed with {len(content_buffer)} content chunks")

                    if hasattr(event, 'metrics') and getattr(event, 'metrics'):
                        run_metrics_text = _format_run_metrics(event.metrics)
                        run_metrics_dict = _extract_metrics_dict(event.metrics)
                        if run_metrics_dict:
                            logger.info(f"Token usage metrics: {run_metrics_dict}")

                    if hasattr(event, 'messages') and getattr(event, 'messages'):
                        message_trace_text = _format_message_trace(event.messages)

            # Handle response objects (non-event format)
            elif hasattr(event, 'content'):
                content = str(event.content)
                msg.content = content
                content_buffer.append(content)

        # Finalize message
        if not msg.content and content_buffer:
            msg.content = ''.join(content_buffer)
        await msg.update()
        logger.info("Query completed successfully")

        if message_trace_text:
            trace_step = cl.Step(
                name="🧾 Model Message Trace",
                type="run",
                parent_id=msg.id
            )
            trace_step.input = "Messages exchanged with the model"
            await trace_step.send()
            trace_step.output = message_trace_text
            await trace_step.update()

        if run_metrics_text:
            metrics_step = cl.Step(
                name="📊 Token Usage",
                type="run",
                parent_id=msg.id
            )
            metrics_step.input = "Aggregated token metrics"
            await metrics_step.send()
            metrics_step.output = run_metrics_text
            await metrics_step.update()

    except Exception as e:
        logger.error(f"Error processing message: {str(e)}")
        await cl.Message(
            content=f"❌ **Error:** {str(e)}\n\n"
                    "The agent encountered an error. Please try rephrasing your question."
        ).send()


if __name__ == "__main__":
    # This will be handled by: chainlit run app/main.py
    pass
