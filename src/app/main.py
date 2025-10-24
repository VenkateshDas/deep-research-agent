"""Chainlit application main entry point."""
import chainlit as cl
import re
import sys
from pathlib import Path

# Add src directory to Python path
src_path = Path(__file__).parent.parent
sys.path.insert(0, str(src_path))

from agent import ResearchAgent
from app.config import config
from utils.logger import setup_logger
import logging
from core import IngestionResult, get_ingestion_service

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
        
    except Exception as e:
        logger.error(f"Error processing message: {str(e)}")
        await cl.Message(
            content=f"❌ **Error:** {str(e)}\n\n"
                    "The agent encountered an error. Please try rephrasing your question."
        ).send()


if __name__ == "__main__":
    # This will be handled by: chainlit run app/main.py
    pass
