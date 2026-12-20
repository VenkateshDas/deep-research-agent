"""Refactored Chainlit application main entry point with modular architecture."""

import asyncio
import json
import chainlit as cl
from chainlit.input_widget import Select, Switch
import sys
from pathlib import Path

# Add src directory to Python path
src_path = Path(__file__).parent.parent
sys.path.insert(0, str(src_path))

# Register Chainlit data layer before other imports (side effects only)
import core.data_layer  # noqa: F401
import core.auth  # noqa: F401

# Initialize enhanced logging first
from utils.logger import setup_logger, get_enhanced_logger
from app.config import get_config
from app.lifecycle.agent_lifecycle import get_agent_lifecycle_manager
from app.handlers.message_handler import process_chainlit_message
from app.handlers.mcp_handler import on_mcp_connect, on_mcp_disconnect
from core.exceptions import handle_error
from app.state.session_state import get_session_state_manager

# Configure logger
config = get_config()
logger = setup_logger(
    "chainlit_app",
    level=config.log_level.value
)

# Global state
initialized = False


@cl.set_starters
async def set_starters():
    """Define starter suggestions for users."""
    return [
        cl.Starter(
            label="Quantum error correction overview",
            message="Summarize the latest research on quantum error correction with sources.",
        ),
        cl.Starter(
            label="Rust vs Go for web services",
            message="Compare Rust vs Go for high-performance web services. Include benchmarks and sources.",
        ),
        cl.Starter(
            label="Top LLM eval frameworks (2025)",
            message="What are the top 5 LLM evaluation frameworks in 2025? Provide pros/cons and links.",
        ),
    ]


@cl.on_chat_start
async def on_chat_start():
    """Initialize agent when chat starts."""
    global initialized
    
    try:
        # Setup lifecycle manager and agent
        lifecycle_manager = get_agent_lifecycle_manager()
        session_manager = get_session_state_manager()
        
        # Initialize agent
        agent = await lifecycle_manager.initialize_agent()
        initialized = True
        
        # Setup MCP manager if enabled
        config = get_config()
        if config.enable_mcp:
            await lifecycle_manager._setup_mcp_manager(agent, "anonymous")
            logger.info("MCP manager setup completed during chat start")
        
        # Set up user session state
        cl.user_session.set("agent", agent)
        cl.user_session.set("initialized", True)
        
        # Send chat settings for model selection and search tool toggle
        try:
            settings_agent = cl.user_session.get("agent")
            if settings_agent and hasattr(settings_agent, 'model_manager'):
                models = settings_agent.model_manager.all_models
                # Initialize search tool enabled setting (default: True)
                search_tool_enabled = cl.user_session.get("search_tool_enabled", True)
                cl.user_session.set("search_tool_enabled", search_tool_enabled)
                
                model_settings = await cl.ChatSettings(
                    [
                        Select(
                            id="Model",
                            label="Select Model",
                            values=models,
                            initial_index=0,
                        ),
                        Switch(
                            id="search_tool_enabled",
                            label="Enable Search Tool",
                            initial=search_tool_enabled,
                        ),
                    ]
                ).send()
        except Exception as settings_error:
            logger.warning("Failed to send chat settings", error=str(settings_error))
        
        logger.info("Chat started successfully", initialized=initialized)
        
    except Exception as error:
        logger.error("Failed to initialize chat", error=str(error), exc_info=True)
        await cl.Message(
            content=f"❌ **Error initializing agent:** {str(error)}\n\n"
                    "Please check your configuration and try again."
        ).send()


@cl.on_chat_resume
async def on_chat_resume(thread):
    """Resume a previous chat conversation."""
    try:
        logger.info("Resuming chat thread", thread_id=thread.get('id', 'unknown'))

        # Check if thread has existing messages
        steps = thread.get("steps", [])
        has_existing_messages = len(steps) > 0

        # Setup lifecycle manager
        lifecycle_manager = get_agent_lifecycle_manager()
        session_manager = get_session_state_manager()

        # Create or resume session
        thread_name = thread.get("name", "conversation")
        session_meta = session_manager.create_session(
            user_id=thread.get("userId", "anonymous"),
            thread_id=thread.get("id"),
            metadata={"thread_name": thread_name}
        )

        # Initialize agent
        agent = await lifecycle_manager.initialize_agent()

        # Setup MCP manager if enabled
        config = get_config()
        if config.enable_mcp:
            await lifecycle_manager._setup_mcp_manager(agent, thread.get("userId", "anonymous"))
            logger.info("MCP manager setup completed during chat resume")

        # Only send welcome back message if thread has no existing messages
        if not has_existing_messages:
            await cl.Message(
                content=f"**Welcome back!** Resuming your conversation: *{thread_name}*"
            ).send()

        # Set up session state
        cl.user_session.set("agent", agent)
        cl.user_session.set("session_id", session_meta.session_id)
        
        # Initialize search tool enabled setting if not already set (default: True)
        search_tool_enabled = cl.user_session.get("search_tool_enabled", True)
        cl.user_session.set("search_tool_enabled", search_tool_enabled)

        logger.info("Chat resumed successfully", session_id=session_meta.session_id, has_existing_messages=has_existing_messages)

    except Exception as error:
        logger.error("Failed to resume chat", error=str(error), exc_info=True)
        await cl.Message(
            content=f"❌ **Error resuming chat:** {str(error)}\n\n"
                    "Starting a new conversation instead."
        ).send()


@cl.on_mcp_connect
async def mcp_connect_handler(connection, session):
    """Handle MCP connections."""
    try:
        logger.info("MCP connection attempt received", connection_type=type(connection).__name__)
        
        # Ensure MCP manager is initialized before handling connection
        from app.lifecycle.agent_lifecycle import get_agent_lifecycle_manager
        from app.state.agent_state import get_agent_state_manager
        
        state_manager = get_agent_state_manager()
        if not state_manager.mcp_manager:
            lifecycle_manager = get_agent_lifecycle_manager()
            agent = state_manager.agent
            if agent:
                logger.info("Initializing MCP manager before connection")
                await lifecycle_manager._setup_mcp_manager(agent, "anonymous")
        
        await on_mcp_connect(connection, session)
        logger.info("MCP connection handled successfully")
    except asyncio.CancelledError:
        # Chainlit's internal code may have cancelled - this is expected
        # Don't re-raise - allow graceful degradation
        logger.warning("MCP connection handler was cancelled - agent will continue without MCP tools")
        # Don't re-raise - let the system continue gracefully
        return
    except Exception as error:
        # Check if it's a JSON parsing error from Chainlit's internal code
        error_str = str(error)
        error_type = type(error).__name__
        
        # Handle JSON parsing errors (likely from MCP server returning error response)
        if "not valid JSON" in error_str or "JSONDecodeError" in error_str or "Unexpected token" in error_str:
            logger.warning(
                "MCP connection failed due to JSON parsing error (MCP server may have returned error response) - continuing without MCP tools",
                error=error_str,
                error_type=error_type
            )
            # Don't re-raise - allow graceful degradation
            return
        
        # Handle other errors gracefully
        logger.error("Failed to handle MCP connection", error=str(error), error_type=error_type, exc_info=True)
        # Don't re-raise - let Chainlit handle the error display, but don't crash the app
        return


@cl.on_mcp_disconnect
async def mcp_disconnect_handler(name, session):
    """Handle MCP disconnections."""
    try:
        logger.info("MCP disconnection received", mcp_name=name)
        await on_mcp_disconnect(name, session)
        logger.info("MCP disconnection handled successfully", mcp_name=name)
    except Exception as error:
        logger.error("Failed to handle MCP disconnection", mcp_name=name, error=str(error), exc_info=True)


@cl.on_message
async def message_handler(message):
    """Handle incoming messages."""
    try:
        # Process the message through the modular message handler
        await process_chainlit_message(message)
        
    except Exception as error:
        logger.error("Failed to handle message", error=str(error), exc_info=True)
        
        # Send user-friendly error message
        await cl.Message(
            content=f"❌ **Error processing message:** {str(error)}\n\n"
                    "The agent encountered an unexpected error. Please try rephrasing your question."
        ).send()


# Health check endpoint
@cl.on_settings_update
async def on_settings_update(settings):
    """Handle settings updates."""
    try:
        logger.debug("Settings updated", settings=settings)

        agent = cl.user_session.get("agent")
        if not agent or not hasattr(agent, 'model_manager'):
            logger.warning("No agent found in session for settings update")
            return

        # Handle search tool toggle
        search_tool_enabled = settings.get("search_tool_enabled", True)
        current_setting = cl.user_session.get("search_tool_enabled", True)
        
        if search_tool_enabled != current_setting:
            cl.user_session.set("search_tool_enabled", search_tool_enabled)
            logger.info(f"Search tool setting changed: {current_setting} -> {search_tool_enabled}")
            
            # Recreate agent to apply the new tool configuration
            is_processing = getattr(agent, '_is_processing_message', False)
            if is_processing:
                agent._pending_tool_update = True
                logger.info("Tool update deferred - currently processing message")
            else:
                # Safe to recreate agent immediately - use _rebuild_runners() for proper team handling
                agent._rebuild_runners()
                logger.info(f"Agent recreated with search tool {'enabled' if search_tool_enabled else 'disabled'}")

        # Handle model selection
        selected_model = settings.get("Model")
        if selected_model:
            model_manager = agent.model_manager
            all_models = model_manager.all_models

            if selected_model in all_models:
                index = all_models.index(selected_model)
                model_manager.current_model_index = index

                # Check if agent is currently processing a message
                is_processing = getattr(agent, '_is_processing_message', False)
                if is_processing:
                    # Defer agent recreation until current message processing completes
                    agent._pending_model_update = True
                    logger.info(f"Model update deferred - currently processing message. New model: {selected_model} (index: {index})")
                else:
                    # Safe to recreate agent immediately - use _rebuild_runners() for proper team handling
                    agent._rebuild_runners()
                    logger.info(f"Model updated to: {selected_model} (index: {index})")
            else:
                logger.warning(f"Invalid model selected: {selected_model}. Available: {all_models}")

    except Exception as error:
        logger.error("Failed to handle settings update", error=str(error), exc_info=True)


# Error handlers - commented out due to ChainLit version compatibility
# @cl.on_error and @cl.on_session_timeout don't exist in current ChainLit version
# Error handling is now done in the message handler above
#
# @cl.on_error
# async def error_handler(error):
#     """Handle application errors."""
#     logger.error("Application error occurred", error=str(error), exc_info=True)
#
#     try:
#         await cl.Message(
#             content=f"❌ **Application Error:** {str(error)}\n\n"
#                     "An unexpected error occurred. Please refresh the page and try again."
#         ).send()
#     except:
#         pass  # Can't do much if message sending fails
#
#
# @cl.on_session_timeout
# async def on_session_timeout():
#     """Handle session timeout."""
#     try:
#         logger.info("Session timed out")
#         await cl.Message(
#             content="🔄 **Session Timeout**\n\n"
#                     "Your session has timed out. Please refresh the page to continue."
#         ).send()
#     except Exception as error:
#         logger.error("Failed to handle session timeout", error=str(error))


if __name__ == "__main__":
    # This will be handled by: chainlit run app/main.py
    pass
