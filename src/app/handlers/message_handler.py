"""Message processing and response handling for the research agent."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, AsyncIterator
from dataclasses import dataclass

import chainlit as cl
from agno.media import Image

from core.knowledge_ingestion import IngestionResult
# Removed circular imports - simplified exception handling
from typing import Optional

class SearchError(Exception):
    """Search operation error."""
    pass

@dataclass
class ErrorContext:
    """Simple error context without circular dependency."""
    component: str = ""
    operation: str = ""
    input_parameters: Optional[dict] = None
from utils.logger import get_enhanced_logger, operation_context
from app.state.agent_state import get_agent_state_manager
from app.state.session_state import get_session_state_manager


class MessageProcessor:
    """Handles message processing and response formatting."""

    def __init__(self):
        self.logger = get_enhanced_logger("message_processor")
        self.state_manager = get_agent_state_manager()
        self.session_manager = get_session_state_manager()

        # Command keywords for knowledge base operations
        self.command_keywords = (
            "remember",
            "remember this",
            "add to kb",
            "add this to kb",
            "add to knowledge base",
            "store in kb",
            "save to kb",
            "save in kb",
        )
        self.url_pattern = re.compile(r"https?://\S+", re.IGNORECASE)

        # Tool calls tracking for nested display
        self.tool_calls_step = None
        self.total_tool_calls = 0
        self.active_tool_steps = {}
        self.total_tool_calls = 0  # Track total number of tool calls started
    
    async def process_message(self, message: cl.Message) -> None:
        """Process incoming message and generate response."""
        try:
            # Get or create session
            session_id = await self._get_session_id(message)
            user_id = await self._get_user_id(message)
            
            # Check for deep research mode marker
            content = message.content or ""
            deep_research_mode = False
            
            if content.startswith('[DEEP_RESEARCH]'):
                deep_research_mode = True
                content = content[len('[DEEP_RESEARCH]'):].strip()
                # Update message content
                message.content = content
            
            # Store deep research mode in session for agent access
            cl.user_session.set("deep_research_mode", deep_research_mode)
            
            # Add message to session
            self.session_manager.add_message(
                session_id=session_id,
                content=content,
                role="user",
                metadata={
                    "author": getattr(message, "author", None),
                    "deep_research_mode": deep_research_mode
                }
            )
            
            # Process any file uploads
            await self._process_uploaded_files(message, session_id, user_id)
            
            # Handle knowledge base commands
            if await self._handle_knowledge_command(message):
                return
            
            # Process main message
            agent = self.state_manager.agent
            if not agent:
                await cl.Message(content="❌ Agent not initialized. Please restart the chat.").send()
                return
            
            await self._process_main_message(message, agent, session_id, user_id)
            
        except Exception as error:
            self.logger.error("Failed to process message", error=str(error), exc_info=True)
            await cl.Message(
                content=f"❌ **Error:** {str(error)}\n\n"
                        "The agent encountered an error. Please try rephrasing your question."
            ).send()
    
    async def _get_session_id(self, message: cl.Message) -> str:
        """Extract or generate session ID."""
        chainlit_session = getattr(cl.context, "session", None)
        thread_id = getattr(chainlit_session, "thread_id", None)
        session_id = thread_id or cl.user_session.get("id")

        if session_id:
            existing_session = self.session_manager.get_session(str(session_id))
            if existing_session is not None:
                cl.user_session.set("id", existing_session.session_id)
                return str(existing_session.session_id)

        # Either no session id was available or it wasn't tracked yet locally.
        user_id = await self._get_user_id(message)
        session_meta = self.session_manager.create_session(
            user_id=user_id,
            thread_id=thread_id,
            session_id=str(session_id) if session_id else None,
        )
        cl.user_session.set("id", session_meta.session_id)
        return str(session_meta.session_id)
    
    async def _get_user_id(self, message: cl.Message) -> str:
        """Extract user ID from Chainlit session."""
        chainlit_user = cl.user_session.get("user")
        if chainlit_user is not None:
            user_id = getattr(chainlit_user, "id", None) or getattr(
                chainlit_user, "identifier", None
            )
            if user_id:
                return str(user_id)
        
        return str(getattr(message, "author", "") or "anonymous")
    
    async def _process_uploaded_files(
        self,
        message: cl.Message,
        session_id: str,
        user_id: str
    ) -> None:
        """Process file uploads in the message."""
        if not getattr(message, "elements", None):
            return

        # Image MIME types that should be sent to vision model instead of knowledge base
        IMAGE_MIME_TYPES = {"image/png", "image/jpeg", "image/jpg", "image/gif"}

        try:
            from core.knowledge_ingestion import get_ingestion_service
            ingestion_service = get_ingestion_service()

            results = []
            images_processed = []

            for element in message.elements:
                file_path = getattr(element, "path", None)
                if not file_path:
                    continue

                filename = getattr(element, "name", None) or Path(file_path).name
                mime_type = getattr(element, "mime", None)

                # Check if this is an image file
                is_image = mime_type in IMAGE_MIME_TYPES or any(
                    filename.lower().endswith(ext) for ext in ['.png', '.jpg', '.jpeg', '.gif']
                )

                if is_image:
                    # Store image for conversation context (not in knowledge base)
                    self.session_manager.add_conversation_image(session_id, file_path, mime_type or "image/png")
                    images_processed.append(filename)
                    self.logger.info("Added image to conversation", file_name=filename, session_id=session_id)
                else:
                    # Track the upload in session state
                    self.session_manager.add_uploaded_file(session_id, filename)

                    try:
                        self.logger.info("Processing uploaded file", file_name=filename, session_id=session_id)
                        result = await ingestion_service.ingest_path(
                            Path(file_path),
                            original_name=filename,
                            mime_type=mime_type,
                            user_id=user_id,
                            session_id=session_id,
                        )
                        self.logger.info("Ingestion result", file_name=filename, success=result.success, result_message=result.message)
                    except Exception as file_error:
                        self.logger.error(f"Failed to ingest individual file {filename}", error=str(file_error), exc_info=True)
                        result = IngestionResult(
                            source=filename,
                            success=False,
                            message=f"Ingestion failed: {str(file_error)}"
                        )
                    results.append((element, result))

            # Send feedback about processed images
            if images_processed:
                image_list = ", ".join(images_processed)
                await cl.Message(
                    content=f"📷 **Image(s) received:** {image_list}\n\n"
                ).send()

            # Send feedback about processed documents
            if results:
                await self._send_file_ingestion_results(results)

                # Refresh agent's knowledge snapshot if any files were successfully ingested
                if any(result.success for _, result in results):
                    agent = self.state_manager.agent
                    if agent and hasattr(agent, 'refresh_knowledge_snapshot'):
                        agent.refresh_knowledge_snapshot()
                        self.logger.info("Refreshed agent knowledge snapshot after file ingestion")

        except Exception as error:
            self.logger.error("Unexpected error in file processing loop", error=str(error), exc_info=True)
            await cl.Message(
                content="⚠️ **Critical error:** File processing failed unexpectedly. Please restart the chat."
            ).send()
    
    async def _send_file_ingestion_results(self, results: List[tuple]) -> None:
        """Send file ingestion results to user."""
        lines = []
        for element, result in results:
            status = "✅" if result.success else "⚠️"
            display_name = getattr(element, "name", None) or element.path.name
            lines.append(f"{status} `{display_name}` — {result.message}")
        
        await cl.Message(content="\n".join(lines)).send()
    
    async def _handle_knowledge_command(self, message: cl.Message) -> bool:
        """Handle explicit knowledge base commands."""
        text = (message.content or "").strip()
        if not text:
            return False
        
        lower_text = text.lower()
        if not any(keyword in lower_text for keyword in self.command_keywords):
            return False
        
        match = self.url_pattern.search(text)
        if not match:
            return False
        
        try:
            raw_url = match.group(0).rstrip(").,")
            description = text[match.end():].strip(" -:\n\t")
            
            from core.knowledge_ingestion import get_ingestion_service
            ingestion_service = get_ingestion_service()
            
            result = await ingestion_service.ingest_url(
                raw_url,
                description=description or None,
                user_id=str(getattr(message, "author", "")),
            )
            
            status = "✅" if result.success else "⚠️"
            await cl.Message(content=f"{status} {raw_url} — {result.message}").send()
            
            # Refresh agent's knowledge snapshot if URL was successfully ingested
            if result.success:
                agent = self.state_manager.agent
                if agent and hasattr(agent, 'refresh_knowledge_snapshot'):
                    agent.refresh_knowledge_snapshot()
                    self.logger.info("Refreshed agent knowledge snapshot after URL ingestion")
            
            return True
            
        except Exception as error:
            self.logger.error("Failed to handle knowledge command", error=str(error))
            await cl.Message(
                content=f"⚠️ **Error:** Could not process knowledge base command. {str(error)}"
            ).send()
            return True
    
    async def _process_main_message(
        self,
        message: cl.Message,
        agent: Any,
        session_id: str,
        user_id: str
    ) -> None:
        """Process the main message with the research agent."""
        # Create main response message with thinking placeholder
        msg = cl.Message(content="🤔 Thinking...")
        await msg.send()

        # Initialize tool calls tracking for nested display
        self.tool_calls_step = None
        self.total_tool_calls = 0
        self.active_tool_steps = {}

        # Set up response tracking
        tool_steps = {}
        content_buffer = []
        message_trace_text = ""
        run_metrics_text = ""
        run_metrics_dict: Dict[str, Any] = {}

        # Track if we've received the first content chunk
        self.first_content_received = False
        self.placeholder_message = msg

        # Extract metadata
        metadata = self._extract_chainlit_metadata(message)
        
        # Add deep research mode to metadata
        deep_research_mode = cl.user_session.get("deep_research_mode", False)
        metadata["deep_research_mode"] = deep_research_mode

        # Get conversation images if any and convert to Image objects
        conversation_images = self.session_manager.get_conversation_images(session_id)
        image_objects = None
        if conversation_images:
            image_objects = []
            for image_path in conversation_images.keys():
                try:
                    with open(image_path, "rb") as img_file:
                        image_bytes = img_file.read()
                    image_objects.append(Image(content=image_bytes))
                    self.logger.debug("Loaded image for agent", image_path=image_path)
                except Exception as img_error:
                    self.logger.error("Failed to load image", image_path=image_path, error=str(img_error))

        # Stream response from agent
        with operation_context("message_processor", "agent_query", session_id=session_id, user_id=user_id):
            async for event in agent.arun_with_fallback(
                query=message.content,
                stream=True,
                stream_intermediate_steps=True,
                session_id=session_id,
                user_id=user_id,
                metadata=metadata,
                images=image_objects,
            ):
                # Debug: log the event type and structure
                event_type_name = type(event).__name__
                has_event_attr = hasattr(event, 'event')
                self.logger.debug(f"Received event: type={event_type_name}, has_event_attr={has_event_attr}, has_member_responses={hasattr(event, 'member_responses')}")
                
                await self._process_agent_event(
                    event, msg, tool_steps, content_buffer,
                    message_trace_text, run_metrics_text, run_metrics_dict
                )

        # Finalize response
        await self._finalize_response(
            msg, content_buffer, message_trace_text, run_metrics_text, run_metrics_dict, agent
        )

        # Clear conversation images after processing (they're only for this turn)
        if image_objects:
            self.session_manager.clear_conversation_images(session_id)
            self.logger.info("Cleared conversation images after processing", session_id=session_id)

        # Update session metrics
        await self._update_session_metrics(session_id, run_metrics_dict)
    
    def _extract_chainlit_metadata(self, message: cl.Message) -> Dict[str, Any]:
        """Extract metadata from Chainlit message."""
        metadata: Dict[str, Any] = {}
        
        chainlit_session = getattr(cl.context, "session", None)
        thread_id = getattr(chainlit_session, "thread_id", None)
        chainlit_session_id = getattr(chainlit_session, "id", None)
        
        if thread_id:
            metadata["chainlit_thread_id"] = thread_id
        if chainlit_session_id:
            metadata["chainlit_session_id"] = chainlit_session_id
        if getattr(message, "id", None):
            metadata["chainlit_message_id"] = message.id
        if getattr(message, "created_at", None):
            metadata["chainlit_message_created_at"] = message.created_at
        if getattr(message, "channel", None):
            metadata["chainlit_channel"] = message.channel
        
        return metadata
    
    async def _process_agent_event(
        self,
        event: Any,
        msg: cl.Message,
        tool_steps: Dict[str, Any],
        content_buffer: List[str],
        message_trace_text: str,
        run_metrics_text: str,
        run_metrics_dict: Dict[str, Any]
    ) -> None:
        """Process individual agent events."""
        # Handle TeamRunOutput or RunOutput directly (final response objects)
        event_class_name = type(event).__name__
        if event_class_name in ("TeamRunOutput", "RunOutput"):
            self.logger.debug(f"Processing final {event_class_name} object directly")
            if hasattr(event, 'content') and event.content:
                msg.content = event.content
                content_buffer.append(str(event.content))
            if hasattr(event, 'metrics') and event.metrics:
                run_metrics_dict.update(self._extract_metrics_dict(event.metrics))
                # Aggregate team member metrics if this is a TeamRunOutput
                if event_class_name == "TeamRunOutput":
                    run_metrics_dict = self._aggregate_team_metrics(run_metrics_dict, event)
            return
       
        # Handle different event types
        if hasattr(event, 'event'):
            event_type = getattr(event, 'event', "") or ""
            normalized_event = event_type[4:] if event_type.startswith("Team") else event_type
            self.logger.debug("Processing agent event", event_type=event_type, normalized_event=normalized_event)
            
            # Debug: log event object type and key attributes
            self.logger.debug(
                f"Event object type: {type(event).__name__}, "
                f"has member_responses: {hasattr(event, 'member_responses')}, "
                f"has run_output: {hasattr(event, 'run_output')}"
            )
            
            if normalized_event == "ToolCallStarted":
                await self._handle_tool_started(event, tool_steps)
            elif normalized_event == "ToolCallCompleted":
                await self._handle_tool_completed(event, tool_steps)
            elif normalized_event in {"RunContent", "RunIntermediateContent"}:
                await self._handle_content_chunk(event, msg, content_buffer)
            elif normalized_event in {"RunCompleted", "RunContentCompleted"}:
                await self._handle_run_completed(event, msg, content_buffer, run_metrics_dict)
        elif hasattr(event, 'content'):
            # Handle direct content
            content = str(event.content)
            msg.content = content
            content_buffer.append(content)
    
    async def _handle_tool_started(self, event: Any, tool_steps: Dict[str, Any]) -> None:
        """Handle tool call started event."""
        try:
            tool_obj = getattr(event, 'tool', None)
            tool_name = getattr(tool_obj, 'tool_name', None) or "search"
            tool_call_id = getattr(event, 'tool_call_id', None) or getattr(tool_obj, 'tool_call_id', None)

            # Update thinking placeholder to working state when tools start
            if not self.first_content_received:
                self.placeholder_message.content = "🔧 Working..."
                await self.placeholder_message.update()
                self.first_content_received = True

            # Create tool calls container step if not exists
            if self.tool_calls_step is None:
                self.tool_calls_step = cl.Step(
                    name="🔧 Tool Calls",
                    type="tool",
                    parent_id=getattr(cl.context, "message_id", None)
                )
                self.tool_calls_step.input = "Agent is using tools to gather information..."
                await self.tool_calls_step.send()

            # Create individual tool step nested under tool calls
            step = cl.Step(
                name=f"🔍 {tool_name}",
                type="tool",
                parent_id=self.tool_calls_step.id
            )
            step.input = "Searching..."

            # Extract query from tool args
            try:
                args = self._extract_tool_args(event)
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
                else:
                    step.input = "Searching..."
            except:
                step.input = "Searching..."

            await step.send()

            # Increment total tool calls counter
            self.total_tool_calls += 1

            if tool_call_id:
                tool_steps[tool_call_id] = step
                self.active_tool_steps[tool_call_id] = step
            else:
                tool_steps["__last__"] = step
                self.active_tool_steps["__last__"] = step
                self.logger.warning("ToolCallStarted event missing tool_call_id; using fallback mapping")

        except Exception as error:
            self.logger.error("Failed to handle tool started event", error=str(error))
    
    async def _handle_tool_completed(self, event: Any, tool_steps: Dict[str, Any]) -> None:
        """Handle tool call completed event."""
        try:
            tool_call_id = getattr(event, 'tool_call_id', None)
            if not tool_call_id:
                tool_obj = getattr(event, 'tool', None)
                tool_call_id = getattr(tool_obj, 'tool_call_id', None)

            step = tool_steps.get(tool_call_id) if tool_call_id else tool_steps.get("__last__")
            if not step:
                return

            result = self._extract_tool_result(event)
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

            await step.update()

            # Clean up
            if tool_call_id and tool_call_id in tool_steps:
                del tool_steps[tool_call_id]
                if tool_call_id in self.active_tool_steps:
                    del self.active_tool_steps[tool_call_id]
            elif "__last__" in tool_steps:
                del tool_steps["__last__"]
                if "__last__" in self.active_tool_steps:
                    del self.active_tool_steps["__last__"]

            # Update tool calls container if all tools completed
            if self.tool_calls_step and not self.active_tool_steps:
                # Use total_tool_calls counter instead of accessing non-existent .steps attribute
                completed_count = self.total_tool_calls if self.total_tool_calls > 0 else len(tool_steps)
                self.tool_calls_step.output = f"Completed {completed_count} tool call{'s' if completed_count != 1 else ''}"
                await self.tool_calls_step.update()
                # Reset counter and container for next message
                self.total_tool_calls = 0
                self.tool_calls_step = None

        except Exception as error:
            self.logger.error("Failed to handle tool completed event", error=str(error))
    
    async def _handle_content_chunk(self, event: Any, msg: cl.Message, content_buffer: List[str]) -> None:
        """Handle content chunk event."""
        try:
            content_chunk = getattr(event, 'content', '')
            if content_chunk:
                # Clear thinking placeholder on first content chunk
                if not self.first_content_received:
                    self.placeholder_message.content = ""
                    await self.placeholder_message.update()
                    self.first_content_received = True

                content_buffer.append(content_chunk)
                await msg.stream_token(content_chunk)
        except Exception as error:
            self.logger.error("Failed to handle content chunk", error=str(error))
    
    async def _handle_run_completed(
        self,
        event: Any,
        msg: cl.Message,
        content_buffer: List[str],
        run_metrics_dict: Dict[str, Any]
    ) -> None:
        """Handle run completed event."""
        try:
            if content_buffer:
                msg.content = ''.join(content_buffer)
            elif hasattr(event, 'content') and event.content:
                msg.content = event.content
            
            if hasattr(event, 'metrics') and getattr(event, 'metrics'):
                run_metrics_dict.update(self._extract_metrics_dict(event.metrics))
                
                # Debug: log event attributes
                event_attrs = [attr for attr in dir(event) if not attr.startswith('_')]
                self.logger.debug(f"RunCompleted event attributes: {event_attrs}")
                self.logger.debug(f"Event has member_responses: {hasattr(event, 'member_responses')}")
                if hasattr(event, 'member_responses'):
                    self.logger.debug(f"Member responses: {event.member_responses}")
                
                # Aggregate team member metrics if this is a team run
                run_metrics_dict = self._aggregate_team_metrics(run_metrics_dict, event)
            
            if hasattr(event, 'messages') and getattr(event, 'messages'):
                message_trace_text = self._format_message_trace(event.messages)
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
            
        except Exception as error:
            self.logger.error("Failed to handle run completed event", error=str(error))
    
    def _extract_tool_args(self, event_obj: Any) -> Dict[str, Any]:
        """Extract tool arguments from event object."""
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
            if candidate and isinstance(candidate, dict):
                return candidate
        return {}
    
    def _extract_tool_result(self, event_obj: Any) -> Any:
        """Extract tool result from event object."""
        result_candidates = []
        if hasattr(event_obj, "tool"):
            tool_obj = getattr(event_obj, "tool")
            for attr in ("result", "tool_result", "output", "response"):
                if hasattr(tool_obj, attr):
                    result_candidates.append(getattr(tool_obj, attr))
        for attr in ("result", "tool_result", "tool_output", "output"):
            if hasattr(event_obj, attr):
                result_candidates.append(getattr(event_obj, attr))
        
        for candidate in result_candidates:
            if candidate:
                return candidate
        return None
    
    def _extract_metrics_dict(self, metrics_obj: Any) -> Dict[str, Any]:
        """Extract metrics from metrics object."""
        try:
            if hasattr(metrics_obj, "to_dict"):
                return metrics_obj.to_dict()
            elif isinstance(metrics_obj, dict):
                return dict(metrics_obj)
        except Exception:
            pass
        return {}
    
    def _aggregate_team_metrics(self, metrics_dict: Dict[str, Any], event: Any) -> Dict[str, Any]:
        """Aggregate metrics from team and team members.
        
        When using Agno teams, we need to sum up token usage from all members
        to get the complete picture. The cache_read_tokens comes from the team's
        cached responses, while input/output/total tokens should be summed across
        all members.
       
        Args:
            metrics_dict: Current metrics dictionary
            event: Event object that may contain member_responses
        
        Returns:
            Updated metrics dictionary with aggregated team member tokens
        """
        try:
            self.logger.debug(f"_aggregate_team_metrics called with event type: {type(event).__name__}")
            
            # Check if this is a team run with member responses
            if not hasattr(event, 'member_responses'):
                self.logger.debug("Event has no member_responses attribute")
                return metrics_dict
            
            member_responses = event.member_responses
            if not member_responses:
                self.logger.debug("member_responses is empty")
                return metrics_dict
            
            self.logger.info(f"Found {len(member_responses)} member responses to aggregate")

            # Start with existing metrics
            aggregated = dict(metrics_dict)

            # Track number of members for multi-agent visibility
            aggregated['num_members'] = len(member_responses)
            
            # Sum tokens across all member responses
            total_input_tokens = aggregated.get("input_tokens", 0)
            total_output_tokens = aggregated.get("output_tokens", 0)
            total_tokens = aggregated.get("total_tokens", 0)
            
            self.logger.debug(f"Starting with team metrics - input: {total_input_tokens}, output: {total_output_tokens}")
            
            # Iterate through member responses and sum their metrics
            for idx, member_response in enumerate(member_responses):
                self.logger.debug(f"Processing member {idx}: type={type(member_response).__name__}, has_metrics={hasattr(member_response, 'metrics')}")
                
                if hasattr(member_response, 'metrics') and member_response.metrics:
                    member_metrics = self._extract_metrics_dict(member_response.metrics)
                    member_input = member_metrics.get("input_tokens", 0)
                    member_output = member_metrics.get("output_tokens", 0)
                    total_input_tokens += member_input
                    total_output_tokens += member_output
                    total_tokens += member_metrics.get("total_tokens", 0)
                    self.logger.debug(f"Member {idx} metrics added - input: {member_input}, output: {member_output}")
                
                if hasattr(member_response, 'messages') and member_response.messages:
                    # Also check message-level metrics in member responses
                    for msg_idx, message in enumerate(member_response.messages):
                        if hasattr(message, 'metrics') and message.metrics:
                            msg_metrics = self._extract_metrics_dict(message.metrics)
                            msg_input = msg_metrics.get("input_tokens", 0)
                            msg_output = msg_metrics.get("output_tokens", 0)
                            total_input_tokens += msg_input
                            total_output_tokens += msg_output
                            total_tokens += msg_metrics.get("total_tokens", 0)
                            self.logger.debug(f"Message {msg_idx} metrics added - input: {msg_input}, output: {msg_output}")
            
            # Update aggregated metrics with summed values
            aggregated["input_tokens"] = total_input_tokens
            aggregated["output_tokens"] = total_output_tokens
            aggregated["total_tokens"] = total_tokens
            
            self.logger.info(
                f"Aggregated team metrics - input: {total_input_tokens}, output: {total_output_tokens}, total: {total_tokens}"
            )
            
            return aggregated
            
        except Exception as error:
            self.logger.warning(f"Failed to aggregate team metrics: {error}", exc_info=True)
            return metrics_dict
    
    def _format_message_trace(self, messages: List[Any]) -> str:
        """Format message trace for display."""
        if not messages:
            return ""
        
        lines = []
        for offset, message_obj in enumerate(messages):
            role = getattr(message_obj, "role", "unknown").capitalize()
            content = getattr(message_obj, "content", "")
            if content:
                lines.append(f"{offset + 1}. **{role}:** {content[:200]}...")
        
        return "\n".join(lines)
    
    async def _finalize_response(
        self,
        msg: cl.Message,
        content_buffer: List[str],
        message_trace_text: str,
        run_metrics_text: str,
        run_metrics_dict: Dict[str, Any],
        agent: Any
    ) -> None:
        """Finalize the response message."""
        if not msg.content and content_buffer:
            msg.content = ''.join(content_buffer)
        await msg.update()

        # Add comprehensive stats section at the end
        await self._send_stats_section(msg, run_metrics_dict, agent)
    
    async def _update_session_metrics(self, session_id: str, run_metrics_dict: Dict[str, Any]) -> None:
        """Update session performance metrics."""
        try:
            total_tokens = run_metrics_dict.get("total_tokens", 0)
            duration = run_metrics_dict.get("duration", 0.0)
            successful = bool(run_metrics_dict)
            
            self.session_manager.update_session_metrics(
                session_id=session_id,
                successful=successful,
                tokens_used=total_tokens,
                response_time=duration
            )
        except Exception as error:
            self.logger.error("Failed to update session metrics", error=str(error))
    
    async def _send_stats_section(self, msg: cl.Message, run_metrics_dict: Dict[str, Any], agent: Any) -> None:
        """Send stats section at the end showing token usage, metrics, and model used."""
        try:
            self.logger.info("Sending stats section...")

            # Get model information from the agent
            model_name = "Unknown"
            provider_display = "Unknown"

            if hasattr(agent, 'model_manager'):
                model_manager = agent.model_manager
                model_name = model_manager.get_current_model()
                provider = model_manager.provider
                if provider == "openrouter":
                    provider_display = "OpenRouter"
                elif provider == "gemini":
                    provider_display = "Gemini"
                elif provider == "openai":
                    provider_display = "OpenAI"
                else:
                    provider_display = provider.capitalize()

            # Prepare props for custom element
            stats_props = {
                "modelName": model_name,
                "provider": provider_display,
            }

            # Add metrics if available
            if run_metrics_dict:
                input_tokens = run_metrics_dict.get("input_tokens", 0)
                output_tokens = run_metrics_dict.get("output_tokens", 0)
                total_tokens = run_metrics_dict.get("total_tokens", 0)
                duration = run_metrics_dict.get("duration", 0.0)

                if input_tokens > 0:
                    stats_props["inputTokens"] = input_tokens
                if output_tokens > 0:
                    stats_props["outputTokens"] = output_tokens
                if total_tokens > 0:
                    stats_props["totalTokens"] = total_tokens
                if duration > 0:
                    stats_props["duration"] = duration

                # Add other metrics
                other_metrics = {k: v for k, v in run_metrics_dict.items()
                               if k not in ["input_tokens", "output_tokens", "total_tokens", "duration"]}
                if other_metrics:
                    stats_props["additionalMetrics"] = other_metrics

            # Create step for stats
            stats_step = cl.Step(
                name="📊 Stats",
                type="run",
                parent_id=msg.id
            )
            stats_step.input = "Performance metrics and model information"
            await stats_step.send()

            # Create custom element and attach directly to step
            stats_element = cl.CustomElement(name="StatsElement", props=stats_props)
            stats_step.elements = [stats_element]

            # Update the step with element and output
            stats_step.output = "Performance metrics visualization"
            await stats_step.update()

            self.logger.info("Stats section sent successfully")

        except Exception as error:
            self.logger.error("Failed to send stats section", error=str(error))
            # Don't fail the whole process if stats section fails


# Global message processor instance
_message_processor: Optional[MessageProcessor] = None


def get_message_processor() -> MessageProcessor:
    """Get the global message processor instance."""
    global _message_processor
    if _message_processor is None:
        _message_processor = MessageProcessor()
    return _message_processor


async def process_chainlit_message(message: cl.Message) -> None:
    """Process a Chainlit message through the message processor."""
    processor = get_message_processor()
    await processor.process_message(message)
