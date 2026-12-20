"""
Generic Todo System Toolkit - Chainlit Adaptation

NO-OP planning tool that empowers agents with autonomous task planning
and execution capabilities, inspired by Claude Code's todo list.

Key Principles:
- Agent autonomy: Agent decides what to plan, not the system
- Universality: Works for research, coding, planning, any domain
- Explicit state management: Complete list replacement pattern
- Human-readable progress: Transparent tracking via Chainlit UI
"""

import json
from datetime import datetime
from enum import Enum
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field
from agno.tools import Toolkit
from utils.logger import setup_logger

logger = setup_logger("todo_toolkit")


# ============================================
# DATA MODELS
# ============================================

class TodoStatus(str, Enum):
    """Todo item status - Generic across all tasks"""
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"


class TodoPriority(str, Enum):
    """Priority levels - Generic"""
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class TodoItem(BaseModel):
    """Generic todo item - No domain-specific fields"""
    id: str = Field(..., description="Unique identifier")
    content: str = Field(..., description="What needs to be done")
    status: TodoStatus = Field(default=TodoStatus.PENDING)
    priority: TodoPriority = Field(default=TodoPriority.MEDIUM)
    notes: str = Field(default="", description="Additional context or results")

    def to_display(self) -> str:
        """Display format"""
        status_emoji = {
            TodoStatus.PENDING: "⏸️",
            TodoStatus.IN_PROGRESS: "▶️",
            TodoStatus.COMPLETED: "✅"
        }
        return f"{status_emoji[self.status]} [{self.id}] {self.content}"


class TodoList(BaseModel):
    """Generic todo list - Works for any agent task"""
    todos: List[TodoItem] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=datetime.now)
    updated_at: datetime = Field(default_factory=datetime.now)

    def get_progress(self) -> Dict[str, Any]:
        """Calculate progress"""
        total = len(self.todos)
        completed = sum(1 for t in self.todos if t.status == TodoStatus.COMPLETED)
        in_progress = sum(1 for t in self.todos if t.status == TodoStatus.IN_PROGRESS)

        return {
            "total": total,
            "completed": completed,
            "in_progress": in_progress,
            "pending": total - completed - in_progress,
            "completion_pct": int((completed / total * 100)) if total > 0 else 0
        }

    def to_markdown(self) -> str:
        """Convert to markdown format for Chainlit display"""
        if not self.todos:
            return "_No todos yet_"

        lines = ["### 📋 Todo List\n"]

        progress = self.get_progress()
        lines.append(f"**Progress:** {progress['completed']}/{progress['total']} completed ({progress['completion_pct']}%)\n")

        # Group by status
        pending = [t for t in self.todos if t.status == TodoStatus.PENDING]
        in_progress = [t for t in self.todos if t.status == TodoStatus.IN_PROGRESS]
        completed = [t for t in self.todos if t.status == TodoStatus.COMPLETED]

        if in_progress:
            lines.append("#### ▶️ In Progress")
            for todo in in_progress:
                lines.append(f"- **[{todo.id}]** {todo.content} `{todo.priority.value}`")
                if todo.notes:
                    lines.append(f"  - _{todo.notes}_")
            lines.append("")

        if pending:
            lines.append("#### ⏸️ Pending")
            for todo in pending:
                lines.append(f"- **[{todo.id}]** {todo.content} `{todo.priority.value}`")
            lines.append("")

        if completed:
            lines.append("#### ✅ Completed")
            for todo in completed:
                lines.append(f"- ~~**[{todo.id}]** {todo.content}~~ `{todo.priority.value}`")
                if todo.notes:
                    lines.append(f"  - _{todo.notes}_")
            lines.append("")

        return "\n".join(lines)


# ============================================
# TOOLKIT
# ============================================

class TodoToolkit(Toolkit):
    """
    Generic Todo List Toolkit - Like Claude Code

    NO-OP: Agent decides what to track and how to use it.
    No domain-specific logic. Works for research, coding, planning, anything.

    Philosophy:
    - Provides mechanism (tools), not policy (what to plan)
    - Agent has full autonomy over planning and execution
    - Complete list replacement for explicit state management
    - Transparent progress tracking for human oversight
    """

    def __init__(self, **kwargs):
        """
        Initialize the todo toolkit.

        Args:
            enable_ui_updates: Whether to send UI updates to Chainlit (default: True)
        """
        self.current_todos_json: Optional[str] = None

        super().__init__(
            name="todo_toolkit",
            tools=[
                self.todo_read,
                self.todo_write,
            ],
            **kwargs
        )

        logger.info("Initialized TodoToolkit")

    def todo_read(self) -> str:
        """
        Read current todo list.

        Returns:
            JSON string with current todos and progress

        Example response:
            {
                "todos": [
                    {
                        "id": "1",
                        "content": "Search for recent breakthroughs",
                        "status": "completed",
                        "priority": "high",
                        "notes": "Found 5 key sources"
                    }
                ],
                "progress": {
                    "total": 3,
                    "completed": 1,
                    "in_progress": 1,
                    "pending": 1,
                    "completion_pct": 33
                },
                "message": "1/3 tasks completed (33%)"
            }
        """
        if not self.current_todos_json:
            return json.dumps({
                "todos": [],
                "message": "No todos yet. Use todo_write to create your task list."
            }, indent=2)

        try:
            todo_list = TodoList.model_validate_json(self.current_todos_json)
            progress = todo_list.get_progress()

            return json.dumps({
                "todos": [todo.model_dump() for todo in todo_list.todos],
                "progress": progress,
                "message": f"{progress['completed']}/{progress['total']} tasks completed ({progress['completion_pct']}%)"
            }, indent=2, default=str)

        except Exception as e:
            logger.error("Failed to read todos", error=str(e))
            return json.dumps({"error": str(e)}, indent=2)

    def todo_write(self, todos: Optional[List[Dict[str, Any]]] = None) -> str:
        """
        Write/update complete todo list.

        IMPORTANT: Always provide the COMPLETE list, not incremental updates.
        The entire list replaces the previous one.

        Args:
            todos: Complete list of todo items with keys:
                - id: Unique identifier (string)
                - content: What needs to be done (string)
                - status: pending | in_progress | completed
                - priority: critical | high | medium | low (optional, defaults to medium)
                - notes: Additional context or results (optional, defaults to empty)

        Returns:
            JSON string with success status and progress

        Example:
            todos=[
                {
                    "id": "1",
                    "content": "Research quantum computing basics",
                    "status": "completed",
                    "priority": "high",
                    "notes": "Found 5 sources on quantum computing"
                },
                {
                    "id": "2",
                    "content": "Find key industry players",
                    "status": "in_progress",
                    "priority": "high"
                },
                {
                    "id": "3",
                    "content": "Analyze challenges",
                    "status": "pending",
                    "priority": "medium"
                }
            ]
        """
        try:
            if not todos:
                return json.dumps({
                    "success": False,
                    "error": "todo_write requires a 'todos' array with at least one item.",
                    "hint": "Pass the COMPLETE list, e.g. todo_write(todos=[{\"id\": \"1\", \"content\": \"...\"}])"
                }, indent=2)

            # Load existing todos (if any) so we can reuse fields such as content when omitted
            existing_lookup: Dict[str, TodoItem] = {}
            if self.current_todos_json:
                try:
                    existing_list = TodoList.model_validate_json(self.current_todos_json)
                    existing_lookup = {todo.id: todo for todo in existing_list.todos}
                except Exception:
                    logger.warning("Failed to parse existing todos while updating", exc_info=True)

            # Parse todos
            todo_items: List[TodoItem] = []
            for idx, raw_todo in enumerate(todos, start=1):
                todo_dict = raw_todo or {}
                todo_id = str(todo_dict.get("id") or todo_dict.get("task_id") or idx)

                content = (
                    todo_dict.get("content")
                    or todo_dict.get("task")
                    or todo_dict.get("description")
                )
                if not content and todo_id in existing_lookup:
                    content = existing_lookup[todo_id].content

                if not content:
                    raise ValueError(
                        f"Todo '{todo_id}' is missing 'content'. Include content or reference an existing id with content."
                    )

                status_value = todo_dict.get("status")
                if status_value is None and todo_id in existing_lookup:
                    status_value = existing_lookup[todo_id].status.value
                status_value = status_value or "pending"

                priority_value = todo_dict.get("priority")
                if priority_value is None and todo_id in existing_lookup:
                    priority_value = existing_lookup[todo_id].priority.value
                priority_value = priority_value or "medium"

                notes_value = todo_dict.get("notes")
                if notes_value is None and todo_id in existing_lookup:
                    notes_value = existing_lookup[todo_id].notes
                notes_value = notes_value or ""

                todo_item = TodoItem(
                    id=todo_id,
                    content=content,
                    status=TodoStatus(status_value),
                    priority=TodoPriority(priority_value),
                    notes=notes_value,
                )
                todo_items.append(todo_item)

            # Update list
            todo_list = TodoList(todos=todo_items, updated_at=datetime.now())
            self.current_todos_json = todo_list.model_dump_json()

            # Return structured result to agent
            progress = todo_list.get_progress()
            logger.info(
                "Updated todo list",
                total=progress['total'],
                completed=progress['completed'],
                in_progress=progress['in_progress']
            )

            return json.dumps({
                "success": True,
                "todos_count": len(todo_items),
                "progress": progress,
                "message": "Todo list updated successfully"
            }, indent=2)

        except Exception as e:
            logger.error("Failed to update todos", error=str(e), exc_info=True)
            return json.dumps({"success": False, "error": str(e)}, indent=2)
