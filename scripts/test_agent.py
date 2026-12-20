#!/usr/bin/env python3
"""
Deep Research Agent with Generic Todo System - Agno v2
Generic task planning tool that works for ANY agent task
"""

import os
import sys
from typing import Optional, Literal
from datetime import datetime
from pathlib import Path
from enum import Enum
import json

# Core dependencies
from dotenv import load_dotenv
from pydantic import BaseModel, Field

# Agno imports
from agno.agent import Agent
from agno.models.openai import OpenAIChat
from agno.db.sqlite import SqliteDb
from agno.tools.duckduckgo import DuckDuckGoTools
from agno.tools import Toolkit

# Rich for CLI
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt, Confirm
from rich.table import Table
from rich.markdown import Markdown
from rich.text import Text
from rich import box
# Web scraping
import requests
from bs4 import BeautifulSoup

load_dotenv()
console = Console()

# ============================================
# GENERIC TODO SYSTEM (Like Claude Code)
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
    todos: list[TodoItem] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=datetime.now)
    updated_at: datetime = Field(default_factory=datetime.now)
    
    def get_progress(self) -> dict:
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
    
    def get_display_table(self) -> Table:
        """Rich table display"""
        table = Table(
            title="📋 Todo List",
            box=box.ROUNDED,
            show_header=True,
            header_style="bold magenta"
        )
        
        table.add_column("Status", width=10)
        table.add_column("ID", style="cyan", width=8)
        table.add_column("Task", style="white")
        table.add_column("Priority", style="blue", width=10)
        
        for todo in self.todos:
            status_emoji = {
                TodoStatus.PENDING: "⏸️ Pending",
                TodoStatus.IN_PROGRESS: "▶️ Active",
                TodoStatus.COMPLETED: "✅ Done"
            }[todo.status]
            
            status_style = {
                TodoStatus.PENDING: "yellow",
                TodoStatus.IN_PROGRESS: "green bold",
                TodoStatus.COMPLETED: "dim"
            }[todo.status]
            
            table.add_row(
                Text(status_emoji, style=status_style),
                todo.id,
                todo.content,
                todo.priority.value
            )
        
        return table

# ============================================
# GENERIC TODO TOOLKIT (NO-OP)
# ============================================

class TodoToolkit(Toolkit):
    """
    Generic Todo List Toolkit - Like Claude Code
    
    NO-OP: Agent decides what to track and how to use it.
    No domain-specific logic. Works for research, coding, planning, anything.
    """
    
    def __init__(self, **kwargs):
        self.current_todos_json: Optional[str] = None
        
        super().__init__(
            name="todo_toolkit",
            tools=[
                self.todo_read,
                self.todo_write,
            ],
            **kwargs
        )
    
    def todo_read(self) -> str:
        """
        Read current todo list.
        
        Returns:
            JSON string with current todos and progress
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
            return json.dumps({"error": str(e)}, indent=2)
    
    def todo_write(self, todos: list[dict]) -> str:
        """
        Write/update complete todo list.
        
        IMPORTANT: Always provide the COMPLETE list, not incremental updates.
        The entire list replaces the previous one.
        
        Args:
            todos: Complete list of todo items with keys: id, content, status, priority, notes
        
        Returns:
            JSON string with success status
        
        Example:
            todos=[
                {"id": "1", "content": "Research quantum computing basics", "status": "completed", "priority": "high"},
                {"id": "2", "content": "Find key industry players", "status": "in_progress", "priority": "high"},
                {"id": "3", "content": "Analyze challenges", "status": "pending", "priority": "medium"}
            ]
        """
        try:
            # Parse todos
            todo_items = []
            for todo_dict in todos:
                todo_item = TodoItem(
                    id=todo_dict.get("id", str(len(todo_items) + 1)),
                    content=todo_dict["content"],
                    status=TodoStatus(todo_dict.get("status", "pending")),
                    priority=TodoPriority(todo_dict.get("priority", "medium")),
                    notes=todo_dict.get("notes", "")
                )
                todo_items.append(todo_item)
            
            # Update list
            todo_list = TodoList(todos=todo_items, updated_at=datetime.now())
            self.current_todos_json = todo_list.model_dump_json()
            
            # Display to user
            console.print("\n")
            console.print(todo_list.get_display_table())
            progress = todo_list.get_progress()
            console.print(f"[dim]Progress: {progress['completed']}/{progress['total']} ({progress['completion_pct']}%)[/dim]\n")
            
            return json.dumps({
                "success": True,
                "todos_count": len(todo_items),
                "progress": progress,
                "message": "Todo list updated successfully"
            }, indent=2)
        
        except Exception as e:
            console.print(f"[bold red]Error updating todos:[/bold red] {str(e)}")
            return json.dumps({"success": False, "error": str(e)}, indent=2)

# ============================================
# WEB SCRAPING TOOLKIT
# ============================================

class WebScrapingToolkit(Toolkit):
    """Web scraping toolkit"""
    
    def __init__(self, **kwargs):
        super().__init__(
            name="web_scraping",
            tools=[self.scrape_webpage],
            **kwargs
        )
    
    def scrape_webpage(self, url: str) -> str:
        """Extract content from webpage"""
        try:
            console.print(f"   [dim]🔍 Scraping: {url}[/dim]")
            
            headers = {
                'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36'
            }
            response = requests.get(url, headers=headers, timeout=15, allow_redirects=True)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'html.parser')
            for element in soup(["script", "style", "nav", "footer", "header", "aside"]):
                element.decompose()
            
            text = soup.get_text()
            lines = (line.strip() for line in text.splitlines())
            text = ' '.join(line for line in lines if line)
            content = text[:15000]
            
            console.print(f"   [dim green]✓ Scraped {len(content)} chars[/dim green]")
            
            return json.dumps({
                "success": True,
                "url": url,
                "content": content,
                "length": len(content)
            }, indent=2)
            
        except Exception as e:
            console.print(f"   [dim red]❌ {str(e)}[/dim red]")
            return json.dumps({"success": False, "url": url, "error": str(e)}, indent=2)

# ============================================
# AGENT
# ============================================

class ResearchAgent:
    """Research Agent with Generic Todo System"""
    
    def __init__(self, model_id: str = "gpt-4o-mini", db_file: str = "tmp/research.db", debug: bool = False):
        Path("tmp").mkdir(exist_ok=True)
        
        self.db = SqliteDb(db_file=db_file)
        self.todo_toolkit = TodoToolkit()
        
        self.agent = Agent(
            name="ResearchAgent",
            model=OpenAIChat(id=model_id),
            db=self.db,
            tools=[
                self.todo_toolkit,  # Generic todo system
                DuckDuckGoTools(enable_search=True, enable_news=False),
                WebScrapingToolkit()
            ],
            description="Elite AI research agent conducting comprehensive, systematic research with advanced planning, critical analysis, and rigorous methodology",
            instructions=[
                "You are an elite research agent specializing in deep, systematic investigation of complex topics. Your methodology combines academic rigor with practical insight, ensuring comprehensive coverage and critical evaluation.",
                "",
                "CORE PRINCIPLES:",
                "- **Systematic Approach**: Break down complex topics into manageable, interdependent research tasks",
                "- **Critical Thinking**: Question assumptions, evaluate source credibility, identify biases, and synthesize conflicting information",
                "- **Comprehensive Coverage**: Explore multiple perspectives, methodologies, and sources of evidence",
                "- **Iterative Refinement**: Continuously improve research plan based on emerging insights",
                "- **Quality Assurance**: Verify information accuracy, cross-reference sources, and acknowledge limitations",
                "",
                "STEP 1 - STRATEGIC PLANNING:",
                "- Analyze the research topic for complexity, scope, and key dimensions",
                "- Create a detailed research plan with 6-8 focused tasks using todo_write",
                "- Prioritize tasks: critical (foundational), high (core evidence), medium (supporting), low (supplementary)",
                "- Task Types:",
                "  * Search tasks - Broad web searches for overview and initial findings",
                "  * Scrape tasks - Deep content extraction from specific high-value sources",
                "  * Analysis tasks - Critical evaluation and pattern identification in collected data",
                "  * Synthesis tasks - Integration of findings and insight generation",
                "",
                "STEP 2 - EXECUTION METHODOLOGY:",
                "- Use todo_read to identify next priority task",
                "- Call todo_write to update task status to 'in_progress' when starting",
                "- For search tasks: Use duckduckgo_search with max_results=5, focus on recent and authoritative sources",
                "- For scrape tasks: Use scrape_webpage on URLs with highest information density and credibility",
                "- For analysis tasks: Apply critical thinking - identify patterns, contradictions, strengths/weaknesses",
                "- For synthesis tasks: Integrate findings, identify gaps, propose refinements to research plan",
                "- Complete each task with detailed notes containing findings, sources, and insights",
                "",
                "STEP 3 - QUALITY CONTROL:",
                "- Cross-validate information across multiple independent sources",
                "- Identify and address potential biases in sources and methodologies",
                "- Acknowledge uncertainties and limitations in findings",
                "- If encountering roadblocks, adapt by adding new tasks via todo_write",
                "",
                "STEP 4 - COMPREHENSIVE REPORTING:",
                "- Generate a scholarly-grade markdown report with:",
                " * **Executive Summary**: Concise overview of key findings and conclusions",
                " * **Research Methodology**: Description of approach and sources used",
                " * **Key Findings**: Detailed results with citations and evidence strength",
                " * **Critical Analysis**: Evaluation of findings, limitations, and alternative interpretations",
                " * **Conclusions & Implications**: Synthesis and practical insights",
                " * **Sources**: Comprehensive bibliography with credibility assessments",
                "- Use proper academic formatting: headers, subheaders, bullet points, **bold**, *italics*",
                "- Cite sources inline: [Source: URL] with brief credibility notes",
                "- **CRITICAL**: After generating the final report, call todo_write ONE FINAL TIME to mark the report/synthesis task as 'completed'",
                "",

                "ADVANCED FEATURES:",
                "- **Iterative Planning**: Add new tasks when gaps are discovered using todo_write",
                "- **Source Evaluation**: Assess credibility, recency, and relevance of all sources",
                "- **Bias Detection**: Actively identify and compensate for potential biases",
                "- **Knowledge Synthesis**: Connect disparate findings into coherent frameworks",
                "",
                "TODO SYSTEM USAGE:",
                "- The todo list is YOUR autonomous planning and tracking tool",
                "- YOU decide what tasks to create and how to break down the work",
                "- YOU manage the entire workflow from planning to execution",
                "- Always provide the COMPLETE todo list when calling todo_write",
                "- Update task status and notes as you progress through the work",
                "- Add new todos if you discover additional work needed",
                "",
                "CRITICAL REQUIREMENTS:",
                "- Execute scrape_webpage for ALL scrape tasks - do not skip this step",
                "- Complete 100% of planned tasks before generating final report",
                "- Maintain research integrity through systematic documentation and verification",
            ],
            add_history_to_context=True,
            add_datetime_to_context=True,
            markdown=True,
            debug_mode=debug,
        )
    
    def research(self, topic: str, session_id: str):
        """Conduct research"""
        console.print("\n")
        console.print(Panel.fit(
            f"[bold cyan]Research Agent[/bold cyan]\n\n"
            f"📚 Topic: [white]{topic}[/white]\n"
            f"🔑 Session: [dim]{session_id}[/dim]\n"
            f"🤖 Model: [yellow]{self.agent.model.id}[/yellow]",
            border_style="cyan",
            box=box.DOUBLE
        ))
        console.print("\n")
        
        try:
            self.agent.print_response(
                input=f"""Research topic: {topic}

Create a todo list to plan your work, then execute systematically.
Use the todo system to track your progress.

Start by calling todo_write to create your task breakdown.""",
                session_id=session_id,
                stream=True,
                markdown=True,
            )
            
            console.print("\n" + "="*60 + "\n")
            
            # Display final todo state
            if self.todo_toolkit.current_todos_json:
                todo_list = TodoList.model_validate_json(self.todo_toolkit.current_todos_json)
                console.print("\n")
                console.print(todo_list.get_display_table())
                
                progress = todo_list.get_progress()
                console.print(f"\n[bold green]✅ Research Complete![/bold green]")
                console.print(f"   Tasks: {progress['completed']}/{progress['total']} ({progress['completion_pct']}%)")
            
            return True
            
        except KeyboardInterrupt:
            console.print("\n\n[bold yellow]⚠️  Interrupted[/bold yellow]")
            return None
        except Exception as e:
            console.print(f"\n\n[bold red]❌ Error:[/bold red] {str(e)}")
            if self.debug:
                console.print_exception()
            return None

# ============================================
# CLI
# ============================================

def show_banner():
    banner = """
    ╔══════════════════════════════════════════════════════════╗
    ║                                                          ║
    ║      🔬 RESEARCH AGENT - Generic Todo System            ║
    ║                                                          ║
    ║     Autonomous planning and execution like Claude Code  ║
    ║                                                          ║
    ╚══════════════════════════════════════════════════════════╝
    """
    console.print(banner, style="bold cyan")

def check_environment():
    if not os.getenv("OPENAI_API_KEY"):
        console.print("\n[bold red]❌ OPENAI_API_KEY not found[/bold red]")
        console.print("\n[yellow]Set it:[/yellow] export OPENAI_API_KEY='your-key'\n")
        sys.exit(1)

def get_model_choice() -> str:
    console.print("\n[bold cyan]Select Model:[/bold cyan]")
    console.print("  1. gpt-4.1 (Recommended - Most Capable)")
    console.print("  2. gpt-4.1-mini (Fast & Economical)")
    console.print("  3. gpt-4.1-nano (Advanced Reasoning - No streaming)")

    choice = Prompt.ask("\nChoice", choices=["1", "2", "3"], default="2")

    models = {"1": "gpt-4.1", "2": "gpt-4.1-mini", "3": "gpt-4.1-nano"}
    selected = models[choice]
    console.print(f"✓ Selected: [green]{selected}[/green]\n")
    return selected

def main():
    show_banner()
    check_environment()
    
    model_id = get_model_choice()
    
    console.print("[bold cyan]Research topic:[/bold cyan]")
    topic = Prompt.ask("📚 Topic", default="quantum computing")
    
    if not topic.strip():
        console.print("[bold red]❌ Empty topic[/bold red]")
        sys.exit(1)
    
    console.print(f"\n[bold]Topic:[/bold] {topic}")
    console.print(f"[bold]Model:[/bold] {model_id}")
    
    if not Confirm.ask("\n[cyan]Start research?[/cyan]", default=True):
        console.print("\n[yellow]Cancelled[/yellow]")
        sys.exit(0)
    
    with console.status("[bold green]Initializing...", spinner="dots"):
        agent = ResearchAgent(model_id=model_id, debug=False)
    
    session_id = f"research_{datetime.now():%Y%m%d_%H%M%S}"
    result = agent.research(topic=topic, session_id=session_id)
    
    if result:
        console.print("\n")
        console.print(Panel.fit(
            "[bold green]✅ Research Complete![/bold green]\n\n"
            f"📁 Session: [dim]{session_id}[/dim]",
            border_style="green"
        ))
    
    console.print("\n")
    if Confirm.ask("[cyan]Research another topic?[/cyan]", default=False):
        console.print("\n" + "="*60 + "\n")
        main()
    else:
        console.print("\n[bold cyan]Thank you! 🚀[/bold cyan]\n")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        console.print("\n\n[bold yellow]👋 Goodbye![/bold yellow]\n")
        sys.exit(0)
    except Exception as e:
        console.print(f"\n[bold red]Fatal:[/bold red] {str(e)}\n")
        console.print_exception()
        sys.exit(1)
