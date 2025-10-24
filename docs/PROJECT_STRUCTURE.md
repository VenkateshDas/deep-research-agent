# Project Structure

This document describes the organized structure of the Deep Research Agent project.

## Directory Layout

```
agent-exp/
├── .env.example              # Environment variables template
├── .gitignore               # Git ignore patterns
├── .python-version          # Python version specification
├── README.md                # Main project documentation
├── docker-compose.yml       # Docker configuration for SearXNG
├── pyproject.toml           # Project metadata and dependencies
├── requirements.txt         # Pip requirements (backup)
│
├── config/                  # Configuration files
│   └── searxng-settings.yml # SearXNG search engine configuration
│
├── docs/                    # Documentation
│   ├── PROJECT_STRUCTURE.md # This file
│   └── setup_guide.py       # Setup instructions and file listing
│
├── src/                     # Source code
│   ├── __init__.py         # Package marker
│   │
│   ├── agent/              # Agent modules
│   │   ├── __init__.py    # Agent package exports
│   │   ├── model_manager.py   # Multi-model fallback manager
│   │   └── research_agent.py  # Main research agent logic
│   │
│   ├── app/                # Application layer
│   │   ├── __init__.py    # App package marker
│   │   ├── config.py      # Configuration management
│   │   └── main.py        # Chainlit UI entry point
│   │
│   ├── tools/              # Custom tools
│   │   ├── __init__.py    # Tools package exports
│   │   └── search_tool.py # Unified search pipeline
│   │
│   └── utils/              # Utility modules
│       ├── __init__.py    # Utils package exports
│       └── logger.py      # Logging configuration
│
└── tests/                   # Test files (to be populated)
```

## Module Organization

### src/agent/
Contains the core agent logic:
- **model_manager.py**: Manages OpenRouter models with automatic fallback
- **research_agent.py**: Main research agent using Agno framework (updated for Agno v0.3+ streaming API with `stream_events`; see the latest Agno Agent docs on streaming for details)

### src/app/
Application layer with configuration and UI:
- **config.py**: Environment configuration and validation
- **main.py**: Chainlit application entry point

### src/tools/
Custom tools for the agent:
- **search_tool.py**: Unified search tool combining SearXNG, Playwright, and Markitdown

### src/utils/
Shared utilities:
- **logger.py**: Centralized logging setup

### config/
Configuration files:
- **searxng-settings.yml**: SearXNG search engine configuration

### docs/
Documentation files:
- **PROJECT_STRUCTURE.md**: This file
- **setup_guide.py**: Setup instructions

## Import Structure

The project uses a hybrid import approach:

**In src/app/main.py (entry point):**
```python
# Add src to Python path for chainlit compatibility
import sys
from pathlib import Path
src_path = Path(__file__).parent.parent
sys.path.insert(0, str(src_path))

# Then use module-relative imports
from agent import ResearchAgent
from app.config import config
from utils.logger import setup_logger
```

**In other modules:**
```python
# Use relative imports from src/ directory
from agent.model_manager import ModelManager
from tools import SearchTool
from utils.logger import setup_logger
```

This approach ensures compatibility with chainlit's module loading while maintaining clean imports throughout the codebase.

## Running the Application

Start the application with:
```bash
uv run chainlit run src/app/main.py -w
```

## Development Workflow

1. **Install dependencies**: `uv sync`
2. **Install Playwright**: `uv run playwright install chromium`
3. **Configure environment**: Copy `.env.example` to `.env` and add your API keys
4. **Start SearXNG**: `docker-compose up -d`
5. **Run the app**: `uv run chainlit run src/app/main.py -w`

## Benefits of This Structure

1. **Clear Separation**: Code is organized by responsibility (agent, app, tools, utils)
2. **Scalability**: Easy to add new modules or tools
3. **Testing**: Test directory ready for unit and integration tests
4. **Documentation**: Centralized in docs/ folder
5. **Configuration**: Separate config/ directory for external configurations
6. **Professional**: Follows Python best practices with proper package structure
