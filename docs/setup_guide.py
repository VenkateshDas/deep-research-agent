
# Create a complete file listing guide
file_guide = """
DEEP RESEARCH AGENT v2.1 - COMPLETE FILE LISTING
================================================

ALL FILES PROVIDED (15 files total)
-----------------------------------

ROOT CONFIGURATION FILES (7 files):
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
1.  pyproject.toml           - UV project configuration with dependencies
2.  requirements.txt          - Backward compatible pip requirements
3.  .env.example             - Environment variables template
4.  .python-version          - Python version (3.12)
5.  .gitignore               - Git ignore patterns
6.  docker-compose.yml       - SearXNG Docker setup
7.  README.md                - Complete documentation

SEARXNG CONFIGURATION (1 file):
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
8.  searxng-settings.yml     - SearXNG configuration
    → Save as: searxng/settings.yml

UTILS MODULE (2 files):
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
9.  utils__init__.py         - Utils module init
    → Save as: utils/__init__.py

10. utils-logger.py          - Logging configuration
    → Save as: utils/logger.py

TOOLS MODULE (2 files):
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
11. tools__init__.py         - Tools module init
    → Save as: tools/__init__.py

12. tools-search_tool.py     - Unified search tool (350 lines)
    → Save as: tools/search_tool.py

AGENT MODULE (3 files):
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
13. agent__init__.py         - Agent module init
    → Save as: agent/__init__.py

14. agent-model_manager.py   - Multi-model fallback manager
    → Save as: agent/model_manager.py

15. agent-research_agent.py  - Main research agent
    → Save as: agent/research_agent.py

APP MODULE (3 files):
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
16. app__init__.py           - App module init
    → Save as: app/__init__.py

17. app-config.py            - Configuration management
    → Save as: app/config.py

18. app-main.py              - Chainlit application
    → Save as: app/main.py


DIRECTORY STRUCTURE TO CREATE
==============================

deep-research-agent/
├── pyproject.toml
├── requirements.txt
├── .env.example
├── .python-version
├── .gitignore
├── docker-compose.yml
├── README.md
├── app/
│   ├── __init__.py
│   ├── config.py
│   └── main.py
├── agent/
│   ├── __init__.py
│   ├── model_manager.py
│   └── research_agent.py
├── tools/
│   ├── __init__.py
│   └── search_tool.py
├── utils/
│   ├── __init__.py
│   └── logger.py
└── searxng/
    └── settings.yml


SETUP INSTRUCTIONS
==================

Step 1: Create Project Structure
─────────────────────────────────
mkdir -p deep-research-agent/{app,agent,tools,utils,searxng,logs}
cd deep-research-agent


Step 2: Create All Files
─────────────────────────
# Root files (download from artifacts)
- pyproject.toml
- requirements.txt
- .env.example
- .python-version
- .gitignore
- docker-compose.yml
- README.md

# Module files (rename as indicated above)
- utils__init__.py → utils/__init__.py
- utils-logger.py → utils/logger.py
- tools__init__.py → tools/__init__.py
- tools-search_tool.py → tools/search_tool.py
- agent__init__.py → agent/__init__.py
- agent-model_manager.py → agent/model_manager.py
- agent-research_agent.py → agent/research_agent.py
- app__init__.py → app/__init__.py
- app-config.py → app/config.py
- app-main.py → app/main.py
- searxng-settings.yml → searxng/settings.yml


Step 3: Install UV
──────────────────
# macOS/Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# Windows
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"


Step 4: Install Dependencies
─────────────────────────────
uv sync
uv run playwright install chromium


Step 5: Setup SearXNG
──────────────────────
# Generate secret key
openssl rand -hex 32

# Edit searxng/settings.yml
# Replace REPLACE_WITH_GENERATED_KEY with your key

# Start SearXNG
docker-compose up -d


Step 6: Configure Environment
──────────────────────────────
cp .env.example .env
# Edit .env and add OPENROUTER_API_KEY


Step 7: Run the Agent
──────────────────────
uv run chainlit run app/main.py -w
# Visit http://localhost:8000


FILE NAMING CONVENTION
======================

Downloaded files have special characters in names:
- Double underscore (__) = forward slash (/)
  Example: utils__init__.py → utils/__init__.py

- Single dash (-) = forward slash (/)
  Example: utils-logger.py → utils/logger.py

This is because artifact filenames can't contain slashes.


VERIFICATION CHECKLIST
======================

□ All 18 files downloaded
□ Directory structure created
□ Files renamed and placed correctly
□ UV installed
□ Dependencies installed (uv sync)
□ Playwright installed (uv run playwright install chromium)
□ SearXNG secret key generated
□ searxng/settings.yml configured
□ docker-compose up -d executed
□ .env file created and configured
□ OPENROUTER_API_KEY added to .env


EXPECTED FILE SIZES
===================

pyproject.toml:           ~1.2 KB
requirements.txt:         ~250 bytes
.env.example:            ~400 bytes
.python-version:         ~4 bytes
.gitignore:              ~350 bytes
docker-compose.yml:      ~650 bytes
README.md:               ~12 KB
searxng/settings.yml:    ~1.1 KB
utils/__init__.py:       ~80 bytes
utils/logger.py:         ~1.8 KB
tools/__init__.py:       ~80 bytes
tools/search_tool.py:    ~12 KB
agent/__init__.py:       ~120 bytes
agent/model_manager.py:  ~2.5 KB
agent/research_agent.py: ~5.5 KB
app/__init__.py:         ~50 bytes
app/config.py:           ~1.2 KB
app/main.py:             ~4.5 KB


QUICK TEST
==========

After setup, test each component:

1. Test imports:
   uv run python -c "from tools import SearchTool; print('✓ OK')"

2. Test SearXNG:
   curl "http://localhost:8080/search?q=test&format=json"

3. Test agent:
   uv run chainlit run app/main.py
   # Visit http://localhost:8000
   # Ask: "What is Agno?"


COMMON ISSUES
=============

Issue: File not found errors
Solution: Check file names match exactly (case-sensitive)

Issue: Import errors
Solution: Ensure __init__.py files are in each module directory

Issue: UV not found
Solution: Add to PATH: export PATH="$HOME/.cargo/bin:$PATH"

Issue: SearXNG not responding
Solution: Check Docker logs: docker-compose logs searxng


WHAT EACH FILE DOES
====================

pyproject.toml           - Defines project metadata and dependencies for UV
requirements.txt         - Pip-compatible dependency list (backup)
.env.example            - Template for environment variables
.python-version         - Specifies Python version for UV
.gitignore              - Files to exclude from git
docker-compose.yml      - Defines SearXNG and Redis containers
README.md               - Complete project documentation
searxng/settings.yml    - Configures SearXNG search engine
utils/__init__.py       - Exports logger setup function
utils/logger.py         - Configures logging to console and file
tools/__init__.py       - Exports SearchTool class
tools/search_tool.py    - Unified search pipeline (search+scrape+rank)
agent/__init__.py       - Exports agent classes
agent/model_manager.py  - Manages OpenRouter model fallback
agent/research_agent.py - Main agent logic with Agno framework
app/__init__.py         - App module marker
app/config.py           - Loads and validates configuration
app/main.py             - Chainlit UI and agent integration


DEPENDENCIES INSTALLED BY UV SYNC
==================================

Core:
- agno>=0.3.0              (Agent framework)
- chainlit>=1.3.0          (Chat UI)
- openai>=1.0.0            (OpenAI client for OpenRouter)

Web Search & Scraping:
- requests>=2.31.0         (HTTP library)
- httpx>=0.25.0            (Async HTTP)
- playwright>=1.40.0       (Browser automation)
- beautifulsoup4>=4.12.0   (HTML parsing)
- markitdown[all]>=0.1.3   (HTML to Markdown)
- lxml>=5.0.0              (XML/HTML parser)

Utilities:
- python-dotenv>=1.0.0     (Environment variables)
- pydantic>=2.5.0          (Data validation)
- aiohttp>=3.9.0           (Async HTTP)


READY TO GO!
============

Once all files are in place and setup is complete:

1. Start SearXNG: docker-compose up -d
2. Run agent: uv run chainlit run app/main.py -w
3. Open browser: http://localhost:8000
4. Start researching! 🚀


SUPPORT
=======

If you encounter issues:
1. Check logs: logs/research_agent.log
2. Enable debug: ENABLE_DEBUG_LOGGING=true in .env
3. Test components individually
4. Check all files are in correct locations
5. Verify all dependencies installed

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
ALL 18 FILES HAVE BEEN PROVIDED IN ARTIFACTS ABOVE
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

print(file_guide)
