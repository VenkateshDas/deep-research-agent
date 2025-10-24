# Deep Research Agent v2.1

Production-ready AI research agent with **uv** package management, unified search pipeline using Agno, SearXNG, Playwright, Markitdown, and Chainlit.

## ⚡ Features

- 🔍 **Unified Search Tool**: Single tool combines search → scrape → rank pipeline
- 🚀 **UV Package Manager**: 10-100x faster than pip
- 🤖 **Multi-Model Fallback**: 5 OpenRouter free models with auto-switching
- 🌐 **Privacy-Focused Search**: Self-hosted SearXNG
- 📄 **Smart Scraping**: Playwright with JavaScript support
- ✨ **LLM-Optimized**: Markitdown for clean Markdown conversion
- 💬 **Interactive UI**: Chainlit with real-time streaming
- 📊 **Tool Visibility**: See all intermediate steps
- 🧠 **Knowledge Base**: Upload documents or remember URLs to build a persistent pgvector store

## 🎯 What's New in v2.1

- ✅ **File & URL Ingestion**: Upload PDF/DOCX/XLSX/TXT/images or `remember <url>` to store content in pgvector
- ✅ **UV Package Manager**: 14x faster installation
- ✅ **pyproject.toml**: Modern Python project configuration
- ✅ **Markitdown Integration**: Superior HTML to Markdown conversion
- ✅ **Unified SearchTool**: Simplified architecture (3 tools → 1 tool)
- ✅ **Better Performance**: Concurrent scraping with semaphore control

## Architecture

```
User Query
    ↓
Chainlit UI
    ↓
Research Agent (Agno)
    ↓
SearchTool (Unified)
    ├─→ 1. Search SearXNG (Get URLs)
    ├─→ 2. Scrape with Playwright (Extract HTML)
    ├─→ 3. Convert with Markitdown (HTML → Markdown)
    └─→ 4. Rank by Relevance (Score & Sort)
    ↓
OpenRouter Free Models (Auto-fallback)
    ├─→ Primary: DeepSeek R1 (reasoning + tools)
    ├─→ Backup: Gemini 2.0 Flash
    └─→ Fallback: Llama 4, Mistral, Claude
    ↓
Comprehensive Report with Citations
```

## 🚀 Quick Start (UV Method - RECOMMENDED)

### 1. Install UV

```bash
# macOS/Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# Windows
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"

# Or with pip
pip install uv
```

### 2. Clone and Setup

```bash
# Clone repository
git clone <your-repo>
cd deep-research-agent

# Create virtual environment and install dependencies (3-4 seconds!)
uv sync

# Install Playwright browsers
uv run playwright install chromium
```

### 3. Start Infrastructure (SearXNG, Redis & pgvector)

```bash
# Generate secret key
openssl rand -hex 32

# Edit searxng/settings.yml and replace REPLACE_WITH_GENERATED_KEY

# Start all infrastructure with Docker
docker-compose up -d

# Verify services are healthy
curl "http://localhost:8080/search?q=test&format=json"
# Optional: confirm Postgres is ready
PGPASSWORD=agent_pass psql -h localhost -U agent_user -d agent_db -c "SELECT version();"
```

### 4. Configure Environment

```bash
# Copy environment template
cp .env.example .env

# Edit .env and add your OpenRouter API key
# Get free API key from: https://openrouter.ai/keys
# Update DATABASE_URL if you changed Postgres credentials or port
```

### 5. Run the Agent

```bash
# Run with uv
uv run chainlit run src/app/main.py -w

# Or activate venv first
source .venv/bin/activate  # Linux/Mac
.venv\Scripts\activate     # Windows
chainlit run src/app/main.py -w

# Open browser to http://localhost:8000
```

## 📚 Knowledge Base (New)

- Drag & drop **PDF, DOCX, XLSX, TXT, or images** into the chat to chunk, embed, and store them automatically.
- Tell the agent to remember online content with commands like:
  - ``remember https://example.com/article``
  - ``add to kb: https://vendor.com/whitepaper.pdf``
- Uploaded and remembered content is indexed in **pgvector**, making it available for RAG-style answers in future conversations.

## 🐍 Alternative Setup (Traditional pip)

If you prefer traditional pip workflow:

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # or venv\Scripts\activate on Windows

# Install dependencies
pip install -r requirements.txt

# Install Playwright
playwright install chromium

# Continue with steps 3-5 above
```

## 📦 Project Structure

```
deep-research-agent/
├── README.md
├── pyproject.toml           # UV project config
├── requirements.txt         # Backward compatibility
├── .env.example            # Environment template
├── .python-version         # Python 3.12
├── config/
│   ├── postgres/
│   │   └── init.sql       # Enables pgvector & schema
│   └── searxng-settings.yml  # SearXNG config
├── docker-compose.yml      # Redis, SearXNG & pgvector services
├── app/
│   ├── __init__.py
│   ├── main.py            # Chainlit application
│   └── config.py          # Configuration
├── agent/
│   ├── __init__.py
│   ├── research_agent.py  # Main agent logic
│   └── model_manager.py   # Multi-model fallback
├── tools/
│   ├── __init__.py
│   └── search_tool.py     # Unified search pipeline
├── utils/
│   ├── __init__.py
│   └── logger.py          # Logging setup
└── searxng/
    └── settings.yml       # SearXNG config
```

## ⚙️ Configuration

### Environment Variables (.env)

```env
# OpenRouter (Required)
OPENROUTER_API_KEY=your_key_here

# SearXNG
SEARXNG_URL=http://localhost:8080

# Agent Settings
MAX_SEARCH_RESULTS=10          # URLs per search
MAX_CONCURRENT_SCRAPES=5       # Parallel scraping
SEARCH_DEPTH=2                 # Research depth levels

# Logging
ENABLE_DEBUG_LOGGING=false
```

### Python Version

Edit `.python-version` to change Python version (3.10+):

```
3.12
```

## 🔧 UV Commands Cheat Sheet

```bash
# Setup & Installation
uv sync                          # Install all dependencies
uv sync --no-dev                 # Skip dev dependencies
uv add package-name              # Add new dependency
uv remove package-name           # Remove dependency

# Running the Agent
uv run chainlit run src/app/main.py  # Start the agent
uv run python script.py          # Run any script
uv run pytest                    # Run tests

# Updates
uv lock --upgrade                # Upgrade all packages
uv lock --upgrade-package pkg    # Upgrade specific package

# Information
uv pip list                      # List installed packages
uv tree                          # Show dependency tree
```

## 🧪 Testing

### Test SearXNG

```bash
curl "http://localhost:8080/search?q=python&format=json"
```

### Test Search Tool

```bash
uv run python -c "
from tools import SearchTool
tool = SearchTool()
results = tool.search('AI agents')
print(results)
"
```

### Test Full Agent

```bash
uv run chainlit run src/app/main.py
# Visit http://localhost:8000
# Ask: 'What is the Agno framework?'
```

## 💡 Example Queries

- "What are the latest developments in AI agents?"
- "Compare Python async web scraping frameworks"
- "Explain quantum computing to a beginner"
- "Best practices for building production-ready LLM applications"

## 🎨 Features in Detail

### Unified Search Pipeline

The SearchTool automatically performs:

1. **Search**: Queries SearXNG for relevant URLs
2. **Scrape**: Extracts content with Playwright (JavaScript support)
3. **Convert**: HTML → Markdown using Markitdown (LLM-optimized)
4. **Rank**: Scores by relevance using TF-IDF keywords
5. **Return**: Structured results ready for LLM consumption

### Multi-Model Fallback

**Primary Models:**
1. DeepSeek R1 Distill (reasoning + tools)
2. Gemini 2.0 Flash (fast + tools)
3. Llama 4 70B (capable + tools)

**Fallback Models:**
4. Mistral Nemo
5. Claude 3.5 Haiku

Auto-switches on rate limits, timeouts, or errors.

### Markitdown Benefits

- Better HTML structure preservation
- Cleaner output for LLMs
- Automatic cleanup of navigation/ads
- Microsoft-maintained (reliable)
- Supports PDFs, Office docs, and more

## 🔄 UV vs Pip Comparison

| Feature | pip | uv |
|---------|-----|-----|
| **Speed** | Baseline | 10-100x faster |
| **Setup Time** | ~52s | ~3.7s |
| **Lock File** | No standard | uv.lock (TOML) |
| **Commands** | Multiple steps | Single command |
| **Written In** | Python | Rust |

### Speed Benchmark

```bash
# Test: Installing all dependencies

# pip
$ time pip install -r requirements.txt
real    0m52.3s

# uv
$ time uv sync
real    0m3.7s

# Result: 14x faster! 🚀
```

## 🛠️ Development

### Adding Dependencies

```bash
# Add runtime dependency
uv add requests beautifulsoup4

# Add dev dependency
uv add --dev pytest black ruff

# Add from GitHub
uv add git+https://github.com/user/repo
```

### Running Tests

```bash
# Install dev dependencies
uv sync

# Run tests
uv run pytest

# Run with coverage
uv run pytest --cov=.
```

### Code Formatting

```bash
# Format with black
uv run black .

# Lint with ruff
uv run ruff check .

# Type check with mypy
uv run mypy .
```

## 🐛 Troubleshooting

### UV Not Found

```bash
# Add to PATH (Linux/Mac)
export PATH="$HOME/.cargo/bin:$PATH"

# Add to PATH (Windows PowerShell)
$env:Path += ";$HOME\.cargo\bin"
```

### Lock File Out of Sync

```bash
uv lock
# or
uv sync --reinstall
```

### SearXNG Not Responding

```bash
# Check logs
docker-compose logs searxng

# Restart
docker-compose restart searxng

# Full restart
docker-compose down && docker-compose up -d
```

### Playwright Issues

```bash
# Reinstall browsers
uv run playwright install --force chromium

# Check installation
uv run playwright --version
```

### OpenRouter Rate Limits

The agent automatically falls back to other models. If all models are rate-limited:
- Wait a few minutes
- Check your OpenRouter dashboard
- Consider upgrading plan

## 📊 Performance Optimization

### Increase Scraping Speed

Edit `.env`:

```env
MAX_CONCURRENT_SCRAPES=10  # Increase for faster scraping
MAX_SEARCH_RESULTS=5       # Decrease for faster queries
```

### Adjust Search Depth

```env
SEARCH_DEPTH=1  # Faster, less thorough
SEARCH_DEPTH=3  # Slower, more comprehensive
```

## 🔐 Security Notes

- Keep `.env` file secret (never commit)
- Use environment-specific API keys
- SearXNG runs locally (privacy-focused)
- All scraping respects robots.txt

## 📚 Resources

- **UV Documentation**: https://docs.astral.sh/uv/
- **Agno Framework**: https://docs.agno.com
- **Chainlit**: https://docs.chainlit.io
- **SearXNG**: https://docs.searxng.org
- **Playwright**: https://playwright.dev/python
- **Markitdown**: https://github.com/microsoft/markitdown
- **OpenRouter**: https://openrouter.ai/docs

## 🤝 Contributing

Contributions welcome! Please:

1. Fork the repository
2. Create feature branch: `git checkout -b feature-name`
3. Install dev dependencies: `uv sync`
4. Make changes and test: `uv run pytest`
5. Format code: `uv run black . && uv run ruff check .`
6. Submit pull request

## 📝 License

MIT License - see LICENSE file for details

## 💬 Support

- **GitHub Issues**: For bugs and feature requests
- **Documentation**: See code docstrings and comments
- **Logs**: Check `logs/research_agent.log` for debugging

## 🎯 Roadmap

Future enhancements:
- [ ] Cache scraped content
- [ ] Support for PDF URLs directly
- [ ] Image extraction and description
- [ ] Multi-language support
- [ ] Custom Markitdown configurations
- [ ] Retry logic for failed scrapes
- [ ] Web UI for configuration
- [ ] Docker container for agent
- [ ] API endpoint (FastAPI)

## 🌟 Acknowledgments

Built with:
- **Agno** - AI agent framework
- **SearXNG** - Privacy-focused search
- **Playwright** - Browser automation
- **Markitdown** - HTML to Markdown (Microsoft)
- **Chainlit** - Chat interface
- **OpenRouter** - LLM API aggregator
- **UV** - Fast package manager (Astral)

---

**Ready to research! 🚀**

Made with ❤️ for the AI agent community
