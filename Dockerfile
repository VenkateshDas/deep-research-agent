# ================================
# Stage 1: Builder
# ================================
FROM python:3.12-slim AS builder

# Install build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install uv (Python package manager)
RUN curl -LsSf https://astral.sh/uv/install.sh | sh \
    && ln -s /root/.local/bin/uv /usr/local/bin/uv

# Set working directory
WORKDIR /build

# Copy dependency files
COPY requirements.txt pyproject.toml ./

# Create virtual environment and install dependencies
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Install dependencies using uv (faster) or fallback to pip
RUN uv pip install --no-cache -r requirements.txt || \
    pip install --no-cache-dir -r requirements.txt

# ================================
# Stage 2: Runtime
# ================================
FROM python:3.12-slim AS runtime

# Install runtime dependencies including Node.js for MCP stdio support
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    ca-certificates \
    gnupg \
    && rm -rf /var/lib/apt/lists/* \
    && apt-get clean

# Install Node.js 20.x (for npx - MCP stdio support)
RUN curl -fsSL https://deb.nodesource.com/setup_20.x | bash - \
    && apt-get install -y --no-install-recommends nodejs \
    && rm -rf /var/lib/apt/lists/* \
    && apt-get clean \
    && node --version && npm --version

# Install uv and uvx (for Python MCP servers via stdio)
RUN curl -LsSf https://astral.sh/uv/install.sh | sh \
    && ln -s /root/.local/bin/uv /usr/local/bin/uv \
    && ln -s /root/.local/bin/uvx /usr/local/bin/uvx \
    && uv --version && uvx --version

# Copy virtual environment from builder
COPY --from=builder /opt/venv /opt/venv

# Preinstall Playwright browsers required by Crawl4AI
ENV PLAYWRIGHT_BROWSERS_PATH=/ms-playwright
RUN mkdir -p "${PLAYWRIGHT_BROWSERS_PATH}" \
    && /opt/venv/bin/python -m playwright install --with-deps chromium

# Set environment variables with enhanced PATH for MCP executables
ENV PATH="/root/.local/bin:/opt/venv/bin:/usr/local/bin:/usr/bin:/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONHASHSEED=random \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Create app directory
WORKDIR /app

# Create necessary directories for the application
RUN mkdir -p /app/data

# Copy only necessary application code
COPY src/ ./src/
COPY config/ ./config/
# Don't copy .chainlit/ - let Chainlit generate it automatically
# COPY .chainlit/ ./.chainlit/
COPY public/ ./public/

# Create non-root user for security
# Important: Create user home directory and copy uv installation for non-root access
RUN useradd -m -u 1000 appuser \
    && mkdir -p /home/appuser/.local/bin \
    && cp -r /root/.local/bin/* /home/appuser/.local/bin/ \
    && chown -R appuser:appuser /home/appuser/.local \
    && chown -R appuser:appuser "${PLAYWRIGHT_BROWSERS_PATH}" \
    && chown -R appuser:appuser /app

# Switch to non-root user
USER appuser

# Update PATH for non-root user to include uv/uvx
ENV PATH="/home/appuser/.local/bin:/opt/venv/bin:/usr/local/bin:/usr/bin:/bin:$PATH"

# Expose port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Run Chainlit (without watch mode for production)
CMD ["chainlit", "run", "src/app/main.py", "--host", "0.0.0.0", "--port", "8000"]