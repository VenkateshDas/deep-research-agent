"""
Unified Search Tool that combines:
1. URL aggregation via SearXNG
2. Web scraping with lightweight HTTP fetching
3. Content conversion to Markdown using Markitdown
4. Relevance ranking
"""
import asyncio
import importlib
from collections import Counter
from pathlib import Path
import re
import tempfile
import textwrap
from urllib.parse import urlparse
from typing import Any, Callable, Dict, List, Optional, Tuple

crawl4ai_module = None
try:
    crawl4ai_module = importlib.import_module("crawl4ai")
except ModuleNotFoundError:
    crawl4ai_module = None

Crawl4AIAsyncWebCrawler = getattr(crawl4ai_module, "AsyncWebCrawler", None) if crawl4ai_module else None
Crawl4AIBrowserConfig = getattr(crawl4ai_module, "BrowserConfig", None) if crawl4ai_module else None
Crawl4AICrawlerRunConfig = getattr(crawl4ai_module, "CrawlerRunConfig", None) if crawl4ai_module else None
Crawl4AICacheMode = getattr(crawl4ai_module, "CacheMode", None) if crawl4ai_module else None

import httpx
from bs4 import BeautifulSoup
from bs4.element import Comment
from markitdown import MarkItDown
from agno.tools import Toolkit
from utils.logger import setup_logger
from optimization.performance_optimizer import get_performance_optimizer

logger = setup_logger("search_tool")


class WebSearchTool(Toolkit):
    """
    Unified search tool that performs:
    1. Web search using SearXNG
    2. Content fetching using lightweight HTTP requests
    3. HTML to Markdown conversion using Markitdown
    4. Relevance ranking based on query keywords
    """
    
    def __init__(
        self,
        searxng_url: str = "http://localhost:8080",
        max_results: int = 10,
        max_concurrent_scrapes: int = 10,
        request_timeout: float = 12.0,
        max_content_bytes: int = 1_500_000,
        user_agent: Optional[str] = None,
        summary_source_limit: int = 3,
        max_excerpt_words: int = 250,
        summary_llm_config: Optional[Dict[str, str]] = None,
        search_depth: int = 1,
        query_refiner: Optional[Any] = None,
        embedding_callable: Optional[Callable[[List[str]], List[List[float]]]] = None,
        enable_semantic_ranking: bool = False,
        enable_query_refinement: bool = True,
        query_refinement_timeout: int = 5,
        enable_crawl4ai: bool = False,
        crawl4ai_browser_options: Optional[Dict[str, Any]] = None,
        crawl4ai_run_options: Optional[Dict[str, Any]] = None,
        **kwargs
    ):
        """
        Initialize the unified search tool.

        Args:
            searxng_url: Base URL of SearXNG instance
            max_results: Maximum number of URLs to scrape per search
            max_concurrent_scrapes: Maximum concurrent scraping operations
            request_timeout: Timeout (seconds) for HTTP requests
            max_content_bytes: Maximum number of bytes to download per page
            user_agent: Optional user agent string for outbound requests
            summary_source_limit: Number of sources to include when building summary bullets
            max_excerpt_words: Maximum words per source excerpt in structured output
            summary_llm_config: Optional LLM configuration for AI-generated summaries
            enable_semantic_ranking: Enable semantic ranking (slower but better quality)
            enable_query_refinement: Enable query refinement via LLM
            query_refinement_timeout: Timeout for query refinement in seconds
            enable_crawl4ai: Use Crawl4AI for scraping when available (default: False, uses simpler httpx scraper)
            crawl4ai_browser_options: Optional overrides for Crawl4AI BrowserConfig
            crawl4ai_run_options: Optional overrides for Crawl4AI CrawlerRunConfig
        """
        super().__init__(name="web_search", tools=[self.search], **kwargs)
        self.searxng_url = searxng_url.rstrip('/')
        self.search_endpoint = f"{self.searxng_url}/search"
        self.max_results = max_results
        self.max_concurrent_scrapes = max_concurrent_scrapes
        self.request_timeout = request_timeout
        self.max_content_bytes = max_content_bytes
        self.user_agent = user_agent or (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 13_6) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/119.0.0.0 Safari/537.36"
        )
        self._http_headers = {
            'User-Agent': self.user_agent,
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
            'Accept-Language': 'en-US,en;q=0.9',
            'Cache-Control': 'no-cache',
            'Pragma': 'no-cache',
        }
        self.markitdown = MarkItDown()
        self.summary_source_limit = max(1, summary_source_limit)
        self.max_excerpt_words = max(50, max_excerpt_words)
        self.summary_llm_config = summary_llm_config or {}
        self.search_depth = max(1, search_depth or 1)
        self.query_refiner = query_refiner
        self.embedding_callable = embedding_callable
        self.enable_semantic_ranking = enable_semantic_ranking
        self.enable_query_refinement = enable_query_refinement
        self.query_refinement_timeout = query_refinement_timeout
        self._http_concurrency = max(1, min(max_concurrent_scrapes, 4))
        self._Crawl4AIAsyncWebCrawler = Crawl4AIAsyncWebCrawler
        self._Crawl4AIBrowserConfig = Crawl4AIBrowserConfig
        self._Crawl4AICrawlerRunConfig = Crawl4AICrawlerRunConfig
        self._Crawl4AICacheMode = Crawl4AICacheMode
        self.crawl4ai_browser_options = crawl4ai_browser_options or {}
        self.crawl4ai_run_options = crawl4ai_run_options or {}
        self._crawl4ai_failure_logged = False
        self._crawl4ai_enabled = bool(
            enable_crawl4ai
            and self._Crawl4AIAsyncWebCrawler
            and self._Crawl4AICrawlerRunConfig
            and self._Crawl4AICacheMode
        )
        if enable_crawl4ai and not self._crawl4ai_enabled:
            logger.info(
                "Crawl4AI requested but not available. Using simpler httpx+BeautifulSoup scraper instead. "
                "This is the recommended configuration for reliability."
            )
        elif not enable_crawl4ai:
            logger.debug("Using httpx+BeautifulSoup scraper (Crawl4AI disabled by config)")
        self._crawl4ai_blocked_domains: set[str] = set()
        self.optimizer = get_performance_optimizer()

    def register(self, function: Callable[..., Any], name: Optional[str] = None):
        """Register tool functions while stripping unsupported OpenAI fields."""
        super().register(function, name)
        tool_name = name or function.__name__
        registered_function = self.functions.get(tool_name)
        if registered_function:
            if registered_function.requires_confirmation is False:
                registered_function.requires_confirmation = None
            if registered_function.external_execution is False:
                registered_function.external_execution = None
        return registered_function

    def _run_async(self, coro: Any) -> Any:
        """
        Execute an async coroutine safely even if another loop is running.
        Uses a thread pool to avoid event loop conflicts.
        """
        import concurrent.futures

        def run_in_thread():
            """Run the coroutine in a new thread with its own event loop."""
            return asyncio.run(coro)

        # Always use thread pool to avoid event loop conflicts
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(run_in_thread)
            return future.result()

    def _refine_query(self, query: str) -> str:
        """
        Refine the search query using the query refiner if available.

        Args:
            query: Original search query

        Returns:
            Refined query string, or original query if refiner unavailable
        """
        if not self.enable_query_refinement or not self.query_refiner:
            if not self.enable_query_refinement:
                logger.debug("Query refinement disabled, using original query")
            else:
                logger.debug("Query refiner not configured, using original query")
            return query

        try:
            logger.info(f"Attempting query refinement for: '{query}'")
            import concurrent.futures

            # Run refiner with configurable timeout
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(self.query_refiner.refine, query)
                try:
                    refined_obj = future.result(timeout=float(self.query_refinement_timeout))
                except concurrent.futures.TimeoutError:
                    logger.warning(
                        f"Query refinement timed out after {self.query_refinement_timeout}s, using original query"
                    )
                    return query

            # Extract canonical_query from RefinedQuery object
            if refined_obj and hasattr(refined_obj, 'canonical_query'):
                canonical = refined_obj.canonical_query.strip()
                intent = getattr(refined_obj, 'intent', 'unknown')
                expanded = getattr(refined_obj, 'expanded_queries', [])

                if canonical and canonical != query:
                    logger.info(f"✓ Query refined: '{query}' -> '{canonical}' (intent: {intent})")
                    if expanded:
                        logger.info(f"  Expanded queries: {expanded}")
                    return canonical
                else:
                    logger.info(f"✓ Query refinement kept original (intent: {intent})")
                    if expanded:
                        logger.info(f"  Expanded queries: {expanded}")
            else:
                logger.warning("Query refinement returned invalid object")

            return query

        except Exception as e:
            logger.warning(f"Query refinement failed with error: {e}, using original query")
            return query

    def search(self, query: str, max_results: Optional[int] = None) -> str:
        """
        Perform comprehensive web search with scraping and ranking.

        This tool executes the complete search pipeline:
        1. Refines the query using LLM if available
        2. Queries SearXNG to get relevant URLs
        3. Fetches and sanitizes content via lightweight HTTP requests
        4. Converts HTML to LLM-friendly Markdown using Markitdown
        5. Ranks results by relevance using semantic similarity or keyword matching
        6. Returns formatted text summary of results

        Args:
            query: Search query string
            max_results: Maximum URLs to scrape (default: configured max_results)

        Returns:
            Formatted text string with ranked search results including:
            - Source titles and URLs
            - Relevance scores
            - Content snippets (max 1500 chars each)
            - Word counts
        """
        import time

        sanitized_query = (query or "").strip()
        if not sanitized_query:
            raise ValueError("Search query must not be empty.")

        logger.info(f"Starting search pipeline for query: '{sanitized_query}'")

        if max_results is None:
            max_results = self.max_results

        max_results = max(1, max_results)
        expanded_fetch_limit = max(max_results * 3, max_results)
        start_time = time.time()

        try:
            # Step 1: Refine query if refiner is available
            refined_query = self._refine_query(sanitized_query)
            search_query = refined_query if refined_query else sanitized_query

            if refined_query and refined_query != sanitized_query:
                logger.info(f"Refined query: '{sanitized_query}' -> '{refined_query}'")

            # Step 2: Get URLs from SearXNG (overfetch to allow for scraping failures)
            # Check cache for search results first
            cache_key = f"search_urls:{search_query}:{expanded_fetch_limit}"
            urls = self.optimizer.search_cache.get(cache_key)
            
            if urls is None:
                urls = self._search_urls(search_query, expanded_fetch_limit)
                if urls:
                    self.optimizer.search_cache.set(cache_key, urls, ttl=300)  # Cache for 5 minutes
            else:
                logger.info(f"Retrieved {len(urls)} URLs from cache for query: '{search_query}'")

            if not urls:
                logger.warning(f"No URLs found for query: {search_query}")
                return (
                    f"No search results found for '{sanitized_query}'. "
                    f"The search engine may be unavailable or the query returned no results."
                )

            logger.info(f"Found {len(urls)} candidate URLs to scrape")

            # Step 3: Scrape and convert content
            scraped_results = self._run_async(self._scrape_batch(urls))

            # Filter successful scrapes
            successful_scrapes = [
                r for r in scraped_results
                if r.get('status') == 'success' and r.get('content')
            ]

            logger.info(
                "Successfully scraped %s/%s URLs",
                len(successful_scrapes),
                len(urls),
            )

            if not successful_scrapes:
                logger.warning("No successful scrapes")
                # Analyze failure reasons
                error_counts: Dict[str, int] = {}
                for r in scraped_results:
                    status = r.get('status', 'unknown')
                    error_counts[status] = error_counts.get(status, 0) + 1

                error_summary = ", ".join([f"{count} {status}" for status, count in error_counts.items()])

                return (
                    f"Search found {len(urls)} URLs but could not extract content from any of them.\n\n"
                    f"**Failures**: {error_summary}\n\n"
                    f"**Possible causes**:\n"
                    f"- Sites blocking automated access (403 Forbidden)\n"
                    f"- SearXNG returning irrelevant or inaccessible URLs\n"
                    f"- Network/timeout issues\n\n"
                    f"**Suggestion**: Try rephrasing the query or check SearXNG configuration."
                )

            # Step 4: Rank by relevance (semantic similarity or keyword matching)
            ranked_results = self._rank_results(sanitized_query, successful_scrapes)
            selected_results = ranked_results[:max_results]

            elapsed = time.time() - start_time

            # Step 5: Format output
            output = self._format_output(
                query=sanitized_query,
                results=selected_results,
                total_candidates=len(ranked_results),
                scraped_count=len(successful_scrapes),
                elapsed=elapsed,
            )

            logger.info(
                "Search pipeline completed in %.2fs. Returning %s structured results",
                elapsed,
                len(selected_results),
            )
            return output

        except Exception as e:
            logger.error(f"Search pipeline failed: {str(e)}", exc_info=True)
            return f"Error performing search: {str(e)}"
    
    def _search_urls(self, query: str, max_results: int) -> List[Dict[str, str]]:
        """
        Query SearXNG and extract URLs.
        
        Args:
            query: Search query
            max_results: Maximum results to return
            
        Returns:
            List of dicts with 'url' and 'title'
        """
        logger.debug(f"Querying SearXNG: {query}")
        
        params = {
            'q': query,
            'format': 'json',
            'categories': 'general',
            'language': 'en',
            'pageno': 1
        }
        
        try:
            with httpx.Client(timeout=15.0) as client:
                response = client.get(self.search_endpoint, params=params)
                response.raise_for_status()
                data = response.json()
                
            results = data.get('results', [])
            urls = []
            
            for result in results[:max_results]:
                urls.append({
                    'url': result.get('url', ''),
                    'title': result.get('title', ''),
                    'snippet': result.get('content', '')
                })
            
            return urls
            
        except Exception as e:
            logger.error(f"SearXNG query failed: {str(e)}")
            return []
    
    async def _scrape_batch(self, urls: List[Dict[str, str]]) -> List[Dict]:
        """
        Scrape URLs using Crawl4AI when available, falling back to the HTTP pipeline.
        Domains that crash the headless browser are automatically added to a blocklist so subsequent
        attempts use the HTTP fallback directly.
        """
        if not urls:
            return []

        results: List[Optional[Dict]] = [None] * len(urls)
        http_targets: Dict[int, Dict[str, str]] = {}
        crawl_targets: List[Tuple[int, Dict[str, str]]] = []

        for idx, url_dict in enumerate(urls):
            url_value = url_dict.get('url', '')
            domain = self._extract_domain(url_value)
            if (
                not url_value
                or not self._crawl4ai_enabled
                or (domain and domain in self._crawl4ai_blocked_domains)
            ):
                http_targets[idx] = url_dict
            else:
                crawl_targets.append((idx, url_dict))

        if crawl_targets and self._crawl4ai_enabled:
            try:
                crawl_results = await self._scrape_batch_crawl4ai([url_dict for _, url_dict in crawl_targets])
            except Exception as exc:
                if not self._crawl4ai_failure_logged:
                    logger.error(
                        "Crawl4AI scraping failed, falling back to HTTP pipeline: %s",
                        exc,
                        exc_info=True,
                    )
                    self._crawl4ai_failure_logged = True
                else:
                    logger.debug(f"Crawl4AI scraping failure: {exc}")
                self._crawl4ai_enabled = False
                for idx, url_dict in crawl_targets:
                    http_targets.setdefault(idx, url_dict)
            else:
                if len(crawl_results) != len(crawl_targets):
                    logger.warning(
                        "Crawl4AI returned %s results for %s URLs; missing entries will fall back to HTTP.",
                        len(crawl_results),
                        len(crawl_targets),
                    )
                for (idx, url_dict), result in zip(crawl_targets, crawl_results):
                    if result is None:
                        http_targets.setdefault(idx, url_dict)
                        continue
                    if self._should_block_crawl4ai(url_dict, result):
                        domain = self._extract_domain(url_dict.get('url', ''))
                        if domain:
                            self._crawl4ai_blocked_domains.add(domain)
                            logger.info("Crawl4AI disabled for domain '%s' due to browser failure", domain)
                        http_targets.setdefault(idx, url_dict)
                    else:
                        results[idx] = result
                if len(crawl_results) < len(crawl_targets):
                    for idx, url_dict in crawl_targets[len(crawl_results):]:
                        http_targets.setdefault(idx, url_dict)
        elif crawl_targets and not self._crawl4ai_enabled:
            for idx, url_dict in crawl_targets:
                http_targets.setdefault(idx, url_dict)

        if http_targets:
            http_indices = sorted(http_targets.keys())
            http_results = await self._scrape_batch_httpx([http_targets[idx] for idx in http_indices])
            for idx, result in zip(http_indices, http_results):
                results[idx] = result

        # Any positions that remain None indicate we couldn't fetch content; create a placeholder error.
        final_results: List[Dict] = []
        for idx, slot in enumerate(results):
            if slot is not None:
                final_results.append(slot)
            else:
                url_dict = urls[idx]
                final_results.append(
                    {
                        'url': url_dict.get('url', 'unknown'),
                        'title': url_dict.get('title', 'Unknown'),
                        'status': 'error',
                        'content': '',
                        'error': 'Content could not be retrieved after fallback attempts',
                        'metadata': {
                            'url': url_dict.get('url', ''),
                            'title': url_dict.get('title', ''),
                            'snippet': url_dict.get('snippet', ''),
                            'source': 'http_fallback',
                        },
                    }
                )

        return final_results

    def _extract_domain(self, url_value: str) -> str:
        """Extract normalized domain from a URL."""
        if not url_value:
            return ""
        try:
            parsed = urlparse(url_value)
            return (parsed.netloc or "").lower()
        except Exception:
            return ""

    def _should_block_crawl4ai(self, url_dict: Dict[str, str], result: Dict) -> bool:
        """
        Determine if a Crawl4AI failure should trigger a domain block and HTTP fallback.
        """
        if not result or result.get('status') == 'success':
            return False

        error_text = (result.get('error') or "").lower()
        if not error_text:
            return False

        failure_markers = (
            "page.goto",
            "failed on navigating",
            "target crashed",
            "playwright",
            "timeout",
            "browsercontext",
        )
        if any(marker in error_text for marker in failure_markers):
            return True

        return False

    async def _scrape_batch_crawl4ai(self, urls: List[Dict[str, str]]) -> List[Dict]:
        """
        Scrape multiple URLs using Crawl4AI for robust extraction.
        """
        if (
            not self._Crawl4AIAsyncWebCrawler
            or not self._Crawl4AICrawlerRunConfig
            or not self._Crawl4AICacheMode
        ):
            raise RuntimeError("Crawl4AI support is not available in this environment.")

        processed_entries: List[Optional[Dict]] = [None] * len(urls)
        valid_requests: List[Tuple[int, Dict[str, str], str]] = []

        for idx, url_dict in enumerate(urls):
            url_value = (url_dict.get('url') or '').strip()
            if not url_value:
                processed_entries[idx] = self._build_crawl4ai_error_result(
                    url_dict,
                    status="skipped",
                    message="Missing URL in search result entry",
                )
                continue
            valid_requests.append((idx, url_dict, url_value))

        if not valid_requests:
            return [entry for entry in processed_entries if entry is not None]

        browser_config = None
        if self._Crawl4AIBrowserConfig:
            browser_kwargs = dict(self.crawl4ai_browser_options)
            browser_kwargs.setdefault("headless", True)
            browser_kwargs.setdefault("user_agent", self.user_agent)
            browser_kwargs.setdefault("verbose", False)
            extra_args = browser_kwargs.setdefault("extra_args", [])
            mandatory_args = ["--disable-dev-shm-usage", "--no-sandbox", "--disable-gpu"]
            for arg in mandatory_args:
                if arg not in extra_args:
                    extra_args.append(arg)
            try:
                browser_config = self._Crawl4AIBrowserConfig(**browser_kwargs)
            except Exception as exc:
                logger.warning(
                    "Invalid Crawl4AI browser options provided (%s). Falling back to defaults.",
                    exc,
                )
                browser_config = None

        run_config_kwargs = dict(self.crawl4ai_run_options)
        if "page_timeout" not in run_config_kwargs:
            run_config_kwargs["page_timeout"] = max(int(self.request_timeout * 1000), 30000)
        if "cache_mode" not in run_config_kwargs and self._Crawl4AICacheMode:
            run_config_kwargs["cache_mode"] = self._Crawl4AICacheMode.BYPASS
        if "word_count_threshold" not in run_config_kwargs:
            run_config_kwargs["word_count_threshold"] = 1
        if "mean_delay" not in run_config_kwargs:
            run_config_kwargs["mean_delay"] = 0.5
        if "max_range" not in run_config_kwargs:
            run_config_kwargs["max_range"] = 1.0

        effective_concurrency = max(1, min(len(valid_requests), self._http_concurrency, 2))
        run_config_kwargs.setdefault("semaphore_count", effective_concurrency)

        crawl_config = None
        try:
            if self._Crawl4AICrawlerRunConfig:
                crawl_config = self._Crawl4AICrawlerRunConfig(**run_config_kwargs)
        except Exception as exc:
            logger.warning(
                "Invalid Crawl4AI run options provided (%s). Reverting to safe defaults.",
                exc,
            )
            crawl_config = self._Crawl4AICrawlerRunConfig(
                cache_mode=self._Crawl4AICacheMode.BYPASS,
                page_timeout=int(self.request_timeout * 1000),
                word_count_threshold=1,
                mean_delay=0.0,
                max_range=0.0,
                semaphore_count=effective_concurrency,
            )

        async with self._Crawl4AIAsyncWebCrawler(config=browser_config) as crawler:
            raw_results = await crawler.arun_many(
                [req[2] for req in valid_requests],
                config=crawl_config,
            )

        crawl_results: List[Any] = []
        if hasattr(raw_results, "__aiter__"):
            async for result in raw_results:
                crawl_results.append(result)
        else:
            crawl_results = list(raw_results)

        # Process results with proper handling of count mismatches
        if len(crawl_results) != len(valid_requests):
            logger.warning(
                "Crawl4AI returned %s results for %s URLs; marking unmatched entries as failures.",
                len(crawl_results),
                len(valid_requests),
            )

        # Process matched results
        for (idx, url_dict, _), crawl_result in zip(valid_requests, crawl_results):
            processed_entries[idx] = self._build_crawl4ai_success_result(crawl_result, url_dict)

        # Handle any remaining unprocessed entries (when crawl_results < valid_requests)
        for idx, url_dict, _ in valid_requests[len(crawl_results):]:
            if processed_entries[idx] is None:
                processed_entries[idx] = self._build_crawl4ai_error_result(
                    url_dict,
                    status="error",
                    message="Crawl4AI did not return a result for this URL",
                )

        # Build final results list, ensuring all entries are processed
        final_results: List[Dict] = []
        for idx, entry in enumerate(processed_entries):
            if entry is not None:
                final_results.append(entry)
            else:
                # Fallback for any entries that weren't processed (shouldn't happen, but safety check)
                final_results.append(
                    self._build_crawl4ai_error_result(
                        urls[idx],
                        status="error",
                        message="Crawl4AI did not return a result for this URL",
                    )
                )
        return final_results

    async def _scrape_batch_httpx(self, urls: List[Dict[str, str]]) -> List[Dict]:
        """
        Scrape multiple URLs concurrently using lightweight HTTP requests.
        
        Args:
            urls: List of URL dicts
            
        Returns:
            List of scraped content dicts
        """
        concurrency_limit = self._http_concurrency
        semaphore = asyncio.Semaphore(concurrency_limit)
        limits = httpx.Limits(
            max_connections=concurrency_limit * 2,
            max_keepalive_connections=concurrency_limit,
        )
        timeout = httpx.Timeout(
            connect=self.request_timeout,
            read=self.request_timeout,
            write=self.request_timeout,
            pool=self.request_timeout,
        )
        
        # Use optimized HTTP client with connection pooling
        async with self.optimizer.get_http_client(
            "scraper_pool",
            lambda: httpx.AsyncClient(
                headers=self._http_headers,
                timeout=timeout,
                limits=limits,
                follow_redirects=True,
                max_redirects=5,
            )
        ) as client:
            async def scrape_with_semaphore(url_dict: Dict[str, str]) -> Dict:
                try:
                    async with semaphore:
                        return await self._scrape_url(client, url_dict)
                except asyncio.CancelledError:
                    # Re-raise cancellation to allow proper cleanup
                    raise
                except Exception as e:
                    # Wrap exceptions to preserve them through gather
                    return {
                        'url': url_dict.get('url', 'unknown'),
                        'status': 'error',
                        'content': '',
                        'error': str(e),
                    }
            
            tasks = [scrape_with_semaphore(url_dict) for url_dict in urls]
            try:
                # Use return_exceptions=False to let exceptions propagate properly
                # but catch them individually in the wrapper
                results = await asyncio.gather(*tasks, return_exceptions=True)
            except Exception as e:
                # If gather itself fails, cancel remaining tasks
                logger.error(f"Batch scraping failed: {e}")
                for task in tasks:
                    if not task.done():
                        task.cancel()
                raise
        
        processed_results = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                url_value = urls[i].get('url', 'unknown')
                # Filter out GeneratorExit and CancelledError from logs (they're cleanup-related)
                if not isinstance(result, (GeneratorExit, asyncio.CancelledError)):
                    logger.error(f"Scraping failed for {url_value}: {result}")
                processed_results.append({
                    'url': url_value,
                    'status': 'error',
                    'content': '',
                    'error': str(result) if not isinstance(result, (GeneratorExit, asyncio.CancelledError)) else 'Task cancelled',
                })
            else:
                processed_results.append(result)
        
        return processed_results

    def _build_crawl4ai_success_result(self, crawl_result: Any, url_dict: Dict[str, str]) -> Dict:
        """
        Normalize Crawl4AI results into the internal structure expected by ranking.
        """
        if not crawl_result or not getattr(crawl_result, "success", False):
            error_message = getattr(crawl_result, "error_message", "Crawl4AI reported failure")
            return self._build_crawl4ai_error_result(
                url_dict,
                status="error",
                message=str(error_message) if error_message else "Crawl4AI reported failure",
            )

        markdown_content = self._extract_markdown_from_crawl4ai(crawl_result)
        if not markdown_content:
            return self._build_crawl4ai_error_result(
                url_dict,
                status="empty",
                message="Crawl4AI returned no readable content",
            )

        metadata_source = getattr(crawl_result, "metadata", {}) or {}
        if not isinstance(metadata_source, dict):
            metadata_source = {}

        final_url = (
            getattr(crawl_result, "redirected_url", None)
            or getattr(crawl_result, "url", None)
            or url_dict.get('url', '')
        )
        snippet = url_dict.get('snippet', '')
        title_from_metadata = metadata_source.get('title') if isinstance(metadata_source, dict) else None
        computed_title = title_from_metadata or url_dict.get('title') or final_url or "Untitled"

        metadata: Dict[str, Any] = {
            'title': computed_title,
            'url': final_url,
            'original_title': url_dict.get('title', ''),
            'snippet': snippet,
            'source': 'crawl4ai',
        }

        description = metadata_source.get('description') if isinstance(metadata_source, dict) else None
        if description:
            metadata['description'] = description

        status_code = getattr(crawl_result, "status_code", None)
        if status_code is not None:
            metadata['status_code'] = status_code

        response_headers = getattr(crawl_result, "response_headers", None)
        if isinstance(response_headers, dict):
            content_type = response_headers.get("content-type") or response_headers.get("Content-Type")
            if content_type:
                metadata['content_type'] = content_type

        word_count = len(markdown_content.split())
        return {
            'url': final_url or url_dict.get('url', ''),
            'title': computed_title,
            'content': markdown_content,
            'metadata': metadata,
            'word_count': word_count,
            'status': 'success',
        }

    def _build_crawl4ai_error_result(self, url_dict: Dict[str, str], status: str, message: str) -> Dict:
        """
        Create a consistent error payload for Crawl4AI failures.
        """
        url_value = url_dict.get('url', 'unknown')
        title_value = url_dict.get('title', 'Untitled')
        metadata = {
            'title': title_value,
            'url': url_value,
            'original_title': url_dict.get('title', ''),
            'snippet': url_dict.get('snippet', ''),
            'source': 'crawl4ai',
        }
        return {
            'url': url_value,
            'title': title_value,
            'status': status,
            'content': '',
            'error': message,
            'metadata': metadata,
        }

    def _extract_markdown_from_crawl4ai(self, crawl_result: Any) -> str:
        """
        Extract markdown text from a Crawl4AI result with fallbacks.
        """
        markdown_content = ""

        markdown_obj = getattr(crawl_result, "markdown", None)
        if markdown_obj:
            fit_markdown = getattr(markdown_obj, "fit_markdown", None)
            if isinstance(fit_markdown, str) and fit_markdown.strip():
                markdown_content = fit_markdown.strip()
            else:
                markdown_content = str(markdown_obj).strip()

        if not markdown_content:
            cleaned_html = getattr(crawl_result, "cleaned_html", None) or getattr(crawl_result, "html", None)
            if cleaned_html:
                markdown_content = self._convert_html_to_markdown(cleaned_html)

        if markdown_content and self.max_content_bytes:
            encoded = markdown_content.encode("utf-8", errors="ignore")
            if len(encoded) > self.max_content_bytes:
                markdown_content = encoded[: self.max_content_bytes].decode("utf-8", errors="ignore")

        return markdown_content.strip()
    
    async def _scrape_url(self, client: httpx.AsyncClient, url_dict: Dict[str, str]) -> Dict:
        """
        Scrape a single URL and convert to Markdown using Markitdown.
        
        Args:
            client: Shared HTTPX async client
            url_dict: Dict with 'url' and 'title'
            
        Returns:
            Dict with scraped content and metadata
        """
        url = url_dict['url']
        logger.debug(f"Scraping: {url}")
        
        try:
            html_content, final_url = await self._fetch_html(client, url)
        except httpx.TimeoutException:
            logger.warning(f"Timeout fetching {url}")
            return {
                'url': url,
                'title': url_dict.get('title', 'Untitled'),
                'status': 'timeout',
                'content': '',
                'error': 'HTTP request timed out'
            }
        except httpx.HTTPStatusError as exc:
            logger.warning(f"HTTP error fetching {url}: {exc}")
            return {
                'url': url,
                'title': url_dict.get('title', 'Untitled'),
                'status': 'error',
                'content': '',
                'error': f'HTTP status {exc.response.status_code}'
            }
        except ValueError as exc:
            logger.info(f"Skipping {url}: {exc}")
            return {
                'url': url,
                'title': url_dict.get('title', 'Untitled'),
                'status': 'skipped',
                'content': '',
                'error': str(exc)
            }
        except httpx.RequestError as exc:
            logger.error(f"Request error fetching {url}: {exc}")
            return {
                'url': url,
                'title': url_dict.get('title', 'Untitled'),
                'status': 'error',
                'content': '',
                'error': 'Network error'
            }
        
        soup = BeautifulSoup(html_content, "lxml")
        if soup is None:
            logger.warning(f"Unable to parse HTML for {url}")
            return {
                'url': url,
                'title': url_dict.get('title', 'Untitled'),
                'status': 'error',
                'content': '',
                'error': 'Failed to parse HTML'
            }
        
        page_title = self._extract_title(soup, url_dict.get('title', 'Untitled'))
        cleaned_html = self._clean_html(soup)
        markdown_content = self._convert_html_to_markdown(cleaned_html)
        
        if not markdown_content:
            logger.warning(f"No readable content extracted from {url}")
            return {
                'url': url,
                'title': page_title,
                'status': 'empty',
                'content': '',
                'error': 'Content extraction yielded empty result'
            }
        
        metadata = {
            'title': page_title,
            'url': final_url or url,
            'original_title': url_dict.get('title', ''),
            'snippet': url_dict.get('snippet', '')
        }
        
        word_count = len(markdown_content.split())
        result = {
            'url': final_url or url,
            'title': page_title,
            'content': markdown_content,
            'metadata': metadata,
            'word_count': word_count,
            'status': 'success'
        }
        
        logger.debug(f"Successfully scraped {url} ({word_count} words)")
        return result

    async def _fetch_html(self, client: httpx.AsyncClient, url: str) -> Tuple[str, str]:
        """
        Download HTML content with size and content-type guards.
        Properly handles async generator cleanup to prevent resource leaks.
        """
        try:
            size_exceeded = False
            async with client.stream("GET", url) as response:
                response.raise_for_status()
                content_type = response.headers.get("content-type", "").lower()
                if content_type and "text/html" not in content_type:
                    raise ValueError(f"Unsupported content type: {content_type.split(';')[0] or 'unknown'}")
                
                content_length = response.headers.get("content-length")
                if content_length:
                    try:
                        if int(content_length) > self.max_content_bytes:
                            raise ValueError("Content length exceeds configured limit")
                    except ValueError:
                        # If header is malformed, ignore and rely on streaming guard
                        pass
                
                buffer = bytearray()
                try:
                    async for chunk in response.aiter_bytes():
                        if not chunk:
                            continue
                        buffer.extend(chunk)
                        if len(buffer) > self.max_content_bytes:
                            size_exceeded = True
                            # Break cleanly to allow generator cleanup
                            break
                except (GeneratorExit, asyncio.CancelledError):
                    # Re-raise cancellation to allow proper cleanup by context manager
                    raise
                except Exception as e:
                    # Re-raise other exceptions
                    raise
                
                # Check size limit after loop exits cleanly (allows proper generator cleanup)
                if size_exceeded:
                    raise ValueError("Content exceeded configured size limit")
                
                encoding = response.charset_encoding or response.encoding or "utf-8"
                html = buffer.decode(encoding, errors="ignore")
                final_url = str(response.url)
            
            return html, final_url
        except (GeneratorExit, asyncio.CancelledError):
            # Re-raise cancellation exceptions - context manager will handle cleanup
            raise

    def _extract_title(self, soup: BeautifulSoup, fallback: str) -> str:
        """
        Try several strategies to obtain a readable title.
        """
        if soup.title and soup.title.string:
            candidate = soup.title.string.strip()
            if candidate:
                return candidate
        
        heading = soup.find("h1")
        if heading:
            candidate = heading.get_text(separator=" ", strip=True)
            if candidate:
                return candidate
        
        return fallback or "Untitled"

    def _clean_html(self, soup: BeautifulSoup) -> str:
        """
        Remove noisy nodes (scripts, styles, etc.) before Markdown conversion.
        """
        for element in soup(["script", "style", "noscript", "iframe", "canvas", "svg"]):
            element.decompose()
        
        # Remove comments to reduce noise
        for comment in soup.find_all(string=lambda text: isinstance(text, Comment)):
            comment.extract()
        
        body = soup.body or soup
        return str(body)

    def _convert_html_to_markdown(self, html: str) -> str:
        """
        Convert cleaned HTML to Markdown, falling back to plaintext when needed.
        """
        if not html.strip():
            return ""
        
        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", suffix=".html", delete=False, encoding="utf-8") as tmp:
                tmp.write(html)
                temp_path = tmp.name
            
            result = self.markitdown.convert(temp_path)
            markdown = getattr(result, "text_content", None)
            if markdown is None:
                markdown = str(result)
            return markdown.strip()
        except Exception as exc:
            logger.debug(f"MarkItDown conversion failed, falling back to plaintext: {exc}")
            return self._fallback_plaintext(html)
        finally:
            if temp_path:
                Path(temp_path).unlink(missing_ok=True)

    def _fallback_plaintext(self, html: str) -> str:
        """
        Extract plaintext as a lightweight fallback.
        """
        soup = BeautifulSoup(html, "lxml")
        if soup is None:
            return ""
        text = soup.get_text(separator="\n", strip=True)
        # Collapse excessive blank lines
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()
    
    def _rank_results(self, query: str, results: List[Dict]) -> List[Dict]:
        """
        Rank scraped results by relevance to query.
        Uses semantic similarity if enabled and embeddings are available, otherwise falls back to keyword matching.

        Args:
            query: Original search query
            results: List of scraped content dicts

        Returns:
            Sorted list with relevance scores
        """
        logger.debug(f"Ranking {len(results)} results for query: {query}")

        # Use semantic similarity if enabled and embeddings are available
        if self.enable_semantic_ranking and self.embedding_callable:
            try:
                logger.debug("Using semantic similarity for ranking")
                return self._rank_by_semantic_similarity(query, results)
            except Exception as e:
                logger.warning(f"Semantic ranking failed, falling back to keyword matching: {e}")
        elif not self.enable_semantic_ranking:
            logger.debug("Semantic ranking disabled, using keyword matching")
        else:
            logger.debug("Embedding callable not available, using keyword matching")

        # Fallback to keyword-based ranking (fast)
        logger.debug("Using keyword matching for ranking")
        for result in results:
            content = result.get('content', '')
            result['relevance_score'] = self._calculate_relevance(query, content)

        # Sort by relevance score (highest first)
        ranked = sorted(results, key=lambda x: x.get('relevance_score', 0), reverse=True)

        return ranked

    def _rank_by_semantic_similarity(self, query: str, results: List[Dict]) -> List[Dict]:
        """
        Rank results using semantic similarity with embeddings.

        Args:
            query: Original search query
            results: List of scraped content dicts

        Returns:
            Sorted list with semantic similarity scores
        """
        if not results or not self.embedding_callable:
            return results

        # Extract content excerpts for embedding (use first N words to avoid token limits)
        max_words_for_embedding = 500
        excerpts = []
        for result in results:
            content = result.get('content', '')
            words = content.split()[:max_words_for_embedding]
            excerpt = ' '.join(words)
            excerpts.append(excerpt)

        # Generate embeddings for query and all excerpts
        try:
            logger.info(f"Generating embeddings for {len(results)} results")
            import concurrent.futures

            all_texts = [query] + excerpts

            # Run embedding call with timeout to prevent hanging
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(self.embedding_callable, all_texts)
                try:
                    embeddings = future.result(timeout=30.0)  # 30 second timeout for embeddings
                except concurrent.futures.TimeoutError:
                    logger.warning("Embedding generation timed out, falling back to keyword ranking")
                    raise

            query_embedding = embeddings[0]
            content_embeddings = embeddings[1:]

            # Calculate cosine similarity for each result
            for i, result in enumerate(results):
                similarity = self._cosine_similarity(query_embedding, content_embeddings[i])
                result['relevance_score'] = round(similarity, 3)

            # Sort by similarity (highest first)
            ranked = sorted(results, key=lambda x: x.get('relevance_score', 0), reverse=True)

            # Log all scores to show semantic ranking is working
            scores_summary = ", ".join([f"{r['relevance_score']:.3f}" for r in ranked[:5]])
            logger.info(f"✓ Semantic ranking complete: scores = [{scores_summary}]")
            return ranked

        except Exception as e:
            logger.warning(f"Semantic ranking failed: {e}, will use keyword ranking")
            raise

    def _cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        """
        Calculate cosine similarity between two vectors.

        Args:
            vec1: First embedding vector
            vec2: Second embedding vector

        Returns:
            Cosine similarity score (0 to 1)
        """
        import math

        if len(vec1) != len(vec2):
            raise ValueError("Vectors must have the same dimension")

        dot_product = sum(a * b for a, b in zip(vec1, vec2))
        magnitude1 = math.sqrt(sum(a * a for a in vec1))
        magnitude2 = math.sqrt(sum(b * b for b in vec2))

        if magnitude1 == 0 or magnitude2 == 0:
            return 0.0

        return dot_product / (magnitude1 * magnitude2)

    def _calculate_relevance(self, query: str, content: str) -> float:
        """
        Calculate relevance score using keyword matching (TF-IDF inspired).
        
        Args:
            query: Search query
            content: Content to score
            
        Returns:
            Relevance score between 0 and 1
        """
        if not content:
            return 0.0
        
        # Tokenize and normalize
        query_tokens = set(re.findall(r'\w+', query.lower()))
        content_lower = content.lower()
        content_tokens = re.findall(r'\w+', content_lower)
        
        if not content_tokens or not query_tokens:
            return 0.0
        
        # Calculate term frequencies
        content_counter = Counter(content_tokens)
        total_words = len(content_tokens)
        
        score = 0.0
        for token in query_tokens:
            if token in content_counter:
                # Term frequency
                tf = content_counter[token] / total_words
                
                # Position score (earlier mentions are better)
                first_position = content_lower.find(token)
                position_score = 1.0 - (first_position / len(content_lower)) if first_position != -1 else 0
                
                # Combined score with weights
                score += (tf * 10.0) + (position_score * 0.5)
        
        # Normalize by number of query terms
        normalized_score = score / len(query_tokens) if query_tokens else 0.0
        
        # Cap at 1.0
        return min(round(normalized_score, 3), 1.0)
    
    def _format_output(
        self,
        query: str,
        results: List[Dict],
        total_candidates: int,
        scraped_count: int,
        elapsed: float,
    ) -> str:
        """
        Format ranked search results into structured Tavily-style markdown.

        Args:
            query: Original search query
            results: Ranked and trimmed results
            total_candidates: Total number of ranked candidates before trimming
            scraped_count: Number of URLs successfully scraped
            elapsed: Total pipeline duration in seconds

        Returns:
            Structured markdown string containing summary + sources.
        """
        if not results:
            return (
                f"No structured content could be extracted for '{query}'. "
                "The sites returned no readable text."
            )

        header_lines = [
            f"# {query}",
            "",
            "### Summary",
            self._generate_summary(query, results),
            "",
            (
                f"_Structured {len(results)} sources "
                f"(scraped {scraped_count}, ranked {total_candidates}) "
                f"in {elapsed:.2f}s._"
            ),
            "",
            "### Sources",
            "",
        ]

        source_lines: List[str] = []
        for idx, result in enumerate(results, 1):
            title = result.get('title') or f"Source {idx}"
            url = result.get('url') or "N/A"
            relevance = result.get('relevance_score', 0.0)
            word_count = result.get('word_count', 0)
            metadata = result.get('metadata') or {}
            source_snippet = self._sanitize_snippet(metadata.get('snippet') or "")

            excerpt = self._build_excerpt(result.get('content', ""))

            source_lines.extend([
                f"#### [{title}]({url})",
                f"- **Relevance:** {relevance:.2f} | **Words scraped:** {word_count}",
            ])

            if source_snippet:
                source_lines.append(f"- **Snippet:** {source_snippet}")

            source_lines.append("")
            source_lines.append(excerpt if excerpt else "_No readable content extracted from this source._")
            source_lines.append("")

        return "\n".join(header_lines + source_lines)

    def _generate_summary(self, query: str, results: List[Dict]) -> str:
        """
        Build bullet summary from top sources.
        """
        summary_lines: List[str] = []
        for idx, result in enumerate(results[: self.summary_source_limit], 1):
            title = result.get('title') or f"Source {idx}"
            url = result.get('url') or ""
            metadata = result.get('metadata') or {}
            snippet = metadata.get('snippet') or self._extract_lead_sentence(result.get('content', ""))

            if not snippet:
                continue

            snippet = self._clean_summary_text(snippet)
            entry = f"- **{title}** — {snippet}"
            if url:
                entry += f" ([link]({url}))"
            summary_lines.append(entry)

        if not summary_lines:
            summary_lines.append(f"- Found {len(results)} sources relevant to '{query}'.")

        return "\n".join(summary_lines)

    def _build_excerpt(self, content: str) -> str:
        """
        Trim scraped content to a readable excerpt for Chainlit display.
        """
        if not content:
            return ""

        paragraphs = self._select_informative_paragraphs(content)
        if not paragraphs:
            return ""

        excerpt_text = " ".join(paragraphs)
        words = excerpt_text.split()
        if len(words) <= self.max_excerpt_words:
            return excerpt_text.strip()

        excerpt = " ".join(words[: self.max_excerpt_words])
        return excerpt.strip() + "..."

    def _extract_lead_sentence(self, content: str) -> str:
        """
        Extract a leading sentence from content for summary bullets.
        """
        if not content:
            return ""

        normalized = self._clean_summary_text(content)
        sentences = re.split(r'(?<=[.!?])\s+', normalized)
        for sentence in sentences:
            sentence = sentence.strip()
            if len(sentence) < 40:
                continue
            return textwrap.shorten(sentence, width=220, placeholder="...")

        if sentences:
            return textwrap.shorten(sentences[0], width=220, placeholder="...")
        return ""

    def _clean_summary_text(self, text: str) -> str:
        """
        Normalize whitespace and strip markdown-unfriendly artifacts.
        """
        cleaned = " ".join(text.split())
        cleaned = cleaned.replace("**", "").replace("__", "")
        return cleaned.strip()

    def _sanitize_snippet(self, snippet: str) -> str:
        """
        Clean snippet metadata to remove navigation or contact noise.
        """
        if not snippet:
            return ""

        cleaned = self._clean_summary_text(snippet)
        if not cleaned or self._is_noise_text(cleaned):
            return ""

        return textwrap.shorten(cleaned, width=220, placeholder="...")

    def _select_informative_paragraphs(self, content: str) -> List[str]:
        """
        Choose informative paragraphs while skipping boilerplate sections.
        """
        if not content:
            return []

        paragraphs = [
            self._clean_summary_text(p)
            for p in re.split(r"\n{2,}", content)
            if p and p.strip()
        ]

        informative: List[str] = []
        for para in paragraphs:
            if not para or len(para) < 40:
                continue
            if self._is_noise_text(para):
                continue
            informative.append(para)
            if len(informative) >= 3:
                break

        if not informative:
            # Fallback: take first couple non-empty paragraphs even if short
            for para in paragraphs:
                if para and len(para) >= 20:
                    informative.append(para)
                if len(informative) >= 2:
                    break

        return informative

    def _is_noise_text(self, text_value: str) -> bool:
        """
        Determine if text is mostly navigation/contact boilerplate.
        """
        if not text_value:
            return True

        lower = text_value.lower()
        noise_keywords = [
            "cookie",
            "privacy",
            "terms of use",
            "terms and conditions",
            "advertise",
            "subscribe",
            "sign in",
            "sign up",
            "login",
            "contact us",
            "toll free",
            "newsletter",
            "home |",
            "about us",
            "careers",
            "menu",
            "follow us",
            "press release",
            "advertise with us",
            "email",
            "phone",
            "whatsapp",
            "fax",
            "address",
            "copyright",
            "all rights reserved",
        ]

        if any(keyword in lower for keyword in noise_keywords):
            return True

        if lower.count("|") >= 3 or lower.count("•") >= 3:
            return True

        alpha_chars = sum(1 for c in text_value if c.isalpha())
        if alpha_chars < 10:
            return True

        alpha_ratio = alpha_chars / max(1, len(text_value))
        if alpha_ratio < 0.3:
            return True

        return False
