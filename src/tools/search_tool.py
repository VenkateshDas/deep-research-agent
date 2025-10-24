"""
Unified Search Tool that combines:
1. URL aggregation via SearXNG
2. Web scraping with lightweight HTTP fetching
3. Content conversion to Markdown using Markitdown
4. Relevance ranking
"""
import asyncio
from collections import Counter
from pathlib import Path
import re
import tempfile
import textwrap
from typing import Any, Callable, Dict, List, Optional, Tuple

import httpx
from bs4 import BeautifulSoup
from bs4.element import Comment
from markitdown import MarkItDown
from agno.tools import Toolkit
from utils.logger import setup_logger

logger = setup_logger("search_tool")


class SearchTool(Toolkit):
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
        max_concurrent_scrapes: int = 5,
        request_timeout: float = 12.0,
        max_content_bytes: int = 1_500_000,
        user_agent: Optional[str] = None,
        summary_source_limit: int = 3,
        max_excerpt_words: int = 250,
        summary_llm_config: Optional[Dict[str, str]] = None,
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
        """
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop and loop.is_running():
            new_loop = asyncio.new_event_loop()
            try:
                asyncio.set_event_loop(new_loop)
                return new_loop.run_until_complete(coro)
            finally:
                try:
                    new_loop.run_until_complete(new_loop.shutdown_asyncgens())
                except Exception:
                    pass
                asyncio.set_event_loop(None)
                new_loop.close()

        return asyncio.run(coro)
        
    def search(self, query: str, max_results: Optional[int] = None) -> str:
        """
        Perform comprehensive web search with scraping and ranking.

        This tool executes the complete search pipeline:
        1. Queries SearXNG to get relevant URLs
        2. Fetches and sanitizes content via lightweight HTTP requests
        3. Converts HTML to LLM-friendly Markdown using Markitdown
        4. Ranks results by relevance to the query
        5. Returns formatted text summary of results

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
            # Step 1: Get URLs from SearXNG (overfetch to allow for scraping failures)
            urls = self._search_urls(sanitized_query, expanded_fetch_limit)

            if not urls:
                logger.warning(f"No URLs found for query: {sanitized_query}")
                return (
                    f"No search results found for '{sanitized_query}'. "
                    f"The search engine may be unavailable or the query returned no results."
                )

            logger.info(f"Found {len(urls)} candidate URLs to scrape")

            # Step 2: Scrape and convert content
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

            # Step 3: Rank by relevance
            ranked_results = self._rank_results(sanitized_query, successful_scrapes)
            selected_results = ranked_results[:max_results]

            elapsed = time.time() - start_time

            # Step 4: Format output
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
        Scrape multiple URLs concurrently using lightweight HTTP requests.
        
        Args:
            urls: List of URL dicts
            
        Returns:
            List of scraped content dicts
        """
        semaphore = asyncio.Semaphore(self.max_concurrent_scrapes)
        limits = httpx.Limits(
            max_connections=self.max_concurrent_scrapes * 2,
            max_keepalive_connections=self.max_concurrent_scrapes,
        )
        timeout = httpx.Timeout(
            connect=self.request_timeout,
            read=self.request_timeout,
            write=self.request_timeout,
            pool=self.request_timeout,
        )
        
        async with httpx.AsyncClient(
            headers=self._http_headers,
            timeout=timeout,
            limits=limits,
            follow_redirects=True,
            max_redirects=5,
        ) as client:
            async def scrape_with_semaphore(url_dict: Dict[str, str]) -> Dict:
                async with semaphore:
                    return await self._scrape_url(client, url_dict)
            
            tasks = [scrape_with_semaphore(url_dict) for url_dict in urls]
            results = await asyncio.gather(*tasks, return_exceptions=True)
        
        processed_results = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                url_value = urls[i].get('url', 'unknown')
                logger.error(f"Scraping failed for {url_value}: {result}")
                processed_results.append({
                    'url': url_value,
                    'status': 'error',
                    'content': '',
                    'error': str(result),
                })
            else:
                processed_results.append(result)
        
        return processed_results
    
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
        """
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
            async for chunk in response.aiter_bytes():
                if not chunk:
                    continue
                buffer.extend(chunk)
                if len(buffer) > self.max_content_bytes:
                    raise ValueError("Content exceeded configured size limit")
            
            encoding = response.charset_encoding or response.encoding or "utf-8"
            html = buffer.decode(encoding, errors="ignore")
            final_url = str(response.url)
        
        return html, final_url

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
        
        Args:
            query: Original search query
            results: List of scraped content dicts
            
        Returns:
            Sorted list with relevance scores
        """
        logger.debug(f"Ranking {len(results)} results for query: {query}")
        
        for result in results:
            content = result.get('content', '')
            result['relevance_score'] = self._calculate_relevance(query, content)
        
        # Sort by relevance score (highest first)
        ranked = sorted(results, key=lambda x: x.get('relevance_score', 0), reverse=True)
        
        return ranked
    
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
