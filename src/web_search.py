"""
Web search module for RAG enhancement.
Uses privacy-focused search engines.
"""

from typing import List, Dict, Optional
import requests
from bs4 import BeautifulSoup
import re


class WebSearcher:
    """Privacy-focused web search for RAG enhancement."""

    def __init__(self, search_engine: str = "duckduckgo"):
        """
        Initialize web searcher.

        Args:
            search_engine: "duckduckgo" or "searxng" (requires local instance)
        """
        self.search_engine = search_engine
        self.searxng_url = "http://localhost:8888"  # Default SearXNG URL

    def search_duckduckgo(self, query: str, num_results: int = 5) -> List[Dict]:
        """
        Search using DuckDuckGo (privacy-focused).

        Note: Uses HTML scraping as DDG doesn't have official API.
        """
        try:
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
            }

            # DuckDuckGo HTML search
            url = f"https://html.duckduckgo.com/html/?q={requests.utils.quote(query)}"
            response = requests.get(url, headers=headers, timeout=10)
            response.raise_for_status()

            soup = BeautifulSoup(response.text, 'html.parser')
            results = []

            # Parse results
            for result in soup.find_all('div', class_='result')[:num_results]:
                try:
                    title_elem = result.find('a', class_='result__a')
                    snippet_elem = result.find('a', class_='result__snippet')

                    if title_elem:
                        title = title_elem.get_text(strip=True)
                        link = title_elem.get('href', '')
                        snippet = snippet_elem.get_text(strip=True) if snippet_elem else ""

                        results.append({
                            'title': title,
                            'url': link,
                            'snippet': snippet
                        })
                except Exception as e:
                    continue

            return results

        except Exception as e:
            print(f"DuckDuckGo search error: {e}")
            return []

    def search_searxng(self, query: str, num_results: int = 5) -> List[Dict]:
        """
        Search using local SearXNG instance.

        Requires SearXNG running locally.
        Install: docker run -d -p 8888:8080 searxng/searxng
        """
        try:
            params = {
                'q': query,
                'format': 'json',
                'categories': 'general'
            }

            response = requests.get(
                f"{self.searxng_url}/search",
                params=params,
                timeout=10
            )
            response.raise_for_status()

            data = response.json()
            results = []

            for item in data.get('results', [])[:num_results]:
                results.append({
                    'title': item.get('title', ''),
                    'url': item.get('url', ''),
                    'snippet': item.get('content', '')
                })

            return results

        except Exception as e:
            print(f"SearXNG search error: {e}")
            return []

    def search(self, query: str, num_results: int = 5) -> List[Dict]:
        """
        Search using configured search engine.
        """
        if self.search_engine == "searxng":
            return self.search_searxng(query, num_results)
        else:
            return self.search_duckduckgo(query, num_results)

    def fetch_page_content(self, url: str, max_chars: int = 5000) -> str:
        """
        Fetch and extract text content from a URL.

        Args:
            url: URL to fetch
            max_chars: Maximum characters to return
        """
        try:
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
            }

            response = requests.get(url, headers=headers, timeout=10)
            response.raise_for_status()

            soup = BeautifulSoup(response.text, 'html.parser')

            # Remove script and style elements
            for script in soup(["script", "style", "nav", "footer", "header"]):
                script.decompose()

            # Get text
            text = soup.get_text()

            # Clean up whitespace
            lines = (line.strip() for line in text.splitlines())
            chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
            text = ' '.join(chunk for chunk in chunks if chunk)

            return text[:max_chars]

        except Exception as e:
            print(f"Error fetching {url}: {e}")
            return ""

    def search_and_summarize(self, query: str, num_results: int = 3) -> str:
        """
        Search and create a summary of results for RAG context.
        """
        results = self.search(query, num_results)

        if not results:
            return "No web search results found."

        summary = f"Web search results for '{query}':\n\n"

        for i, result in enumerate(results, 1):
            summary += f"{i}. {result['title']}\n"
            summary += f"   URL: {result['url']}\n"
            if result['snippet']:
                summary += f"   {result['snippet']}\n"
            summary += "\n"

        return summary

    def is_available(self) -> bool:
        """Check if the search engine is available."""
        if self.search_engine == "searxng":
            try:
                response = requests.get(self.searxng_url, timeout=3)
                return response.status_code == 200
            except:
                return False
        return True  # DuckDuckGo is always available (assuming internet)


if __name__ == "__main__":
    # Test the searcher
    searcher = WebSearcher("duckduckgo")

    print("Testing DuckDuckGo search...")
    results = searcher.search("Python programming", num_results=3)

    for i, result in enumerate(results, 1):
        print(f"\n{i}. {result['title']}")
        print(f"   {result['url']}")
        print(f"   {result['snippet'][:100]}...")
