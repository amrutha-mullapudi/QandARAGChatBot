"""
Web Crawler Module
Fetches and extracts content from websites
"""
import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse
from typing import List, Dict, Set
import logging
from config.settings import CRAWLER_TIMEOUT, CRAWLER_USER_AGENT, MAX_PAGES_PER_DOMAIN

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class WebCrawler:
    """
    Crawls websites and extracts text content
    """
    
    def __init__(self, timeout: int = CRAWLER_TIMEOUT, user_agent: str = CRAWLER_USER_AGENT):
        """
        Initialize crawler
        
        Args:
            timeout: Request timeout in seconds
            user_agent: User agent string for requests
        """
        self.timeout = timeout
        self.headers = {"User-Agent": user_agent}
        self.visited_urls: Set[str] = set()
        self.max_pages = MAX_PAGES_PER_DOMAIN
    
    def extract_text_from_html(self, html: str) -> str:
        """
        Extract text content from HTML
        
        Args:
            html: HTML content as string
            
        Returns:
            Extracted text
        """
        soup = BeautifulSoup(html, "html.parser")
        
        # Remove script and style elements
        for script in soup(["script", "style", "meta", "noscript"]):
            script.decompose()
        
        # Get text
        text = soup.get_text(separator="\n", strip=True)
        return text
    
    def is_valid_url(self, url: str, base_domain: str) -> bool:
        """
        Check if URL is valid and belongs to the same domain
        
        Args:
            url: URL to check
            base_domain: Base domain to match
            
        Returns:
            True if URL is valid and belongs to base domain
        """
        try:
            parsed = urlparse(url)
            url_domain = parsed.netloc.replace("www.", "")
            base = base_domain.replace("www.", "")
            
            # Check if domain matches and not external
            return url_domain == base and parsed.scheme in ["http", "https"]
        except Exception as e:
            logger.warning(f"Error validating URL {url}: {e}")
            return False
    
    def fetch_page(self, url: str) -> Dict[str, str]:
        """
        Fetch a single page and extract content
        
        Args:
            url: Page URL
            
        Returns:
            Dictionary with url and content
        """
        try:
            logger.info(f"Fetching: {url}")
            response = requests.get(url, headers=self.headers, timeout=self.timeout)
            response.raise_for_status()
            
            text_content = self.extract_text_from_html(response.text)
            
            return {
                "url": url,
                "content": text_content,
                "status": "success"
            }
        except requests.Timeout:
            logger.error(f"Timeout fetching {url}")
            return {"url": url, "content": "", "status": "timeout"}
        except requests.RequestException as e:
            logger.error(f"Error fetching {url}: {e}")
            return {"url": url, "content": "", "status": "error"}
        except Exception as e:
            logger.error(f"Unexpected error fetching {url}: {e}")
            return {"url": url, "content": "", "status": "error"}
    
    def get_links_from_page(self, html: str, base_url: str) -> List[str]:
        """
        Extract all links from a page
        
        Args:
            html: HTML content
            base_url: Base URL for resolving relative links
            
        Returns:
            List of absolute URLs
        """
        soup = BeautifulSoup(html, "html.parser")
        links = []
        
        for link in soup.find_all("a", href=True):
            try:
                absolute_url = urljoin(base_url, link["href"])
                # Remove fragments
                absolute_url = absolute_url.split("#")[0]
                
                if absolute_url not in self.visited_urls:
                    links.append(absolute_url)
            except Exception as e:
                logger.warning(f"Error processing link: {e}")
                continue
        
        return links
    
    def crawl_website(self, start_url: str, max_pages: int = None) -> List[Dict[str, str]]:
        """
        Crawl a website starting from a URL
        
        Args:
            start_url: Starting URL
            max_pages: Maximum pages to crawl (default: MAX_PAGES_PER_DOMAIN)
            
        Returns:
            List of crawled pages with content
        """
        if max_pages is None:
            max_pages = self.max_pages
        
        self.visited_urls.clear()
        pages = []
        to_visit = [start_url]
        base_domain = urlparse(start_url).netloc
        
        while to_visit and len(pages) < max_pages:
            current_url = to_visit.pop(0)
            
            if current_url in self.visited_urls:
                continue
            
            self.visited_urls.add(current_url)
            
            # Fetch the page
            page_data = self.fetch_page(current_url)
            
            if page_data["status"] == "success" and page_data["content"]:
                pages.append(page_data)
                logger.info(f"✓ Crawled {len(pages)}/{max_pages}")
                
                # Extract links for further crawling
                try:
                    response = requests.get(
                        current_url, 
                        headers=self.headers, 
                        timeout=self.timeout
                    )
                    new_links = self.get_links_from_page(response.text, current_url)
                    
                    # Filter and add valid links
                    for link in new_links:
                        if (self.is_valid_url(link, base_domain) and 
                            link not in self.visited_urls and 
                            link not in to_visit and
                            len(pages) + len(to_visit) < max_pages):
                            to_visit.append(link)
                except Exception as e:
                    logger.warning(f"Error extracting links from {current_url}: {e}")
        
        logger.info(f"✓ Crawling complete. Total pages: {len(pages)}")
        return pages
    
    def crawl_multiple_websites(self, urls: List[str]) -> List[Dict[str, str]]:
        """
        Crawl multiple websites
        
        Args:
            urls: List of website URLs
            
        Returns:
            List of all crawled pages
        """
        all_pages = []
        
        for url in urls:
            logger.info(f"\n{'='*60}")
            logger.info(f"Starting crawl for: {url}")
            logger.info(f"{'='*60}")
            
            pages = self.crawl_website(url)
            all_pages.extend(pages)
            
            logger.info(f"Crawled {len(pages)} pages from {url}")
        
        return all_pages


def crawl_websites(urls: List[str]) -> List[Dict[str, str]]:
    """
    Convenience function to crawl websites
    
    Args:
        urls: List of website URLs
        
    Returns:
        List of crawled pages
    """
    crawler = WebCrawler()
    return crawler.crawl_multiple_websites(urls)
