"""Web search and page reading tools for the voice agent.

Tools:
  - web_search: Search the internet via DuckDuckGo (no API key needed)
  - read_page: Fetch and extract text from a URL
  - screenshot_page: Open URL in browser, screenshot it, use vision model to describe
"""

import asyncio
import base64
import io
import re
import subprocess

import httpx
from loguru import logger
from PIL import Image

try:
    import mss
except ModuleNotFoundError:
    mss = None


SEARCH_URL = "https://html.duckduckgo.com/html/"
USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)
HEADERS = {"User-Agent": USER_AGENT}

VISION_MODEL = "qwen3.5:9b"
OLLAMA_BASE = "http://localhost:11434"


def _extract_text(html: str) -> str:
    """Strip HTML tags and collapse whitespace."""
    text = re.sub(r"<script[^>]*>.*?</script>", "", html, flags=re.DOTALL)
    text = re.sub(r"<style[^>]*>.*?</style>", "", text, flags=re.DOTALL)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _extract_search_results(html: str) -> list[dict]:
    """Parse DuckDuckGo HTML search results."""
    results = []
    blocks = re.findall(
        r'<a[^>]+class="result__a"[^>]*href="([^"]*)"[^>]*>(.*?)</a>.*?'
        r'<a[^>]+class="result__snippet"[^>]*>(.*?)</a>',
        html,
        re.DOTALL,
    )
    for url, title, snippet in blocks[:5]:
        clean_url = url
        if "uddg=" in url:
            match = re.search(r"uddg=([^&]+)", url)
            if match:
                clean_url = httpx.utils.unquote(match.group(1))
        results.append({
            "title": _extract_text(title),
            "url": clean_url,
            "snippet": _extract_text(snippet),
        })
    return results


async def _vision_describe(image_bytes: bytes, prompt: str) -> str:
    """Send an image to Ollama vision model and get a description."""
    buf = io.BytesIO()
    img = Image.frombytes("RGB", (0, 0), b"")  # placeholder
    # image_bytes is already a PNG
    b64 = base64.b64encode(image_bytes).decode("utf-8")

    async with httpx.AsyncClient(timeout=60) as client:
        resp = await client.post(
            f"{OLLAMA_BASE}/api/chat",
            json={
                "model": VISION_MODEL,
                "stream": False,
                "messages": [
                    {
                        "role": "user",
                        "content": prompt,
                        "images": [b64],
                    }
                ],
            },
        )
        resp.raise_for_status()
        return resp.json()["message"]["content"]


def _grab_screen_png() -> bytes:
    """Capture the screen and return PNG bytes."""
    with mss.mss() as sct:
        monitor = sct.monitors[1]
        screenshot = sct.grab(monitor)
        img = Image.frombytes("RGB", screenshot.size, screenshot.rgb)

    img.thumbnail((1024, 768), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


async def web_search(query: str) -> dict:
    """Search DuckDuckGo and return top results."""
    logger.info(f"Web search: {query}")
    try:
        async with httpx.AsyncClient(headers=HEADERS, follow_redirects=True, timeout=10) as client:
            resp = await client.post(SEARCH_URL, data={"q": query})
            resp.raise_for_status()

        results = _extract_search_results(resp.text)
        if not results:
            return {"status": "no_results", "query": query, "results": []}

        return {"status": "ok", "query": query, "results": results}
    except Exception as e:
        logger.error(f"Web search failed: {e}")
        return {"status": "error", "error": str(e)}


async def read_page(url: str) -> dict:
    """Fetch a URL and extract its text content."""
    logger.info(f"Reading page: {url}")
    try:
        async with httpx.AsyncClient(headers=HEADERS, follow_redirects=True, timeout=15) as client:
            resp = await client.get(url)
            resp.raise_for_status()

        text = _extract_text(resp.text)

        if len(text) < 100:
            return {
                "status": "insufficient_content",
                "url": url,
                "content": text,
                "hint": "Page content too short or could not be parsed. "
                        "Use screenshot_page to visually capture this page instead.",
            }

        return {"status": "ok", "url": url, "content": text[:3000]}
    except Exception as e:
        logger.error(f"Read page failed: {e}")
        return {
            "status": "error",
            "url": url,
            "error": str(e),
            "hint": "Could not fetch page. Use screenshot_page to visually capture it instead.",
        }


async def screenshot_page(url: str, question: str) -> dict:
    """Open URL in default browser, screenshot, and analyze with vision model."""
    logger.info(f"Screenshot page: {url}")
    try:
        if mss is None:
            return {"status": "error", "error": "mss not installed"}

        await asyncio.to_thread(subprocess.run, ["open", url], check=True)
        await asyncio.sleep(3)

        png_bytes = await asyncio.to_thread(_grab_screen_png)

        prompt = (
            f"Look at this screenshot of a web page. "
            f"Extract the information relevant to this question: {question}. "
            f"Be concise and factual."
        )
        description = await _vision_describe(png_bytes, prompt)
        logger.info(f"Vision description: {description[:200]}")

        return {
            "status": "ok",
            "url": url,
            "content": description,
        }
    except Exception as e:
        logger.error(f"Screenshot page failed: {e}")
        return {"status": "error", "url": url, "error": str(e)}
