"""
http_client.py — ONE shared async HTTP client for every tool.

Creating a client loads SSL certificates, which is slow BLOCKING work (~0.2s).
If every tool made its own client, that blocking would freeze the event loop
and tools would start one by one (we measured 0.00s, 0.25s, 0.46s in Stage 2).
Sharing one client also reuses open connections (faster).

It lives in its own module so any tool file can import it without circular imports.
"""

import httpx

# A generic, honest User-Agent. Some sites block requests without one.
USER_AGENT = "Mozilla/5.0 (compatible; LearningResearchAgent/1.0)"

_http: httpx.AsyncClient | None = None


def get_client() -> httpx.AsyncClient:
    global _http
    if _http is None:
        _http = httpx.AsyncClient(timeout=10, headers={"User-Agent": USER_AGENT})
    return _http


async def close_http():
    """Call once when the program ends, to close network connections cleanly."""
    global _http
    if _http is not None:
        await _http.aclose()
        _http = None
