import httpx2 as httpx
from openai import RateLimitError


def fake_rate_limit(retry_after: str | None = None) -> RateLimitError:
    """Build a RateLimitError like the SDK does on an HTTP 429."""
    headers = {"retry-after": retry_after} if retry_after else {}
    request = httpx.Request("POST", "https://example.test/v1/chat/completions")
    response = httpx.Response(429, headers=headers, request=request)
    return RateLimitError("Rate limit reached", response=response, body=None)