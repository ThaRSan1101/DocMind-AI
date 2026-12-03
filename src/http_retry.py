"""Shared bounded HTTP retry helpers for Gemini and Qdrant REST calls."""

import time
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

RETRYABLE_STATUS_CODES = frozenset({429, 503})
NON_RETRYABLE_AUTH_CODES = frozenset({401, 403})


def parse_retry_after(headers, max_wait=15.0):
    """Parse a numeric Retry-After header in seconds, clamped to [0, max_wait]."""
    if not headers:
        return None
    raw = headers.get("Retry-After")
    if raw is None:
        return None
    try:
        seconds = float(str(raw).strip())
    except (TypeError, ValueError):
        return None
    if seconds < 0:
        return 0.0
    return min(seconds, max_wait)


def compute_backoff(attempt, headers=None, base_delay=1.0, max_delay=8.0, max_retry_after=15.0):
    """Return delay in seconds using Retry-After when present, else exponential backoff."""
    retry_after = parse_retry_after(headers, max_wait=max_retry_after)
    if retry_after is not None:
        return retry_after
    return min(base_delay * (2 ** attempt), max_delay)


def urlopen_with_retry(
    request,
    timeout=60,
    max_retries=2,
    base_delay=1.0,
    max_delay=8.0,
    retry_url_errors=0,
    sleep_fn=None,
    open_fn=None,
):
    """Execute ``open_fn(request, timeout=timeout)`` with bounded retries on 429/503.

    401/403 authorization errors and 400/404 client errors are never retried.
    """
    sleeper = sleep_fn or time.sleep
    opener = open_fn or urlopen
    url_attempts = 0
    for attempt in range(max_retries + 1):
        try:
            return opener(request, timeout=timeout)
        except HTTPError as error:
            if (
                error.code in RETRYABLE_STATUS_CODES
                and error.code not in NON_RETRYABLE_AUTH_CODES
                and attempt < max_retries
            ):
                delay = compute_backoff(
                    attempt,
                    headers=getattr(error, "headers", None),
                    base_delay=base_delay,
                    max_delay=max_delay,
                )
                error.close()
                if delay > 0:
                    sleeper(delay)
                continue
            raise
        except URLError:
            if url_attempts < retry_url_errors:
                url_attempts += 1
                delay = compute_backoff(
                    url_attempts - 1,
                    base_delay=min(base_delay, 0.5),
                    max_delay=max_delay,
                )
                if delay > 0:
                    sleeper(delay)
                continue
            raise
