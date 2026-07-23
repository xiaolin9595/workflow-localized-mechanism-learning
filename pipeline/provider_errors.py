"""Provider/runtime error classification shared by training and eval runners."""

from __future__ import annotations


_PROVIDER_RETRYABLE_MARKERS = (
    "connection error",
    "request timed out",
    "executor_timeout_after_",
    "xunfei request failed",
    "websocket",
    "unexpected eof",
    "temporarily unavailable",
    "rate limit",
    "too many requests",
    "server disconnected",
    "peer closed connection",
    "incomplete chunked read",
    "remote protocol",
    "incomplete message body",
)

_PROVIDER_QUOTA_MARKERS = (
    "rate_limit_reached_error",
    "usage limit",
    "quota",
    "insufficient quota",
    "billing",
)

_PROVIDER_CAPACITY_MARKERS = (
    "notenoughcverror",
    "code: 11210",
)


def is_provider_retryable_error(message: str) -> bool:
    """Return true for transient provider/runtime errors."""
    text = (message or "").lower()
    return any(marker in text for marker in _PROVIDER_RETRYABLE_MARKERS)


def provider_blocked_reason(message: str) -> str:
    """Return a blocking provider reason, or empty string when not blocked."""
    text = (message or "").lower()
    if any(marker in text for marker in _PROVIDER_QUOTA_MARKERS):
        return "provider_quota_exhausted"
    if any(marker in text for marker in _PROVIDER_CAPACITY_MARKERS):
        return "provider_capacity_exhausted"
    return ""
