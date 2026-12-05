"""Privacy utilities: PII redaction and sensitive-data guards for memory & training exports."""

from __future__ import annotations

import re

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_RE = re.compile(r"(?<!\d)(?:\+?\d{1,3}[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}(?!\d)")
API_KEY_RE = re.compile(r"\b(?:sk-[A-Za-z0-9_-]{12,}|AIza[0-9A-Za-z_-]{20,}|ghp_[A-Za-z0-9]{20,})\b")
CARD_OR_ID_RE = re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b|\b\d{3}-\d{2}-\d{4}\b")

SENSITIVE_KEYWORDS = {
    "password", "passcode", "pin code", "credit card", "cvv", "ssn", "social security",
    "bank account", "routing number", "secret key", "api key", "private key",
}


def redact_pii(text: str) -> str:
    """Scrub emails, phone numbers, API keys, and card/SSN patterns before storage or export."""
    cleaned = API_KEY_RE.sub("[REDACTED_KEY]", text)
    cleaned = EMAIL_RE.sub("[REDACTED_EMAIL]", cleaned)
    cleaned = CARD_OR_ID_RE.sub("[REDACTED_ID]", cleaned)
    cleaned = PHONE_RE.sub("[REDACTED_PHONE]", cleaned)
    return cleaned


def contains_sensitive_secret(text: str) -> bool:
    lower = text.lower()
    if any(k in lower for k in SENSITIVE_KEYWORDS):
        return True
    if API_KEY_RE.search(text) or CARD_OR_ID_RE.search(text):
        return True
    return False
