"""Wave 3.2: Salted PBKDF2 passwords + HMAC-SHA256 JWT authentication & tenant extraction."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import time
from typing import Any

from fastapi import Header, HTTPException

from src.config import get_setting

_FALLBACK_DEV_SECRET = "aura-local-dev-jwt-secret-change-in-production"


def _jwt_secret() -> bytes:
    raw = get_setting("AURA_JWT_SECRET", "") or get_setting("AURA_API_KEY", "") or _FALLBACK_DEV_SECRET
    return raw.encode("utf-8")


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(txt: str) -> bytes:
    pad = "=" * (-len(txt) % 4)
    return base64.urlsafe_b64decode(txt + pad)


def hash_password(password: str, salt: str | None = None) -> str:
    """Create salted PBKDF2-HMAC-SHA256 digest (`pbkdf2_sha256$<salt>$<hex>`)."""
    use_salt = salt or secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), use_salt.encode("utf-8"), 120_000)
    return f"pbkdf2_sha256${use_salt}${dk.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        algo, salt, digest_hex = stored_hash.split("$", 2)
        if algo != "pbkdf2_sha256":
            return False
        candidate = hash_password(password, salt=salt)
        return hmac.compare_digest(candidate, stored_hash)
    except Exception:
        return False


def create_access_token(
    user_id: str,
    username: str,
    ttl_seconds: int | None = None,
) -> str:
    """Issue an HMAC-SHA256 signed JWT for multi-tenant isolation."""
    ttl_raw = get_setting("AURA_JWT_TTL_SECONDS", "86400")
    ttl = ttl_seconds or (int(ttl_raw) if ttl_raw.isdigit() else 86400)
    now = int(time.time())
    header = _b64url_encode(json.dumps({"alg": "HS256", "typ": "JWT"}, separators=(",", ":")).encode("utf-8"))
    payload = _b64url_encode(
        json.dumps(
            {"sub": user_id, "username": username, "iat": now, "exp": now + max(60, ttl)},
            separators=(",", ":"),
        ).encode("utf-8")
    )
    signing_input = f"{header}.{payload}".encode("ascii")
    sig = hmac.new(_jwt_secret(), signing_input, hashlib.sha256).digest()
    return f"{header}.{payload}.{_b64url_encode(sig)}"


def decode_access_token(token: str) -> dict[str, Any] | None:
    """Verify HMAC-SHA256 signature and expiration cleanly; return payload dict or None."""
    try:
        parts = token.split(".")
        if len(parts) != 3:
            return None
        header_b64, payload_b64, sig_b64 = parts
        signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
        expected_sig = _b64url_encode(hmac.new(_jwt_secret(), signing_input, hashlib.sha256).digest())
        if not hmac.compare_digest(sig_b64, expected_sig):
            return None
        payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
        if int(payload.get("exp", 0)) < int(time.time()):
            return None
        return payload
    except Exception:
        return None


def resolve_user_id_from_headers(authorization: str | None = None) -> str | None:
    """Extract authenticated user_id from Bearer JWT if present and valid."""
    if not authorization or not authorization.startswith("Bearer "):
        return None
    token = authorization[7:].strip()
    if not token:
        return None
    payload = decode_access_token(token)
    if payload and payload.get("sub"):
        return str(payload["sub"])
    return None


async def get_optional_user_id(authorization: str | None = Header(default=None)) -> str:
    """Returns JWT `user_id` when authenticated, or `'default'` in single-user mode.

    Raises 401 if AURA_REQUIRE_AUTH=true and no valid JWT is provided, OR if a malformed Bearer token is passed.
    """
    require_auth = get_setting("AURA_REQUIRE_AUTH", "false").lower() == "true"
    if authorization and authorization.startswith("Bearer "):
        token = authorization[7:].strip()
        # Allow API key in Authorization header when AURA_API_KEY is configured for single-tenant server clients
        api_key = get_setting("AURA_API_KEY", "")
        if api_key and hmac.compare_digest(token, api_key):
            return "default"
        payload = decode_access_token(token)
        if not payload or not payload.get("sub"):
            raise HTTPException(status_code=401, detail="Invalid or expired JWT access token")
        return str(payload["sub"])

    if require_auth:
        raise HTTPException(status_code=401, detail="Authentication required (Bearer JWT missing)")
    return "default"
