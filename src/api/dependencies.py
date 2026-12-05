import os
import secrets
from typing import Optional

from dotenv import load_dotenv
from fastapi import Header, HTTPException, Security
from fastapi.security import APIKeyHeader

load_dotenv()

ADMIN_API_KEY = os.getenv("ADMIN_API_KEY", "").strip()
USER_API_KEY = os.getenv("USER_API_KEY", "").strip()
# Inbound service-to-service token. There is no built-in default: a default that is in the
# source code is a password everybody knows. Unset means this way in is closed.
INTERNAL_TOKEN = os.getenv("INTERNAL_BYPASS_TOKEN", "").strip()

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def insecure_dev_allowed() -> bool:
    """True only when ``ALLOW_INSECURE_DEV`` is switched on (local testing).

    Every check that needs a secret refuses to run without it unless this is on, so a
    server started without its keys is closed, not open.
    """
    return os.getenv("ALLOW_INSECURE_DEV", "").strip().lower() in {"1", "true", "yes", "on"}


def is_valid_internal_token(token: Optional[str]) -> bool:
    """Constant-time validation of internal service-to-service bypass token (from jea_backend)."""
    if not INTERNAL_TOKEN or not token:
        return False
    token_str = str(token).strip()
    return secrets.compare_digest(token_str, INTERNAL_TOKEN)


def verify_admin_key(
    key: Optional[str] = Security(api_key_header),
    x_internal_token: Optional[str] = Header(None, alias="x-internal-token"),
) -> str:
    # 1. Allow authenticated internal backend bypass
    if is_valid_internal_token(x_internal_token):
        return "internal-backend"

    # 2. Check admin API key
    if not ADMIN_API_KEY:
        raise HTTPException(status_code=500, detail="ADMIN_API_KEY not configured on server")
    if not key or not secrets.compare_digest(key, ADMIN_API_KEY):
        raise HTTPException(status_code=403, detail="Invalid or missing Admin API key")
    return key


def verify_user_key(
    key: Optional[str] = Security(api_key_header),
    x_internal_token: Optional[str] = Header(None, alias="x-internal-token"),
) -> str:
    # 1. Allow authenticated internal backend bypass
    if is_valid_internal_token(x_internal_token):
        return "internal-backend"

    # 2. Check user/admin API key
    valid_keys = [k for k in (USER_API_KEY, ADMIN_API_KEY) if k]
    if not valid_keys:
        if insecure_dev_allowed():
            return key or "anonymous"
        raise HTTPException(status_code=503, detail="API keys are not configured on the server")
    if not key or not any(secrets.compare_digest(key, k) for k in valid_keys):
        raise HTTPException(status_code=403, detail="Invalid or missing API key")
    return key
