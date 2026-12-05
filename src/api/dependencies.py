import logging
import os
import secrets
from typing import Optional

from dotenv import load_dotenv
from fastapi import Header, HTTPException, Security
from fastapi.security import APIKeyHeader

from src.config import INTERNAL_BYPASS_TOKEN

load_dotenv()

logger = logging.getLogger("api.auth")

ADMIN_API_KEY = os.getenv("ADMIN_API_KEY", "").strip()
USER_API_KEY = os.getenv("USER_API_KEY", "").strip()
INTERNAL_TOKEN = os.getenv("INTERNAL_BYPASS_TOKEN", INTERNAL_BYPASS_TOKEN).strip()
ALLOW_ANONYMOUS_API = os.getenv("ALLOW_ANONYMOUS_API", "true").strip().lower() in ("1", "true", "yes")

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def is_valid_internal_token(token: Optional[str]) -> bool:
    """Constant-time validation of internal service-to-service bypass token (from jea_backend)."""
    effective_token = os.getenv("INTERNAL_BYPASS_TOKEN", INTERNAL_TOKEN).strip()
    if not effective_token or not token:
        return False
    token_str = str(token).strip()
    return secrets.compare_digest(token_str, effective_token)


def is_trusted_backend_caller(auth_caller: Optional[str]) -> bool:
    """Return True when the caller authenticated as the trusted backend or an admin."""
    if not auth_caller or not isinstance(auth_caller, str):
        return False
    if auth_caller == "internal-backend":
        return True
    if ADMIN_API_KEY and secrets.compare_digest(auth_caller, ADMIN_API_KEY):
        return True
    return False


def verify_admin_key(
    key: Optional[str] = Security(api_key_header),
    x_internal_token: Optional[str] = Header(None, alias="x-internal-token"),
) -> str:
    # 1. Allow authenticated internal backend bypass
    if is_valid_internal_token(x_internal_token):
        return "internal-backend"

    # 2. Check admin API key
    if not ADMIN_API_KEY:
        from src.monitoring.audit_logger import audit_log
        audit_log("auth.admin_unconfigured", category="auth", severity="critical", outcome="denied")
        raise HTTPException(status_code=500, detail="ADMIN_API_KEY not configured on server")
    if not key or not secrets.compare_digest(key, ADMIN_API_KEY):
        from src.monitoring.audit_logger import audit_log
        audit_log("auth.admin_denied", category="auth", severity="warning", outcome="denied")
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
        allow_anon = os.getenv("ALLOW_ANONYMOUS_API", "true" if ALLOW_ANONYMOUS_API else "false").strip().lower() in ("1", "true", "yes")
        if not allow_anon:
            raise HTTPException(status_code=500, detail="API keys not configured on server")
        logger.warning("USER_API_KEY and ADMIN_API_KEY are unset; serving request anonymously.")
        return key or "anonymous"
    if not key or not any(secrets.compare_digest(key, k) for k in valid_keys):
        from src.monitoring.audit_logger import audit_log
        audit_log("auth.user_denied", category="auth", severity="warning", outcome="denied")
        raise HTTPException(status_code=403, detail="Invalid or missing API key")
    return key
