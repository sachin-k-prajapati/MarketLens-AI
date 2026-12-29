"""Only the signed main-branch workflow may invoke the archive verification job."""

import os
from functools import lru_cache
import hashlib

import jwt
from flask import Blueprint, request

from jobs import update
from providers import DelayedNSE, eligible
from store import now
from market import STOCKS
from predictor import load_artifacts
from store import quota

scheduler = Blueprint("scheduler", __name__)
ISSUER = "https://token.actions.githubusercontent.com"
AUDIENCE = "https://marketlens-ai-sachin.onrender.com/internal/refresh"
REPO = "sachin-k-prajapati/MarketLens-AI"
REF = "refs/heads/main"
WORKFLOW = REPO + "/.github/workflows/refresh.yml@" + REF
KEYS = jwt.PyJWKClient(ISSUER + "/.well-known/jwks", timeout=5)


@lru_cache(maxsize=1)
def artifacts():
    return load_artifacts()


def verify(token):
    if not token or len(token) > 8192 or token.count(".") != 2:
        return False
    try:
        key = KEYS.get_signing_key_from_jwt(token)
        claims = jwt.decode(
            token,
            key.key,
            algorithms=["RS256"],
            issuer=ISSUER,
            audience=AUDIENCE,
            options={"require": ["exp", "iat", "nbf", "jti"]},
        )
    except (jwt.PyJWTError, ValueError, TypeError, OSError):
        return False
    return (
        claims.get("repository_id") == "974059422"
        and claims.get("repository") == REPO
        and claims.get("ref") == REF
        and claims.get("workflow_ref") == WORKFLOW
        and claims.get("event_name") in {"schedule", "workflow_dispatch", "push"}
    )


@scheduler.post("/internal/refresh/<symbol>")
def refresh(symbol):
    if (
        os.getenv("PRODUCTION") != "1"
        or os.getenv("DATA_MODE", "archive") == "personal"
    ):
        return {"error": "Unavailable"}, 404
    token = request.headers.get("Authorization", "").removeprefix("Bearer ")
    if not verify(token):
        return {"error": "Unauthorized"}, 401
    if symbol not in STOCKS:
        return {"error": "Unknown stock"}, 400
    digest = hashlib.sha256(token.encode()).hexdigest()
    if not quota("refresh:" + digest + ":" + symbol, 3600, 1):
        return {"error": "Already submitted"}, 429
    records = request.get_json() if request.is_json else []
    try:
        cutoff = update(symbol, artifacts(), DelayedNSE(records))
    except (ValueError, TypeError, IndexError, KeyError):
        return {"error": "Invalid delayed data"}, 400
    return {
        "symbol": symbol,
        "verified": True,
        "cutoff": cutoff,
        "eligible": str(eligible(now())),
    }
