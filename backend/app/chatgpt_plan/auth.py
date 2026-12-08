"""Sign in with ChatGPT for an open-source, locally hosted app: login, token store, refresh.

Follows OpenAI's "ChatGPT plan usage" docs (developers.openai.com/siwc): a public
PKCE client with no secret, registered on first sign-in through
``client_id=dynamic_agent_client``. Tokens live in one file under the user's
profile and are never printed or logged.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import secrets
import tempfile
import threading
import time
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple
from urllib.parse import parse_qs, urlencode, urlsplit

import httpx

ISSUER = "https://auth.openai.com"
AUTHORIZE_URL = f"{ISSUER}/api/accounts/authorize"
TOKEN_URL = f"{ISSUER}/api/accounts/oauth/token"
DISCOVERY_URL = f"{ISSUER}/.well-known/openid-configuration"
RESOURCE = "https://api.openai.com/v1"
REGISTRATION_CLIENT_ID = "dynamic_agent_client"
AGENT_NAME = "MiroFish"
PLAN_SCOPE = "chatgpt.tokens.use.direct"
SCOPE = f"openid profile email offline_access resource.invoke {PLAN_SCOPE}"
CALLBACK_PATH = "/auth/callback"
CALLBACK_PORT = 1455
DEFAULT_PATH = Path.home() / ".mirofish" / "chatgpt_plan.json"

# Refresh this long before expiry so a request never starts on a token about to lapse.
EXPIRY_MARGIN_S = 180
LOGIN_TIMEOUT_S = 300
TOKEN_FIELDS = ("access_token", "refresh_token", "expires_at", "scopes")
# Refresh error codes that mean the saved refresh token can never work again.
DEAD_SESSION_CODES = {
    "invalid_grant",
    "invalid_refresh_token",
    "token_expired",
    "refresh_token_expired",
    "refresh_token_invalidated",
    "refresh_token_reused",
}


class AuthError(Exception):
    """Sign-in is missing, was declined, or can no longer be renewed."""


class StateMismatch(AuthError):
    """A callback that does not belong to the pending sign-in attempt."""




def _error_code(response: httpx.Response) -> str:
    try:
        error = response.json().get("error")
    except (ValueError, AttributeError):
        return ""
    if isinstance(error, dict):
        return str(error.get("code") or error.get("type") or "")
    return str(error or "")


def _b64url(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()


def _id_token_claims(id_token: str, client_id: str, nonce: str) -> Dict[str, Any]:
    """Check the ID token's claims and return them.

    shortcut: the signature is not verified. The token comes straight from
    OpenAI's token endpoint over TLS, which OIDC Core 3.1.3.7 accepts in place
    of a signature check. Verify against the JWKS if it ever arrives another way.
    """
    try:
        payload = id_token.split(".")[1]
        claims = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
    except (IndexError, ValueError):
        raise AuthError("OpenAI returned an unreadable ID token")
    audience = claims.get("aud")
    if claims.get("iss") != ISSUER:
        raise AuthError("ID token has an unexpected issuer")
    if client_id not in (audience if isinstance(audience, list) else [audience]):
        raise AuthError("ID token was issued for a different client")
    if float(claims.get("exp") or 0) <= time.time():
        raise AuthError("ID token has expired")
    if claims.get("nonce") != nonce:
        raise AuthError("ID token nonce does not match this sign-in attempt")
    return claims


def authorize_url(*, client_id: Optional[str], host_id: str, redirect_uri: str, state: str, nonce: str, challenge: str) -> str:
    """The browser URL for a first registration (no client_id yet) or a returning sign-in."""
    params = {
        "client_id": client_id or REGISTRATION_CLIENT_ID,
        "ext_agent_host_id": host_id,
        "response_type": "code",
        "redirect_uri": redirect_uri,
        "scope": SCOPE,
        "resource": RESOURCE,
        "state": state,
        "nonce": nonce,
        "code_challenge_method": "S256",
        "code_challenge": challenge,
    }
    if not client_id:
        params["agent_name_hint"] = AGENT_NAME
    return f"{AUTHORIZE_URL}?{urlencode(params)}"


def parse_callback(query: str, *, state: str, saved_client_id: Optional[str]) -> Tuple[str, str]:
    """Validate the loopback callback's query string and return (code, client_id)."""
    params = {key: values[0] for key, values in parse_qs(query).items()}
    if not secrets.compare_digest(params.get("state", ""), state):
        raise StateMismatch("OAuth state mismatch")
    if params.get("error"):
        raise AuthError(f"ChatGPT sign-in was not completed: {params['error']}")
    if not params.get("code"):
        raise AuthError("callback did not contain an authorization code")
    issued = params.get("client_id", "").strip()
    if saved_client_id:
        if issued and issued != saved_client_id:
            raise AuthError("callback named a different client than the saved registration")
        return params["code"], saved_client_id
    if not issued or issued == REGISTRATION_CLIENT_ID:
        raise AuthError("registration did not return an issued client ID")
    return params["code"], issued


class PlanAuth:
    """The credential file and the one place tokens are refreshed."""

    def __init__(self, path: Path = DEFAULT_PATH, http: Optional[httpx.Client] = None):
        self.path = Path(path)
        self.http = http or httpx.Client(timeout=30)
        # shortcut: serializes refreshes inside one process only. Run a single shim per
        # credential file; add a file lock if several processes ever share it.
        self._lock = threading.Lock()

    def load(self) -> Dict[str, Any]:
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def _save(self, cred: Dict[str, Any]) -> None:
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=".chatgpt_plan-")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(cred, f)
            os.chmod(tmp, 0o600)
            os.replace(tmp, self.path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

    def host_id(self) -> str:
        """This install's stable ext_agent_host_id, created and saved before the first sign-in."""
        cred = self.load()
        if not cred.get("ext_agent_host_id"):
            cred["ext_agent_host_id"] = f"urn:uuid:{uuid.uuid4()}"
            self._save(cred)
        return cred["ext_agent_host_id"]

    def _store_tokens(self, cred: Dict[str, Any], token: Dict[str, Any]) -> Dict[str, Any]:
        scopes = str(token.get("scope") or "").split()
        if not token.get("access_token") or not token.get("refresh_token") or not token.get("expires_in"):
            raise AuthError("OpenAI's token response was incomplete")
        if PLAN_SCOPE not in scopes:
            raise AuthError(
                f"the sign-in did not grant {PLAN_SCOPE}; allow ChatGPT plan usage for this app and log in again"
            )
        cred = {
            **cred,
            "access_token": token["access_token"],
            "refresh_token": token["refresh_token"],
            "expires_at": time.time() + float(token["expires_in"]),
            "scopes": scopes,
        }
        self._save(cred)
        return cred

    def _forget_tokens(self, cred: Dict[str, Any]) -> None:
        self._save({key: value for key, value in cred.items() if key not in TOKEN_FIELDS})

    def access_token(self, stale: Optional[str] = None) -> str:
        """A usable access token. Pass the token a 401 rejected as ``stale`` to force a refresh.

        Refresh tokens rotate and work once, so concurrent callers share one refresh:
        whoever waited on the lock finds the replacement already saved.
        """
        with self._lock:
            cred = self.load()
            token = cred.get("access_token")
            if not token or not cred.get("refresh_token") or not cred.get("client_id"):
                raise AuthError("not signed in to ChatGPT; run: uv run python -m app.chatgpt_plan login")
            if token != stale and float(cred.get("expires_at") or 0) - EXPIRY_MARGIN_S > time.time():
                return token
            return self._refresh(cred)["access_token"]

    def _refresh(self, cred: Dict[str, Any]) -> Dict[str, Any]:
        try:
            response = self.http.post(
                TOKEN_URL,
                data={
                    "grant_type": "refresh_token",
                    "client_id": cred["client_id"],
                    "refresh_token": cred["refresh_token"],
                    "resource": RESOURCE,
                },
            )
        except httpx.HTTPError as e:
            raise AuthError(f"could not reach OpenAI to refresh the ChatGPT session: {type(e).__name__}")
        if response.status_code != 200:
            code = _error_code(response)
            if code in DEAD_SESSION_CODES:
                self._forget_tokens(cred)
                raise AuthError(
                    f"the ChatGPT session ended ({code}); run: uv run python -m app.chatgpt_plan login"
                )
            raise AuthError(f"refreshing the ChatGPT session failed (HTTP {response.status_code} {code})")
        return self._store_tokens(cred, response.json())

    def exchange_code(self, *, code: str, verifier: str, client_id: str, redirect_uri: str, nonce: str) -> Dict[str, Any]:
        """Trade an authorization code for tokens and save the signed-in account."""
        response = self.http.post(
            TOKEN_URL,
            data={
                "grant_type": "authorization_code",
                "client_id": client_id,
                "code": code,
                "code_verifier": verifier,
                "redirect_uri": redirect_uri,
                "resource": RESOURCE,
            },
        )
        if response.status_code != 200:
            raise AuthError(f"code exchange failed (HTTP {response.status_code} {_error_code(response)}); log in again")
        token = response.json()
        claims = _id_token_claims(str(token.get("id_token") or ""), client_id, nonce)
        cred = self.load()
        if cred.get("client_id") == client_id and cred.get("subject") not in (None, claims.get("sub")):
            raise AuthError("this is a different ChatGPT account than the saved one; use: login --new")
        cred.update(client_id=client_id, subject=claims.get("sub"), email=claims.get("email"))
        return self._store_tokens(cred, token)

    def logout(self) -> bool:
        """Revoke the renewable session and clear local tokens. True when OpenAI confirmed it."""
        with self._lock:
            cred = self.load()
            revoked = False
            if cred.get("refresh_token"):
                try:
                    endpoint = self.http.get(DISCOVERY_URL).json()["revocation_endpoint"]
                    response = self.http.post(
                        endpoint,
                        data={
                            "token": cred["refresh_token"],
                            "token_type_hint": "refresh_token",
                            "client_id": cred.get("client_id", ""),
                        },
                    )
                    revoked = response.status_code == 200
                except (httpx.HTTPError, KeyError, ValueError):
                    pass
            # The client registration and host ID stay, so the next login reuses them.
            self._forget_tokens(cred)
            return revoked

    def forget_registration(self) -> None:
        """Drop the saved client and account so the next login registers afresh. Keeps the host ID."""
        cred = self.load()
        self._save({"ext_agent_host_id": cred["ext_agent_host_id"]} if cred.get("ext_agent_host_id") else {})


def login(auth: PlanAuth, *, port: int = CALLBACK_PORT, open_browser: Callable[[str], Any] = webbrowser.open) -> Dict[str, Any]:
    """Run the browser sign-in and return the saved credential record."""
    host_id = auth.host_id()
    saved_client_id = auth.load().get("client_id")
    verifier = secrets.token_urlsafe(64)
    state = secrets.token_urlsafe(32)
    nonce = secrets.token_urlsafe(32)
    redirect_uri = f"http://127.0.0.1:{port}{CALLBACK_PATH}"
    outcome: Dict[str, Any] = {}

    class Callback(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            url = urlsplit(self.path)
            if url.path != CALLBACK_PATH:
                self.send_error(404)
                return
            try:
                outcome["result"] = parse_callback(url.query, state=state, saved_client_id=saved_client_id)
                message = "ChatGPT sign-in received. You can close this window."
            except StateMismatch as e:  # a stray or forged request must not end the pending login
                message = f"Sign-in failed: {e}"
            except AuthError as e:
                outcome["error"] = e
                message = f"Sign-in failed: {e}"
            body = message.encode()
            self.send_response(200 if "result" in outcome else 400)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args: Any) -> None:  # the callback URL carries the code: keep it out of logs
            pass

    try:
        server = HTTPServer(("127.0.0.1", port), Callback)
    except OSError:
        raise AuthError(
            f"port {port} is in use (another login, or the Codex CLI); close it or pass --port"
        )
    with server:
        server.timeout = 1
        url = authorize_url(
            client_id=saved_client_id,
            host_id=host_id,
            redirect_uri=redirect_uri,
            state=state,
            nonce=nonce,
            challenge=_b64url(hashlib.sha256(verifier.encode()).digest()),
        )
        print(f"Opening the browser to sign in with ChatGPT. If it does not open, visit:\n{url}\n")
        open_browser(url)
        deadline = time.time() + LOGIN_TIMEOUT_S
        while not outcome and time.time() < deadline:
            server.handle_request()
    if "error" in outcome:
        raise outcome["error"]
    if "result" not in outcome:
        raise AuthError("timed out waiting for the browser sign-in")
    code, client_id = outcome["result"]
    return auth.exchange_code(code=code, verifier=verifier, client_id=client_id, redirect_uri=redirect_uri, nonce=nonce)
