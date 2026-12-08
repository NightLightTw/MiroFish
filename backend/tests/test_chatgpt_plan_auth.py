import base64
import json
import threading
import time
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest

from app.chatgpt_plan import auth as plan_auth
from app.chatgpt_plan.auth import AuthError, PlanAuth, authorize_url, parse_callback

CLIENT_ID = "oaiapp_test"
SCOPE = "chatgpt.tokens.use.direct email offline_access openid profile resource.invoke"


def make_auth(tmp_path, handler, cred=None):
    path = tmp_path / "cred.json"
    if cred is not None:
        path.write_text(json.dumps(cred), encoding="utf-8")
    return PlanAuth(path, http=httpx.Client(transport=httpx.MockTransport(handler)))


def signed_in(access="access-0", refresh="refresh-0", expires_in=3600):
    return {
        "ext_agent_host_id": "urn:uuid:11111111-1111-4111-8111-111111111111",
        "client_id": CLIENT_ID,
        "access_token": access,
        "refresh_token": refresh,
        "expires_at": time.time() + expires_in,
        "scopes": SCOPE.split(),
    }


class RotatingTokenServer:
    """Accepts each refresh token once, like OpenAI's token endpoint."""

    def __init__(self):
        self.valid = "refresh-0"
        self.calls = 0
        self.lock = threading.Lock()

    def __call__(self, request):
        form = {k: v[0] for k, v in parse_qs(request.content.decode()).items()}
        assert str(request.url) == plan_auth.TOKEN_URL
        assert form["grant_type"] == "refresh_token"
        assert form["client_id"] == CLIENT_ID
        assert form["resource"] == "https://api.openai.com/v1"
        with self.lock:
            self.calls += 1
            if form["refresh_token"] != self.valid:
                return httpx.Response(400, json={"error": "refresh_token_reused"})
            self.valid = f"refresh-{self.calls}"
            body = {
                "access_token": f"access-{self.calls}",
                "refresh_token": self.valid,
                "expires_in": 3600,
                "scope": SCOPE,
            }
        time.sleep(0.05)  # widen the window in which a second caller could race
        return httpx.Response(200, json=body)


def id_token(**claims):
    payload = base64.urlsafe_b64encode(json.dumps(claims).encode()).rstrip(b"=").decode()
    return f"header.{payload}.signature"


def test_a_fresh_token_is_returned_without_a_refresh(tmp_path):
    server = RotatingTokenServer()
    auth = make_auth(tmp_path, server, signed_in())

    assert auth.access_token() == "access-0"
    assert server.calls == 0


def test_an_expiring_token_is_refreshed_and_the_rotated_refresh_token_saved(tmp_path):
    server = RotatingTokenServer()
    auth = make_auth(tmp_path, server, signed_in(expires_in=60))

    assert auth.access_token() == "access-1"

    saved = json.loads(auth.path.read_text(encoding="utf-8"))
    assert saved["refresh_token"] == "refresh-1"
    assert saved["access_token"] == "access-1"
    assert saved["client_id"] == CLIENT_ID
    assert auth.access_token() == "access-1"
    assert server.calls == 1


def test_concurrent_callers_share_one_refresh(tmp_path):
    server = RotatingTokenServer()
    auth = make_auth(tmp_path, server, signed_in(expires_in=0))
    results, errors = [], []

    def work():
        try:
            results.append(auth.access_token())
        except Exception as e:
            errors.append(e)

    threads = [threading.Thread(target=work) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
    assert results == ["access-1"] * 8
    assert server.calls == 1


def test_a_token_rejected_with_401_is_replaced_once(tmp_path):
    server = RotatingTokenServer()
    auth = make_auth(tmp_path, server, signed_in())

    assert auth.access_token(stale="access-0") == "access-1"
    assert auth.access_token(stale="access-0") == "access-1"
    assert server.calls == 1


def test_a_dead_refresh_token_clears_tokens_but_keeps_the_registration(tmp_path):
    auth = make_auth(
        tmp_path,
        lambda request: httpx.Response(400, json={"error": "invalid_grant"}),
        signed_in(expires_in=0),
    )

    with pytest.raises(AuthError, match="login"):
        auth.access_token()

    saved = json.loads(auth.path.read_text(encoding="utf-8"))
    assert "refresh_token" not in saved and "access_token" not in saved
    assert saved["client_id"] == CLIENT_ID
    assert saved["ext_agent_host_id"].startswith("urn:uuid:")


def test_a_temporary_refresh_failure_keeps_the_tokens(tmp_path):
    auth = make_auth(tmp_path, lambda request: httpx.Response(503), signed_in(expires_in=0))

    with pytest.raises(AuthError):
        auth.access_token()

    assert json.loads(auth.path.read_text(encoding="utf-8"))["refresh_token"] == "refresh-0"


def test_not_signed_in_says_how_to_log_in(tmp_path):
    auth = make_auth(tmp_path, lambda request: httpx.Response(500))

    with pytest.raises(AuthError, match="app.chatgpt_plan login"):
        auth.access_token()


def test_host_id_is_created_once_and_reused(tmp_path):
    auth = make_auth(tmp_path, lambda request: httpx.Response(500))

    first = auth.host_id()

    assert first.startswith("urn:uuid:")
    assert auth.host_id() == first


def test_first_sign_in_registers_and_returning_sign_in_reuses_the_client():
    common = dict(host_id="urn:uuid:x", redirect_uri="http://127.0.0.1:1455/auth/callback", state="s", nonce="n", challenge="c")

    first = {k: v[0] for k, v in parse_qs(urlsplit(authorize_url(client_id=None, **common)).query).items()}
    again = {k: v[0] for k, v in parse_qs(urlsplit(authorize_url(client_id=CLIENT_ID, **common)).query).items()}

    assert first["client_id"] == "dynamic_agent_client"
    assert first["agent_name_hint"] == "MiroFish"
    assert first["ext_agent_host_id"] == "urn:uuid:x"
    assert first["scope"] == "openid profile email offline_access resource.invoke chatgpt.tokens.use.direct"
    assert first["resource"] == "https://api.openai.com/v1"
    assert first["code_challenge_method"] == "S256"
    assert again["client_id"] == CLIENT_ID
    assert "agent_name_hint" not in again


def test_callback_yields_the_issued_client_id():
    assert parse_callback(f"code=abc&state=s&client_id={CLIENT_ID}", state="s", saved_client_id=None) == ("abc", CLIENT_ID)
    assert parse_callback("code=abc&state=s", state="s", saved_client_id=CLIENT_ID) == ("abc", CLIENT_ID)


@pytest.mark.parametrize(
    "query, saved",
    [
        ("code=abc&state=wrong&client_id=oaiapp_test", None),
        ("error=access_denied&state=s", None),
        ("code=abc&state=s", None),
        ("code=abc&state=s&client_id=dynamic_agent_client", None),
        ("code=abc&state=s&client_id=oaiapp_other", CLIENT_ID),
    ],
)
def test_callback_rejects_bad_results(query, saved):
    with pytest.raises(AuthError):
        parse_callback(query, state="s", saved_client_id=saved)


def test_code_exchange_saves_the_account(tmp_path):
    def handler(request):
        form = {k: v[0] for k, v in parse_qs(request.content.decode()).items()}
        assert form == {
            "grant_type": "authorization_code",
            "client_id": CLIENT_ID,
            "code": "abc",
            "code_verifier": "verifier",
            "redirect_uri": "http://127.0.0.1:1455/auth/callback",
            "resource": "https://api.openai.com/v1",
        }
        token = id_token(iss="https://auth.openai.com", aud=CLIENT_ID, exp=time.time() + 600, nonce="n", sub="user-1")
        return httpx.Response(
            200,
            json={"access_token": "a", "refresh_token": "r", "expires_in": 3600, "scope": SCOPE, "id_token": token},
        )

    auth = make_auth(tmp_path, handler)

    auth.exchange_code(
        code="abc", verifier="verifier", client_id=CLIENT_ID, redirect_uri="http://127.0.0.1:1455/auth/callback", nonce="n"
    )

    saved = json.loads(auth.path.read_text(encoding="utf-8"))
    assert saved["client_id"] == CLIENT_ID
    assert saved["subject"] == "user-1"
    assert auth.access_token() == "a"


@pytest.mark.parametrize(
    "claims, scope",
    [
        (dict(iss="https://auth.openai.com", aud=CLIENT_ID, nonce="other"), SCOPE),
        (dict(iss="https://evil.example", aud=CLIENT_ID, nonce="n"), SCOPE),
        (dict(iss="https://auth.openai.com", aud="oaiapp_other", nonce="n"), SCOPE),
        (dict(iss="https://auth.openai.com", aud=CLIENT_ID, nonce="n"), "openid profile email"),
    ],
)
def test_code_exchange_rejects_a_wrong_id_token_or_missing_plan_scope(tmp_path, claims, scope):
    token = id_token(exp=time.time() + 600, sub="user-1", **claims)
    body = {"access_token": "a", "refresh_token": "r", "expires_in": 3600, "scope": scope, "id_token": token}
    auth = make_auth(tmp_path, lambda request: httpx.Response(200, json=body))

    with pytest.raises(AuthError):
        auth.exchange_code(code="abc", verifier="v", client_id=CLIENT_ID, redirect_uri="http://127.0.0.1:1455/auth/callback", nonce="n")

    assert "access_token" not in auth.load()


def test_logout_revokes_and_clears_tokens(tmp_path):
    seen = []

    def handler(request):
        seen.append(str(request.url))
        if request.method == "GET":
            return httpx.Response(200, json={"revocation_endpoint": "https://auth.openai.com/oauth/revoke"})
        form = {k: v[0] for k, v in parse_qs(request.content.decode()).items()}
        assert form == {"token": "refresh-0", "token_type_hint": "refresh_token", "client_id": CLIENT_ID}
        return httpx.Response(200)

    auth = make_auth(tmp_path, handler, signed_in())

    assert auth.logout() is True

    assert seen == [plan_auth.DISCOVERY_URL, "https://auth.openai.com/oauth/revoke"]
    saved = auth.load()
    assert "refresh_token" not in saved and "access_token" not in saved
    assert saved["client_id"] == CLIENT_ID


def test_login_completes_over_the_loopback_callback(tmp_path):
    import socket
    import urllib.error
    import urllib.request

    from app.chatgpt_plan.auth import login

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    seen = {}

    def token_endpoint(request):
        form = {k: v[0] for k, v in parse_qs(request.content.decode()).items()}
        seen["form"] = form
        token = id_token(
            iss="https://auth.openai.com", aud=CLIENT_ID, exp=time.time() + 600, nonce=seen["nonce"], sub="user-1", email="u@example.com"
        )
        return httpx.Response(
            200,
            json={"access_token": "a", "refresh_token": "r", "expires_in": 3600, "scope": SCOPE, "id_token": token},
        )

    def browser(url):
        params = {k: v[0] for k, v in parse_qs(urlsplit(url).query).items()}
        seen["nonce"] = params["nonce"]
        callback = params["redirect_uri"]

        def visit():
            with pytest.raises(urllib.error.HTTPError):  # a forged callback is refused and login keeps waiting
                urllib.request.urlopen(f"{callback}?code=evil&state=wrong&client_id=oaiapp_evil")
            urllib.request.urlopen(f"{callback}?code=abc&state={params['state']}&client_id={CLIENT_ID}")

        threading.Thread(target=visit).start()

    auth = make_auth(tmp_path, token_endpoint)

    cred = login(auth, port=port, open_browser=browser)

    assert cred["client_id"] == CLIENT_ID
    assert cred["email"] == "u@example.com"
    assert seen["form"]["code"] == "abc"
    assert seen["form"]["redirect_uri"] == f"http://127.0.0.1:{port}/auth/callback"
    assert auth.access_token() == "a"
