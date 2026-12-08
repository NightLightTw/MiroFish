"""CLI: python -m app.chatgpt_plan {login,status,logout,serve}"""

from __future__ import annotations

import argparse
import sys
import time

from .auth import CALLBACK_PORT, PLAN_SCOPE, AuthError, PlanAuth, login
from .server import DEFAULT_PORT, create_app
from .translate import USAGE_URL


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(prog="python -m app.chatgpt_plan", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    login_cmd = commands.add_parser("login", help="sign in with ChatGPT in the browser")
    login_cmd.add_argument("--port", type=int, default=CALLBACK_PORT, help="loopback callback port")
    login_cmd.add_argument("--new", action="store_true", help="register afresh, e.g. to use another account")
    commands.add_parser("status", help="show whether this machine is signed in")
    commands.add_parser("logout", help="revoke the session and clear local tokens")
    serve_cmd = commands.add_parser("serve", help="run the local OpenAI-compatible shim")
    serve_cmd.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = parser.parse_args()

    auth = PlanAuth()
    try:
        if args.command == "login":
            if args.new:
                auth.forget_registration()
            cred = login(auth, port=args.port)
            print(f"Signed in as {cred.get('email') or 'your ChatGPT account'}.")
            print(f"Set this app's weekly limit at {USAGE_URL}")
        elif args.command == "status":
            cred = auth.load()
            if not cred.get("refresh_token"):
                print("Not signed in. Run: uv run python -m app.chatgpt_plan login")
                return 1
            minutes = int((float(cred.get("expires_at") or 0) - time.time()) // 60)
            print(f"Signed in as {cred.get('email') or 'unknown'}")
            print(f"Plan usage granted: {'yes' if PLAN_SCOPE in (cred.get('scopes') or []) else 'no'}")
            print(f"Access token: {'expired, renews on next request' if minutes <= 0 else f'valid for {minutes} more minutes'}")
            print(f"Credential file: {auth.path}")
        elif args.command == "logout":
            if auth.logout():
                print("Signed out. The session was revoked.")
            else:
                print("Local tokens cleared, but OpenAI did not confirm the revocation.")
                print("Disconnect the app in ChatGPT Settings to be sure.")
        elif args.command == "serve":
            auth.access_token()  # fail now, not on the first simulated post, if sign-in is missing
            print(f"ChatGPT plan shim on http://127.0.0.1:{args.port}/v1 (Ctrl+C to stop)")
            create_app(auth).run(host="127.0.0.1", port=args.port, threaded=True)
    except AuthError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
