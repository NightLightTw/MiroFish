"""CLI: python -m app.chatgpt_plan {login,status,logout,serve,usage}"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime

from .auth import CALLBACK_PORT, PLAN_SCOPE, AuthError, PlanAuth, login
from .server import DEFAULT_PORT, create_app
from .translate import USAGE_URL


def _resets(epoch) -> str:
    return datetime.fromtimestamp(epoch).strftime("%Y-%m-%d %H:%M") if epoch else "unknown"


def print_usage() -> int:
    from .usage import read_usage  # here, not at the top: the shim commands do not need Codex

    snapshot, reason, same_account = read_usage(max_age=0)
    if snapshot is None:
        print(f"Plan usage unavailable: {reason}", file=sys.stderr)
        return 1
    print(f"ChatGPT plan: {snapshot['plan_type'] or 'unknown'} (read through Codex CLI)")
    print(f"5-hour limit: {snapshot['five_hour_pct']}% used, resets {_resets(snapshot['five_hour_resets_at'])}")
    print(f"Weekly limit: {snapshot['weekly_pct']}% used, resets {_resets(snapshot['weekly_resets_at'])}")
    if snapshot["limit_reached"]:
        print("The plan limit is reached: calls fail until a window resets.")
    if same_account is False:
        print("Warning: Codex CLI is signed in to a different ChatGPT account than `chatgpt_plan login`,")
        print("so these numbers are not this app's plan. Sign both in to the same account.")
    elif same_account is None:
        print("Could not confirm Codex CLI and `chatgpt_plan login` use the same ChatGPT account.")
    return 0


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
    commands.add_parser("usage", help="show how much of the plan's 5-hour and weekly limits is used")
    args = parser.parse_args()

    if args.command == "usage":
        return print_usage()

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
