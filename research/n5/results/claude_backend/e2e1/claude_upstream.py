#!/usr/bin/env python3
"""The reference backend of a row (`e2e1.py run --engine claude`): a loopback server that passes the client's
requests to Anthropic's API, so the same client, box, flags, tasks and scorer run against Claude and the row's
record and raw turns have the shape of a local model's row. Three things change on the way: the model alias becomes
MODEL, the loopback dummy key becomes the user's own Claude Code login (read from its file at each request, sent to
API_HOST only, never logged or written), and the response is streamed back unframed with `connection: close`, as
the local server answers. Tasks leave the machine: public exercises only, never the held-out set (the caller's rule).

    python3 claude_upstream.py --port 8123 --model claude-opus-5-5 --alias carthage
"""
import argparse
import hmac
import http.client
import json
import os
import ssl
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

API_HOST = "api.anthropic.com"
LOGIN = Path.home() / ".claude" / ".credentials.json"
OAUTH_BETA = "oauth-2025-04-20"
PATHS = ("/v1/messages", "/v1/messages/count_tokens")  # the only requests passed on, POST only
DROP = ("authorization", "x-api-key", "host", "content-length", "connection", "accept-encoding", "transfer-encoding")


def token() -> str:
    return json.loads(LOGIN.read_text())["claudeAiOauth"]["accessToken"]


def login_error() -> str | None:
    """Why the login cannot be used (None: usable); checked before the first request, so a row fails at its start."""
    try:
        o = json.loads(LOGIN.read_text())["claudeAiOauth"]
        if not o["accessToken"]:
            return "empty token"
        exp = o.get("expiresAt")
        return "expired: start Claude Code once to renew it" if exp and exp / 1000 < time.time() + 60 else None
    except (OSError, ValueError, KeyError, TypeError) as e:
        return type(e).__name__


def upstream_headers(headers: list[tuple[str, str]], n: int) -> dict[str, str]:
    """The client's headers with the login in place of the loopback key and the login's beta flag added."""
    out = {k: v for k, v in headers if k.lower() not in DROP}
    beta = [b.strip() for b in out.pop("anthropic-beta", "").split(",") if b.strip()]
    for k in [k for k in out if k.lower() == "anthropic-beta"]:
        beta += [b.strip() for b in out.pop(k).split(",") if b.strip()]
    out["anthropic-beta"] = ",".join(dict.fromkeys([*beta, OAUTH_BETA]))
    out.update({"authorization": f"Bearer {token()}", "host": API_HOST, "content-length": str(n),
                "accept-encoding": "identity"})
    return out


def with_model(body: bytes, alias: str, model: str) -> bytes:
    """The request with the row's alias replaced by the reference model (other bodies pass unchanged)."""
    try:
        req = json.loads(body)
    except ValueError:
        return body
    if not isinstance(req, dict) or req.get("model") != alias:
        return body
    return json.dumps({**req, "model": model}).encode()


def handler(alias: str, model: str, key: str) -> type[BaseHTTPRequestHandler]:
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a: object) -> None:
            pass

        def _local(self, text: str, status: int = 200) -> None:
            self.send_response(status)
            self.send_header("content-type", "text/plain")
            self.send_header("content-length", str(len(text)))
            if status != 200:  # a refused request's body is not read: the connection ends with the answer
                self.send_header("connection", "close")
                self.close_connection = True
            self.end_headers()
            self.wfile.write(text.encode())

        def _pass(self) -> None:
            path = self.path.split("?")[0]
            if path in ("/healthz", "/metrics"):  # the rig's own probes: answered here
                return self._local("ok\n" if path == "/healthz" else "")
            # The login is spent only on the client's own model requests, and only for a caller holding the row's key:
            # anything in the box can reach this port, and so can any local process.
            sent = self.headers.get("x-api-key") or (self.headers.get("authorization") or "").removeprefix("Bearer ")
            if not hmac.compare_digest(sent.encode(), key.encode()):
                return self._local("unauthorized\n", 401)
            if self.command != "POST" or path not in PATHS:
                return self._local("not passed on\n", 404)
            n = int(self.headers.get("content-length") or 0)
            body = with_model(self.rfile.read(n) if n else b"", alias, model)
            conn = http.client.HTTPSConnection(API_HOST, timeout=600, context=ssl.create_default_context())
            try:
                conn.request(self.command, self.path, body=body or None,
                             headers=upstream_headers(self.headers.items(), len(body)))
                r = conn.getresponse()
                print(f"{self.command} {path} {r.status}", file=sys.stderr, flush=True)
                self.close_connection = True
                self.wfile.write(f"HTTP/1.1 {r.status} {r.reason}\r\n".encode("latin-1"))
                for k, v in r.getheaders():
                    if k.lower() not in ("connection", "transfer-encoding", "content-length", "content-encoding"):
                        self.wfile.write(f"{k}: {v}\r\n".encode("latin-1"))
                self.wfile.write(b"connection: close\r\n\r\n")
                while chunk := r.read1(65536):
                    self.wfile.write(chunk)
                    self.wfile.flush()
            finally:
                conn.close()

        do_GET = do_POST = do_HEAD = _pass

    return H


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--alias", required=True)
    ap.add_argument("--api-key-file", type=Path, required=True, help="the row's loopback key, as the local servers take it")
    a = ap.parse_args()
    if why := login_error():
        raise SystemExit(f"Claude Code login at {LOGIN} is not usable: {why}")
    os.umask(0o077)
    key = a.api_key_file.read_text().strip()
    if not key:
        raise SystemExit(f"{a.api_key_file}: empty key")
    ThreadingHTTPServer(("127.0.0.1", a.port), handler(a.alias, a.model, key)).serve_forever()


if __name__ == "__main__":
    main()
