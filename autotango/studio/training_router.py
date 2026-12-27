"""HTTP adapter shared by the optional bridge and standalone server."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler
from urllib.parse import urlsplit, parse_qsl, unquote

from autotango import ASSETS_DIR
from autotango.training.contracts import canonical, digest
from autotango.training.storage import TrainingStore


def serve_training(handler: BaseHTTPRequestHandler) -> bool:
    parsed = urlsplit(handler.path)
    path = parsed.path
    if not any(unquote(path) == root or unquote(path).startswith(root + "/")
               for root in ("/v4", "/api/autotango/v4/training")):
        return False
    from .training_http import dispatch

    def error(status, code):
        return status, {"Content-Type": "application/json", "Cache-Control": "no-store",
                        "X-Content-Type-Options": "nosniff"}, canonical({
            "schema": "autotango.error.v1", "code": code, "request_id": digest(handler.path)[:16]})

    try:
        pairs = parse_qsl(parsed.query, keep_blank_values=True, max_num_fields=32, errors="strict")
        if len(dict(pairs)) != len(pairs) or "%" in path:
            raise ValueError("ambiguous path or query")
        reply = dispatch(handler.command, path, dict(pairs), TrainingStore(ASSETS_DIR / "training"))
    except ValueError:
        reply = error(400, "BAD_REQUEST")
    except (OSError, EOFError):
        reply = error(503, "UNAVAILABLE")
    status, headers, data = reply or error(404, "NOT_FOUND")
    handler.send_response(status)
    for key, value in headers.items():
        if key.lower() != "content-length":
            handler.send_header(key, value)
    handler.send_header("Content-Length", str(len(data)))
    if handler.command != "GET":
        handler.close_connection = True
        handler.send_header("Connection", "close")
    handler.end_headers()
    if handler.command != "HEAD":
        handler.wfile.write(data)
    return True
