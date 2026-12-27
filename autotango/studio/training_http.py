"""Read-only HTTP dispatcher and standalone test handler for Studio v4."""
from __future__ import annotations

import re
import urllib.parse
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Dict, Mapping, Optional, Tuple, Type

from autotango import ensure_safe_write_path, sanitize_text
from autotango.studio.training_snapshot import (
    CursorConflictError,
    InvalidRequestError,
    SnapshotNotFoundError,
    SnapshotUnavailableError,
    build_training_snapshot,
    read_subresource,
)
from autotango.training.contracts import Error, canonical, decode, digest, encode, identifier
from autotango.training.storage import TrainingStore, safe_payload

WEB_V4_DIR: Path = Path(__file__).resolve().parent / "web" / "v4"
API_TRAINING_BASE = "/api/autotango/v4/training"
ERROR_SCHEMA = "autotango.error.v1"

_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")
_SAFE_PATH_RE = re.compile(r"^/[a-zA-Z0-9_./-]*$")
_CSP_POLICY = (
    "default-src 'self'; script-src 'self'; style-src 'self'; "
    "img-src 'self' data:; connect-src 'self'; object-src 'none'; "
    "base-uri 'none'; frame-ancestors 'none'; form-action 'none'"
)

_STATIC_ROUTES: Dict[str, Tuple[str, str]] = {
    "/v4": ("index.html", "text/html; charset=utf-8"),
    "/v4/app.js": ("app.js", "application/javascript; charset=utf-8"),
    "/v4/style.css": ("style.css", "text/css; charset=utf-8"),
}

_SUBRESOURCES = frozenset(
    ("fsir", "retrieval", "topology", "timeline", "frontier", "credits", "patches", "agents", "memory", "trials")
)
_SNAPSHOT_QUERY_KEYS = frozenset(("run_id", "trial_id"))


def _in_v4_namespace(path: str) -> bool:
    for candidate in (path, urllib.parse.unquote(path)):
        if (
            candidate == "/v4"
            or candidate.startswith("/v4/")
            or candidate.startswith("/v4\\")
            or candidate.startswith("/v4?")
            or candidate == "/api/autotango/v4"
            or candidate.startswith("/api/autotango/v4/")
            or candidate.startswith("/api/autotango/v4\\")
            or candidate.startswith("/api/autotango/v4?")
        ):
            return True
    return False


def _headers(content_type: str, length: int, extra: Optional[Mapping[str, str]] = None) -> Dict[str, str]:
    hdrs: Dict[str, str] = {
        "Content-Type": content_type,
        "Content-Length": str(length),
        "Cache-Control": "no-store",
        "X-Content-Type-Options": "nosniff",
        "Content-Security-Policy": _CSP_POLICY,
    }
    if extra:
        hdrs.update(extra)
    return hdrs


def _error_response(
    status: int,
    code: str,
    request_id: str,
    extra_headers: Optional[Mapping[str, str]] = None,
) -> Tuple[int, Mapping[str, str], bytes]:
    err = Error(schema=ERROR_SCHEMA, code=identifier(code), request_id=identifier(request_id))
    decode(Error, encode(err))
    body = canonical(safe_payload(err))
    return status, _headers("application/json; charset=utf-8", len(body), extra_headers), body


def _json_response(record: object) -> Tuple[int, Mapping[str, str], bytes]:
    body = canonical(safe_payload(record))
    return 200, _headers("application/json; charset=utf-8", len(body)), body


def _validate_path_hygiene(path: str) -> None:
    if "?" in path or "#" in path or "\\" in path or "%" in path or "//" in path:
        raise InvalidRequestError("malformed or encoded path")
    if _CONTROL_RE.search(path) or not _SAFE_PATH_RE.fullmatch(path):
        raise InvalidRequestError("illegal path characters")
    for seg in path.split("/")[1:]:
        if seg in (".", ".."):
            raise InvalidRequestError("path traversal forbidden")


def _validate_query_hygiene(query: Mapping[str, str], allowed: Optional[frozenset[str]] = None) -> None:
    if not isinstance(query, Mapping):
        raise InvalidRequestError("invalid query mapping")
    for key, val in query.items():
        if not isinstance(key, str) or not isinstance(val, str):
            raise InvalidRequestError("query parameters must be strings")
        if _CONTROL_RE.search(key) or _CONTROL_RE.search(val):
            raise InvalidRequestError("control characters in query")
        if allowed is not None and key not in allowed:
            raise InvalidRequestError(f"unknown query parameter: {key}")


def _load_static_asset(filename: str) -> bytes:
    if WEB_V4_DIR.is_symlink():
        raise SnapshotUnavailableError("unsafe static directory")
    candidate = WEB_V4_DIR / filename
    if candidate.is_symlink():
        raise SnapshotUnavailableError("unsafe static file")
    resolved = ensure_safe_write_path(candidate, WEB_V4_DIR)
    if not resolved.is_file():
        raise SnapshotUnavailableError("missing static asset")
    raw = resolved.read_bytes()
    text = raw.decode("utf-8")
    if sanitize_text(text) != text:
        raise SnapshotUnavailableError("unsanitized static asset")
    return raw


def dispatch(
    method: str,
    path: str,
    query: Mapping[str, str],
    store: TrainingStore,
) -> Optional[Tuple[int, Mapping[str, str], bytes]]:
    """Route v4 Studio static assets and read-only training telemetry APIs.

    Returns None when path does not belong to the v4 namespace so existing v3 routes continue unaltered.
    """
    if not isinstance(path, str) or not _in_v4_namespace(path):
        return None

    req_id = "req-" + digest([str(method), path])[:16]

    try:
        if not isinstance(method, str) or _CONTROL_RE.search(method):
            return _error_response(400, "BAD_REQUEST", req_id)

        _validate_path_hygiene(path)
        _validate_query_hygiene(query)

        if method != "GET":
            return _error_response(405, "METHOD_NOT_ALLOWED", req_id, {"Allow": "GET"})

        # Static routes: strictly /v4, /v4/app.js, /v4/style.css
        if path == "/v4" or path.startswith("/v4/"):
            route = _STATIC_ROUTES.get(path)
            if route is None:
                return _error_response(404, "NOT_FOUND", req_id)
            filename, mime_type = route
            if path == "/v4":
                _validate_query_hygiene(query, _SNAPSHOT_QUERY_KEYS)
                for key in ("run_id", "trial_id"):
                    if key in query:
                        identifier(query[key])
            else:
                _validate_query_hygiene(query, frozenset())
            payload = _load_static_asset(filename)
            return 200, _headers(mime_type, len(payload)), payload

        # API routes under /api/autotango/v4/training
        if path == API_TRAINING_BASE:
            _validate_query_hygiene(query, _SNAPSHOT_QUERY_KEYS)
            snap = build_training_snapshot(
                store,
                run_id=query.get("run_id"),
                trial_id=query.get("trial_id"),
            )
            return _json_response(snap)

        if path.startswith(API_TRAINING_BASE + "/"):
            suffix = path[len(API_TRAINING_BASE) + 1 :]
            if not suffix or suffix.endswith("/"):
                return _error_response(404, "NOT_FOUND", req_id)
            parts = suffix.split("/")
            if len(parts) == 1:
                resource = parts[0]
                if resource not in _SUBRESOURCES:
                    return _error_response(404, "NOT_FOUND", req_id)
                record = read_subresource(store, resource, query, patch_id=None)
                return _json_response(record)
            if len(parts) == 2 and parts[0] == "patches":
                patch_id = identifier(parts[1])
                record = read_subresource(store, "patches", query, patch_id=patch_id)
                return _json_response(record)
            return _error_response(404, "NOT_FOUND", req_id)

        return _error_response(404, "NOT_FOUND", req_id)

    except CursorConflictError:
        return _error_response(409, "CURSOR_CONFLICT", req_id)
    except SnapshotNotFoundError:
        return _error_response(404, "NOT_FOUND", req_id)
    except SnapshotUnavailableError:
        return _error_response(503, "SNAPSHOT_UNAVAILABLE", req_id)
    except (InvalidRequestError, ValueError):
        return _error_response(400, "BAD_REQUEST", req_id)
    except (OSError, PermissionError):
        return _error_response(503, "SNAPSHOT_UNAVAILABLE", req_id)


def parse_request_target(raw_target: str) -> Tuple[str, Dict[str, str]]:
    """Split a raw HTTP request target into path (preserving raw percent sequences) and string query dict."""
    if not isinstance(raw_target, str) or "#" in raw_target:
        raise InvalidRequestError("invalid request target")
    if "?" not in raw_target:
        return raw_target, {}
    raw_path, raw_query = raw_target.split("?", 1)
    if "?" in raw_path:
        raise InvalidRequestError("invalid path")
    params: Dict[str, str] = {}
    if raw_query:
        for pair in raw_query.split("&"):
            if "=" not in pair:
                raise InvalidRequestError("malformed query parameter")
            raw_k, raw_v = pair.split("=", 1)
            if "%" in raw_k:
                # Reject obfuscated parameter names
                k_unq = urllib.parse.unquote_plus(raw_k)
                if k_unq != raw_k:
                    raise InvalidRequestError("encoded parameter key forbidden")
            k = urllib.parse.unquote_plus(raw_k)
            v = urllib.parse.unquote_plus(raw_v)
            if k in params:
                raise InvalidRequestError(f"duplicate query parameter: {k}")
            params[k] = v
    return raw_path, params


def make_standalone_v4_handler(store: TrainingStore) -> Type[BaseHTTPRequestHandler]:
    """Create an isolated stdlib BaseHTTPRequestHandler bound to TrainingStore for standalone verification."""

    class StandaloneV4Handler(BaseHTTPRequestHandler):
        def _handle_any(self) -> None:
            req_id = "req-" + digest([self.command, self.path])[:16]
            try:
                path, query = parse_request_target(self.path)
            except (InvalidRequestError, ValueError):
                status, hdrs, body = _error_response(400, "BAD_REQUEST", req_id)
                self._send(status, hdrs, body)
                return

            outcome = dispatch(self.command, path, query, store)
            if outcome is None:
                status, hdrs, body = _error_response(404, "NOT_FOUND", req_id)
            else:
                status, hdrs, body = outcome
            self._send(status, hdrs, body)

        def _send(self, status: int, hdrs: Mapping[str, str], body: bytes) -> None:
            self.send_response(status)
            for h_key, h_val in hdrs.items():
                self.send_header(h_key, h_val)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            self._handle_any()

        def do_POST(self) -> None:  # noqa: N802
            self._handle_any()

        def do_PUT(self) -> None:  # noqa: N802
            self._handle_any()

        def do_DELETE(self) -> None:  # noqa: N802
            self._handle_any()

        def do_PATCH(self) -> None:  # noqa: N802
            self._handle_any()

        def do_HEAD(self) -> None:  # noqa: N802
            self._handle_any()

        def log_message(self, fmt: str, *args: object) -> None:
            return

    return StandaloneV4Handler
