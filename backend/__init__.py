"""Flask application factory for The Mathematics of God: Interactive Models."""

from __future__ import annotations

import gzip
import mimetypes
from functools import lru_cache
from pathlib import Path

from flask import Flask, Response, jsonify, request

ROOT = Path(__file__).resolve().parent.parent
COMPRESSIBLE = ("text/", "application/javascript", "application/json", "image/svg+xml")


@lru_cache(maxsize=256)
def _read_static(path: str, mtime: float, compress: bool) -> bytes:
    """Read a built frontend file once, optionally gzip it, and keep it in memory."""
    del mtime  # only part of the cache key
    data = Path(path).read_bytes()
    return gzip.compress(data, compresslevel=6) if compress else data


def _serve_file(path: Path, immutable: bool) -> Response:
    """Send one file from the frontend build with sensible cache headers."""
    mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    wants_gzip = "gzip" in request.headers.get("Accept-Encoding", "")
    compress = wants_gzip and mime.startswith(COMPRESSIBLE)
    body = _read_static(str(path), path.stat().st_mtime, compress)
    response = Response(body, mimetype=mime)
    if compress:
        response.headers["Content-Encoding"] = "gzip"
        response.headers["Vary"] = "Accept-Encoding"
    if immutable:
        response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
    else:
        response.headers["Cache-Control"] = "no-cache"
    return response


def create_app(dist_dir: Path | None = None, guide=None) -> Flask:
    """Create the Flask app: API under /api, built frontend with an SPA fallback.

    `guide` is the helper behind the "Explain this" buttons. When it is not given,
    it is built from the environment and from a local .env file, if there is one.
    """
    from .api import ApiError, api
    from .guide import Guide
    from .guide.llm import load_env

    if guide is None:
        load_env(ROOT / ".env")
        guide = Guide.from_env()

    dist = Path(dist_dir) if dist_dir else ROOT / "frontend" / "dist"
    app = Flask(__name__, static_folder=str(ROOT / "static"), static_url_path="/static")
    app.json.sort_keys = False
    app.config["MAX_CONTENT_LENGTH"] = 64 * 1024
    app.extensions["guide"] = guide
    app.register_blueprint(api, url_prefix="/api")

    @app.errorhandler(ApiError)
    def handle_api_error(error: ApiError):
        return jsonify({"error": str(error)}), error.status

    @app.after_request
    def compress_json(response: Response) -> Response:
        """Gzip larger JSON answers when the browser accepts it."""
        if (response.mimetype == "application/json"
                and not response.direct_passthrough
                and "Content-Encoding" not in response.headers
                and "gzip" in request.headers.get("Accept-Encoding", "")):
            data = response.get_data()
            if len(data) > 1024:
                response.set_data(gzip.compress(data, compresslevel=5))
                response.headers["Content-Encoding"] = "gzip"
                response.headers["Vary"] = "Accept-Encoding"
        return response

    @app.route("/", defaults={"path": ""})
    @app.route("/<path:path>")
    def frontend(path: str):
        """Serve a built file if it exists, otherwise the SPA entry page."""
        if path.startswith("api/") or path == "api":
            return jsonify({"error": "Unknown API route."}), 404
        index = dist / "index.html"
        if path:
            candidate = (dist / path).resolve()
            if dist.resolve() in candidate.parents and candidate.is_file():
                return _serve_file(candidate, immutable=path.startswith("assets/"))
        if not index.is_file():
            return ("The frontend has not been built yet. Run: python app.py", 503)
        return _serve_file(index, immutable=False)

    return app
