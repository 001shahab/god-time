"""The Mathematics of God: Interactive Models.

Single entry point. Run it from the repository root:

    python app.py

It builds the React frontend when needed, starts the Flask server (API under /api,
built frontend as static files) and opens the default browser.

Flags:
    --port N        port for the app (default 5002)
    --host H        host to bind (default 127.0.0.1)
    --dev           run Flask and the Vite dev server side by side
    --no-build      never build the frontend, serve what is there
    --no-browser    do not open the browser

© 3S Holding OÜ. Designed and developed by Prof. Shahab Anbarjafari.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import threading
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FRONTEND = ROOT / "frontend"
DIST = FRONTEND / "dist"
DIST_INDEX = DIST / "index.html"
VITE_DEV_PORT = 5173

NODE_HELP = """
The frontend has not been built and Node.js was not found.

Install Node.js 18 or newer from https://nodejs.org (it includes npm),
then run this command again:

    python app.py
"""


def newest_source_mtime() -> float:
    """Return the newest modification time among the frontend source files."""
    newest = 0.0
    candidates = [FRONTEND / "index.html", FRONTEND / "package.json"]
    src = FRONTEND / "src"
    if src.is_dir():
        candidates.extend(p for p in src.rglob("*") if p.is_file())
    for path in candidates:
        if path.is_file():
            newest = max(newest, path.stat().st_mtime)
    return newest


def build_is_fresh() -> bool:
    """True when frontend/dist/index.html exists and is newer than every source file."""
    if not DIST_INDEX.is_file():
        return False
    return DIST_INDEX.stat().st_mtime > newest_source_mtime()


def run_streaming(command: list[str], cwd: Path) -> None:
    """Run a command, streaming its output, and stop the program if it fails."""
    print(f"  $ npm {' '.join(command[1:])}", flush=True)
    result = subprocess.run(command, cwd=str(cwd), check=False)
    if result.returncode != 0:
        sys.exit(f"\nCommand failed with exit code {result.returncode}. See the output above.")


def install_dependencies(npm: str) -> None:
    """Install the frontend dependencies with npm ci, or npm install without a lockfile."""
    if (FRONTEND / "package-lock.json").is_file():
        run_streaming([npm, "ci"], FRONTEND)
    else:
        run_streaming([npm, "install"], FRONTEND)


def ensure_frontend_build() -> None:
    """Build the frontend if the build is missing or older than the sources."""
    if build_is_fresh():
        return
    npm = shutil.which("npm")
    if npm is None:
        if DIST_INDEX.is_file():
            print("Warning: npm was not found. Serving the existing frontend build, "
                  "which may be older than the sources.")
            return
        sys.exit(NODE_HELP)
    print("Building the frontend (this happens only when the sources change).")
    install_dependencies(npm)
    run_streaming([npm, "run", "build"], FRONTEND)
    if not DIST_INDEX.is_file():
        sys.exit("The build finished but frontend/dist/index.html is missing.")
    # Mark the build as fresh even if the bundler kept an older timestamp.
    os.utime(DIST_INDEX, None)


def start_vite(api_port: int, host: str) -> subprocess.Popen:
    """Start the Vite dev server as a child process and return its handle."""
    node = shutil.which("node")
    npm = shutil.which("npm")
    if node is None or npm is None:
        sys.exit("The --dev flag needs Node.js. Install it from https://nodejs.org.")
    vite_bin = FRONTEND / "node_modules" / "vite" / "bin" / "vite.js"
    if not vite_bin.is_file():
        print("Installing frontend dependencies.")
        install_dependencies(npm)
    env = dict(os.environ, GODTIME_API_PORT=str(api_port), GODTIME_API_HOST=host)
    # Running Vite directly with node keeps a single child process, which can be
    # stopped the same way on macOS, Linux and Windows.
    command = [node, str(vite_bin), "--port", str(VITE_DEV_PORT), "--strictPort",
               "--host", host]
    return subprocess.Popen(command, cwd=str(FRONTEND), env=env)


def stop_process(process: subprocess.Popen | None) -> None:
    """Stop a child process politely, then by force if it does not exit."""
    if process is None or process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)


def open_browser_later(url: str) -> None:
    """Open the default browser shortly after the server starts."""
    timer = threading.Timer(1.0, webbrowser.open, args=(url,))
    timer.daemon = True
    timer.start()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line flags."""
    parser = argparse.ArgumentParser(
        description="The Mathematics of God: Interactive Models")
    parser.add_argument("--port", type=int, default=5002, help="port (default 5002)")
    parser.add_argument("--host", default="127.0.0.1", help="host (default 127.0.0.1)")
    parser.add_argument("--dev", action="store_true",
                        help="run Flask and the Vite dev server together")
    parser.add_argument("--no-build", action="store_true",
                        help="do not build the frontend")
    parser.add_argument("--no-browser", action="store_true",
                        help="do not open the browser")
    return parser.parse_args(argv)


def build_flask_app():
    """Create the Flask app that serves the API and the built frontend."""
    from backend import create_app
    return create_app(dist_dir=DIST)


# Gunicorn looks for this name: `gunicorn app:app` (see Procfile).
# The committed frontend/dist is served. Building happens only via `python app.py`.
try:
    app = build_flask_app()
except ImportError:
    app = None


def main(argv: list[str] | None = None) -> None:
    """Build if needed, then serve the app."""
    args = parse_args(argv)
    global app
    if app is None:
        try:
            app = build_flask_app()
        except ImportError as error:
            sys.exit(f"Missing Python package ({error.name}). Run:\n\n"
                     "    pip install -r requirements.txt\n")

    display_host = "127.0.0.1" if args.host == "0.0.0.0" else args.host
    api_url = f"http://{display_host}:{args.port}"
    vite: subprocess.Popen | None = None

    if args.dev:
        vite = start_vite(args.port, args.host)
        app_url = f"http://{display_host}:{VITE_DEV_PORT}"
        print(f"\n  App (Vite dev server): {app_url}")
        print(f"  API (Flask):           {api_url}/api")
        print("  Press Ctrl+C to stop both.\n", flush=True)
    else:
        if not args.no_build:
            ensure_frontend_build()
        elif not DIST_INDEX.is_file():
            sys.exit("No frontend build found. Run without --no-build to create it.")
        app_url = api_url
        print(f"\n  The Mathematics of God: Interactive Models\n  Open {app_url}")
        print("  Press Ctrl+C to stop.\n", flush=True)

    if not args.no_browser:
        open_browser_later(app_url)
    try:
        app.run(host=args.host, port=args.port, debug=False, threaded=True,
                use_reloader=False)
    except KeyboardInterrupt:
        pass
    finally:
        stop_process(vite)
        print("\nStopped.")


if __name__ == "__main__":
    main()
