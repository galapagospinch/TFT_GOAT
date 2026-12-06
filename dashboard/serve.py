"""Serveur local minimal (stdlib uniquement) pour le viewer de replays.

Usage :
  .venv/bin/python -m dashboard.serve                 # http://127.0.0.1:8765/
  .venv/bin/python -m dashboard.serve --port 9000 --replays replays --open

Routes :
  /                 -> dashboard/index.html
  /api/replays      -> liste JSON des fichiers replays/**/*.json (+ résumé : seed, sièges, placements,
                       présence de données XAI) ; `file` = chemin relatif (ex. xai/x.json)
  /replays/<f>.json -> le replay brut (sous-dossiers autorisés, jamais hors de --replays)
Écoute sur 127.0.0.1 uniquement (pas d'exposition réseau).
"""

from __future__ import annotations

import argparse
import json
import webbrowser
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

ROOT = Path(__file__).resolve().parents[1]
DASHBOARD = ROOT / "dashboard"


def summarize(path: Path, root: Path | None = None) -> dict:
    rel = path.relative_to(root).as_posix() if root is not None else path.name
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {"file": rel, "error": str(exc)}
    return {
        "file": rel,
        "xai": bool(data.get("xai")),
        "bytes": path.stat().st_size,
        "seed": data.get("seed"),
        "resolver": data.get("resolver"),
        "seats": data.get("seats"),
        "placements": (data.get("final") or {}).get("placements"),
        "n_rounds": data.get("n_rounds"),
        "meta": data.get("meta"),
    }


def resolve_replay(root: Path, rel: str) -> Path | None:
    """Chemin d'un replay demandé, ou None s'il sort de `root` (pas de traversée) / n'existe pas."""
    root = root.resolve()
    f = (root / rel).resolve()
    if not f.is_relative_to(root) or f.suffix != ".json" or not f.is_file():
        return None
    return f


class Handler(SimpleHTTPRequestHandler):
    replays_dir: Path = ROOT / "replays"

    def log_message(self, fmt, *args):  # silencieux sauf erreurs
        pass

    def _json(self, payload, status=200):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802
        path = unquote(urlparse(self.path).path)
        if path in ("/", "/index.html"):
            return self._file(DASHBOARD / "index.html", "text/html; charset=utf-8")
        if path == "/api/replays":
            files = sorted(self.replays_dir.rglob("*.json"))
            return self._json([summarize(f, self.replays_dir) for f in files])
        if path.startswith("/replays/"):
            f = resolve_replay(self.replays_dir, path[len("/replays/"):])
            if f is not None:
                return self._file(f, "application/json; charset=utf-8")
        self.send_error(404)

    def _file(self, f: Path, ctype: str):
        data = f.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--replays", default=str(ROOT / "replays"))
    ap.add_argument("--open", action="store_true", help="ouvre le navigateur")
    args = ap.parse_args()
    handler = type("H", (Handler,), {"replays_dir": Path(args.replays).resolve()})
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), partial(handler, directory=str(ROOT)))
    url = f"http://127.0.0.1:{args.port}/"
    print(f"Replay viewer : {url}  (replays : {handler.replays_dir})  — Ctrl+C pour arrêter")
    if args.open:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
