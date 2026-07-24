from __future__ import annotations

import argparse
import json
import mimetypes
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

ROOT = Path(__file__).resolve().parent
DASHBOARD_DIR = ROOT / "dashboard"
OUTPUT_DIR = ROOT / "output"
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from security_agents.dashboard_data import collect_dashboard_data


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Serve the local security-agent dashboard.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host.")
    parser.add_argument("--port", type=int, default=8765, help="Bind port.")
    parser.add_argument("--output", default=str(OUTPUT_DIR), help="Output directory to visualize.")
    return parser


class DashboardHandler(BaseHTTPRequestHandler):
    project_root = ROOT
    dashboard_dir = DASHBOARD_DIR
    output_dir = OUTPUT_DIR

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        route = unquote(parsed.path)
        params = parse_qs(parsed.query)

        if route == "/api/summary":
            self._serve_api_summary()
            return
        if route == "/api/alerts":
            self._serve_api_alerts(params)
            return
        if route == "/api/runs":
            self._serve_api_runs()
            return
        if route == "/api/event-breakdown":
            self._serve_api_event_breakdown()
            return
        if route in {"/", "/index.html"}:
            self._serve_file(self.dashboard_dir / "index.html", "text/html; charset=utf-8")
            return
        if route.startswith("/dashboard/"):
            self._serve_file(self.project_root / route.lstrip("/"))
            return
        if route.startswith("/output/"):
            self._serve_file(self.project_root / route.lstrip("/"))
            return
        self.send_error(HTTPStatus.NOT_FOUND, "File not found")

    def log_message(self, format: str, *args) -> None:
        return

    def _serve_api_summary(self) -> None:
        payload = collect_dashboard_data(self.output_dir)
        self._write_json(payload)

    def _serve_api_alerts(self, params: dict[str, list[str]]) -> None:
        payload = collect_dashboard_data(self.output_dir)
        alerts = payload["alerts"]

        event_type = _first_value(params, "event_type")
        camera_id = _first_value(params, "camera_id")
        severity = _first_value(params, "severity")
        limit = int(_first_value(params, "limit", "50"))

        filtered = [
            item
            for item in alerts
            if (not event_type or item.get("event_type") == event_type)
            and (not camera_id or item.get("camera_id") == camera_id)
            and (not severity or item.get("severity") == severity)
        ]
        self._write_json({"items": filtered[:limit], "count": len(filtered)})

    def _serve_api_runs(self) -> None:
        payload = collect_dashboard_data(self.output_dir)
        self._write_json({"items": payload.get("runs", []), "count": len(payload.get("runs", []))})

    def _serve_api_event_breakdown(self) -> None:
        payload = collect_dashboard_data(self.output_dir)
        self._write_json({"items": payload.get("event_breakdown", [])})

    def _write_json(self, payload: dict[str, object]) -> None:
        body = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _serve_file(self, path: Path, content_type: str | None = None) -> None:
        try:
            resolved = path.resolve(strict=True)
        except FileNotFoundError:
            self.send_error(HTTPStatus.NOT_FOUND, "File not found")
            return

        allowed_roots = [self.project_root.resolve()]
        if not any(_is_relative_to(resolved, root) for root in allowed_roots):
            self.send_error(HTTPStatus.FORBIDDEN, "Forbidden")
            return

        body = resolved.read_bytes()
        content_type = content_type or mimetypes.guess_type(str(resolved))[0] or "application/octet-stream"
        if content_type in {"text/html", "text/css", "application/javascript", "text/javascript", "application/json"}:
            content_type = f"{content_type}; charset=utf-8"
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def _is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _first_value(params: dict[str, list[str]], key: str, default: str = "") -> str:
    values = params.get(key)
    if not values:
        return default
    return values[0]


def main() -> int:
    args = build_parser().parse_args()
    output_dir = Path(args.output).resolve()

    handler_cls = type(
        "ConfiguredDashboardHandler",
        (DashboardHandler,),
        {
            "project_root": ROOT.resolve(),
            "dashboard_dir": DASHBOARD_DIR.resolve(),
            "output_dir": output_dir,
        },
    )
    server = ThreadingHTTPServer((args.host, args.port), handler_cls)
    print(f"Dashboard running at http://{args.host}:{args.port}")
    print(f"Visualizing output from: {output_dir}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
