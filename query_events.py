from __future__ import annotations

import argparse
import csv
import json
import sqlite3
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Query persisted security-agent events from SQLite.")
    parser.add_argument("--db", default=str(ROOT / "output" / "security_agent.db"), help="Path to SQLite database.")
    parser.add_argument("--event-type", default="", help="Filter by event type.")
    parser.add_argument("--camera-id", default="", help="Filter by camera ID.")
    parser.add_argument("--severity", default="", help="Filter by severity.")
    parser.add_argument("--limit", type=int, default=20, help="Maximum number of rows to return.")
    parser.add_argument(
        "--format",
        choices=["table", "json", "csv"],
        default="table",
        help="Output format.",
    )
    parser.add_argument("--output", default="", help="Optional file path for json/csv export.")
    return parser


def query_alerts(db_path: Path, event_type: str, camera_id: str, severity: str, limit: int) -> list[dict[str, object]]:
    connection = sqlite3.connect(db_path)
    connection.row_factory = sqlite3.Row
    try:
        sql = """
        SELECT alert_id, run_id, camera_id, scene, timestamp, event_type, severity, status,
               detection_score, summary, alert_image_path, detection_image_path, report_path
        FROM alerts
        WHERE (? = '' OR event_type = ?)
          AND (? = '' OR camera_id = ?)
          AND (? = '' OR severity = ?)
        ORDER BY timestamp DESC
        LIMIT ?
        """
        rows = connection.execute(
            sql,
            (event_type, event_type, camera_id, camera_id, severity, severity, limit),
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        connection.close()


def render_table(rows: list[dict[str, object]]) -> None:
    if not rows:
        print("No matching alert records.")
        return
    headers = ["alert_id", "camera_id", "event_type", "severity", "detection_score", "timestamp"]
    widths = {header: max(len(header), *(len(str(row.get(header, ""))) for row in rows)) for header in headers}
    header_line = " | ".join(header.ljust(widths[header]) for header in headers)
    print(header_line)
    print("-+-".join("-" * widths[header] for header in headers))
    for row in rows:
        print(" | ".join(str(row.get(header, "")).ljust(widths[header]) for header in headers))


def export_json(rows: list[dict[str, object]], output_path: str) -> None:
    payload = json.dumps(rows, ensure_ascii=False, indent=2)
    if output_path:
        Path(output_path).write_text(payload, encoding="utf-8")
        print(f"Wrote JSON export to {output_path}")
    else:
        print(payload)


def export_csv(rows: list[dict[str, object]], output_path: str) -> None:
    if not rows:
        if output_path:
            Path(output_path).write_text("", encoding="utf-8")
            print(f"Wrote empty CSV export to {output_path}")
        else:
            print("")
        return
    headers = list(rows[0].keys())
    if output_path:
        handle = Path(output_path).open("w", encoding="utf-8", newline="")
    else:
        handle = None
    try:
        writer = csv.DictWriter(handle or __import__("sys").stdout, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)
    finally:
        if handle is not None:
            handle.close()
            print(f"Wrote CSV export to {output_path}")


def main() -> int:
    args = build_parser().parse_args()
    db_path = Path(args.db)
    if not db_path.exists():
        raise SystemExit(f"Database not found: {db_path}")

    rows = query_alerts(db_path, args.event_type, args.camera_id, args.severity, args.limit)
    if args.format == "json":
        export_json(rows, args.output)
    elif args.format == "csv":
        export_csv(rows, args.output)
    else:
        render_table(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
