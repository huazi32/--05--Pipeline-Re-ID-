from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from security_agents.repository import EventRepository


def collect_dashboard_data(output_root: str | Path) -> dict[str, Any]:
    output_root = Path(output_root)
    reports_dir = output_root / "reports"
    daily_dir = output_root / "daily"
    detections_dir = output_root / "detections"
    alerts_dir = output_root / "alerts"
    repository_path = output_root / "security_agent.db"

    daily_summaries = _read_daily_summaries(daily_dir)
    database_snapshot = _read_repository_snapshot(repository_path, output_root.parent)
    alerts = database_snapshot["alerts"] or _read_alert_reports(reports_dir, output_root.parent)
    detection_images = sorted(
        [_public_path(path, output_root.parent) for path in detections_dir.glob("*.jpg")],
        reverse=True,
    )
    alert_images = sorted(
        [_public_path(path, output_root.parent) for path in alerts_dir.glob("*.jpg")],
        reverse=True,
    )

    totals = {
        "alerts": database_snapshot["totals"].get("alerts", sum(item.get("alerts", 0) for item in daily_summaries)),
        "days": len(daily_summaries),
        "report_records": len(alerts),
        "detection_images": len(detection_images),
        "alert_images": len(alert_images),
        "runs": database_snapshot["totals"].get("runs", 0),
        "cameras": database_snapshot["totals"].get("cameras", 0),
    }

    return {
        "totals": totals,
        "daily_summaries": daily_summaries,
        "alerts": alerts,
        "detection_images": detection_images,
        "alert_images": alert_images,
        "runs": database_snapshot["runs"],
        "event_breakdown": database_snapshot["event_breakdown"],
    }


def _read_repository_snapshot(repository_path: Path, project_root: Path) -> dict[str, Any]:
    if not repository_path.exists():
        return {"totals": {}, "runs": [], "alerts": [], "event_breakdown": []}

    snapshot = EventRepository(repository_path).fetch_dashboard_snapshot(limit=200)
    normalized_alerts: list[dict[str, Any]] = []
    for item in snapshot["alerts"]:
        normalized = dict(item)
        normalized["record_path"] = _normalize_public_path(normalized.get("report_path", ""), project_root)
        normalized["detection_image_path"] = _normalize_public_path(normalized.get("detection_image_path", ""), project_root)
        normalized["alert_image_path"] = _normalize_public_path(normalized.get("alert_image_path", ""), project_root)
        normalized["snapshot_path"] = _normalize_public_path(normalized.get("snapshot_path", ""), project_root)
        normalized.pop("report_path", None)
        normalized_alerts.append(normalized)

    snapshot["alerts"] = normalized_alerts
    return snapshot


def _read_daily_summaries(daily_dir: Path) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    if not daily_dir.exists():
        return summaries
    for path in sorted(daily_dir.glob("*.json"), reverse=True):
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["file_name"] = path.name
        summaries.append(payload)
    return summaries


def _read_alert_reports(reports_dir: Path, project_root: Path) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    if not reports_dir.exists():
        return items

    for path in sorted(reports_dir.rglob("*.json"), reverse=True):
        payload = json.loads(path.read_text(encoding="utf-8"))
        alert = payload.get("alert", {})
        report = payload.get("report", {})
        items.append(
            {
                "alert_id": alert.get("alert_id", ""),
                "event_type": alert.get("event_type", ""),
                "camera_id": alert.get("camera_id", ""),
                "scene": alert.get("scene", ""),
                "severity": alert.get("severity", ""),
                "status": alert.get("status", ""),
                "timestamp": alert.get("timestamp", ""),
                "summary": alert.get("summary", ""),
                "score": alert.get("detection_score", 0),
                "record_path": _public_path(path, project_root),
                "detection_image_path": _normalize_public_path(report.get("metadata", {}).get("detection_image_path", ""), project_root),
                "alert_image_path": _normalize_public_path(report.get("alert_image_path", ""), project_root),
                "snapshot_path": _normalize_public_path(report.get("snapshot_path", ""), project_root),
            }
        )
    return items


def _normalize_public_path(raw_path: str, project_root: Path) -> str:
    if not raw_path:
        return ""
    return _public_path(Path(raw_path), project_root)


def _public_path(path: Path, project_root: Path) -> str:
    return "/" + path.resolve().relative_to(project_root.resolve()).as_posix()
