from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class EventRule:
    enabled: bool
    scene: str
    min_score: float
    severity: str


@dataclass
class DetectorConfig:
    backend: str = "metadata"
    model_path: str | None = None
    confidence: float = 0.25
    device: str = "cpu"
    allow_incompatible_model: bool = False
    person_labels: list[str] | None = None
    helmet_labels: list[str] | None = None
    no_helmet_labels: list[str] | None = None

    def __post_init__(self) -> None:
        self.person_labels = self.person_labels or ["person"]
        self.helmet_labels = self.helmet_labels or ["helmet", "hardhat", "safety_helmet", "with_helmet"]
        self.no_helmet_labels = self.no_helmet_labels or [
            "person_without_helmet",
            "no_helmet",
            "no-hardhat",
            "without_helmet",
        ]


@dataclass
class AppConfig:
    project_name: str
    suppression_window_seconds: int
    supported_scenes: list[str]
    event_rules: dict[str, EventRule]
    detector: DetectorConfig

    @classmethod
    def load(cls, path: str | Path) -> "AppConfig":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        rules = {
            event_type: EventRule(**payload)
            for event_type, payload in raw["event_rules"].items()
        }
        detector = DetectorConfig(**raw.get("detector", {}))
        return cls(
            project_name=raw["project_name"],
            suppression_window_seconds=raw["suppression_window_seconds"],
            supported_scenes=raw["supported_scenes"],
            event_rules=rules,
            detector=detector,
        )

    def get_rule(self, event_type: str) -> EventRule | None:
        return self.event_rules.get(event_type)
