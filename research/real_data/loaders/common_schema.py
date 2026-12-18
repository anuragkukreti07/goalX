"""Canonical tracking and event schemas and streaming writers for GoalX research."""

from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path
from typing import Iterable, Mapping

BASE_TRACKING_FIELDS: tuple[str, ...] = (
    "dataset",
    "match_id",
    "period",
    "frame_id",
    "timestamp_s",
    "fps",
    "entity_id",
    "entity_type",
    "team_id",
    "role",
    "jersey_number",
    "native_x",
    "native_y",
    "native_unit",
    "native_coordinate_system",
    "x_m",
    "y_m",
    "pitch_length_m",
    "pitch_width_m",
    "speed_mps",
    "vx_mps",
    "vy_mps",
    "is_observed",
    "source_record_id",
    "coordinate_transform_id",
)

OPTIONAL_BALL_FIELDS: tuple[str, ...] = (
    "z_native",
    "ball_status",
    "ball_possession",
)

TRACKING_FIELDS: tuple[str, ...] = BASE_TRACKING_FIELDS + OPTIONAL_BALL_FIELDS

EVENT_FIELDS: tuple[str, ...] = (
    "dataset",
    "match_id",
    "event_id",
    "period",
    "timestamp_s",
    "frame_id",
    "event_type",
    "event_subtype",
    "team_id",
    "player_id",
    "start_x_m",
    "start_y_m",
    "end_x_m",
    "end_y_m",
    "source_event_id",
    "source_record_id",
)

VALID_ENTITY_TYPES: frozenset[str] = frozenset({
    "player",
    "goalkeeper",
    "referee",
    "ball",
    "other",
})


def make_entity_id(dataset: str, match_id: str, raw_id: str | int, entity_type: str = "player") -> str:
    """Create a collision-free entity identifier namespaced by dataset and match."""
    if entity_type not in VALID_ENTITY_TYPES:
        raise ValueError(f"Unsupported entity_type: {entity_type!r}")
    token = str(raw_id).strip()
    if not token:
        raise ValueError("raw_id must be non-empty")
    return f"{dataset}:{match_id}:{entity_type}:{token}"


def make_team_id(dataset: str, match_id: str, raw_team_id: str | int | None) -> str | None:
    """Namespace a team identifier by dataset and match; preserve None."""
    if raw_team_id is None:
        return None
    token = str(raw_team_id).strip()
    if not token:
        return None
    return f"{dataset}:{match_id}:team:{token}"


def make_event_id(dataset: str, match_id: str, raw_event_id: str | int) -> str:
    """Namespace an event identifier by dataset and match."""
    token = str(raw_event_id).strip()
    if not token:
        raise ValueError("raw_event_id must be non-empty")
    return f"{dataset}:{match_id}:event:{token}"


def _serialize_value(value):
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    return value


def format_row(row: Mapping[str, object], fields: tuple[str, ...]) -> dict[str, object]:
    """Return a dict containing exactly `fields`, serializing None as empty CSV fields."""
    return {field: _serialize_value(row.get(field)) for field in fields}


class StreamingCSVWriter:
    """Context-managed streaming CSV writer supporting plain `.csv` and `.csv.gz`."""

    def __init__(self, path: str | Path, fields: tuple[str, ...]):
        self.path = Path(path)
        self.fields = fields
        self._handle = None
        self._dict_writer = None
        self._tuple_writer = None
        self.rows_written = 0

    def __enter__(self) -> "StreamingCSVWriter":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.suffix.lower() == ".gz":
            self._handle = gzip.open(self.path, "wt", encoding="utf-8", newline="", compresslevel=1)
        else:
            self._handle = self.path.open("w", encoding="utf-8", newline="")
        self._tuple_writer = csv.writer(self._handle)
        self._tuple_writer.writerow(self.fields)
        self._dict_writer = csv.DictWriter(self._handle, fieldnames=list(self.fields), extrasaction="raise")
        return self

    def writerow(self, row: Mapping[str, object]) -> None:
        assert self._dict_writer is not None
        self._dict_writer.writerow(format_row(row, self.fields))
        self.rows_written += 1

    def writerow_tuple(self, values: tuple[object, ...]) -> None:
        """Fast ordered tuple write for multi-million-row streaming normalization."""
        assert self._tuple_writer is not None
        if len(values) != len(self.fields):
            raise ValueError(f"Expected {len(self.fields)} columns, got {len(values)}")
        self._tuple_writer.writerow(values)
        self.rows_written += 1

    def writerows(self, rows: Iterable[Mapping[str, object]]) -> None:
        for row in rows:
            self.writerow(row)

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._handle is not None:
            self._handle.close()
            self._handle = None
            self._dict_writer = None
            self._tuple_writer = None


def iter_csv_rows(path: str | Path) -> Iterable[dict[str, str]]:
    """Stream rows from a `.csv` or `.csv.gz` file."""
    path = Path(path)
    if path.suffix.lower() == ".gz":
        with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
            yield from csv.DictReader(handle)
    else:
        with path.open("r", encoding="utf-8", newline="") as handle:
            yield from csv.DictReader(handle)


def write_json(path: str | Path, payload: object) -> Path:
    """Write deterministic indented JSON report."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=False), encoding="utf-8")
    return path
