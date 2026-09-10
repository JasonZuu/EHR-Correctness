#!/usr/bin/env python3
"""Local, dependency-free browser annotation tool for clinical correctness studies."""

from __future__ import annotations

# Review inputs use audit/<group>/reviewer_1_blinded.csv; no real annotations are bundled.

import argparse
import csv
import hashlib
import io
import json
import mimetypes
import re
import sqlite3
import sys
from contextlib import closing
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse


APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR
DEFAULT_DB = APP_DIR / "runtime" / "annotations.sqlite3"
STATIC_DIR = APP_DIR / "static"

AUDIT_ROLES = ("reviewer_1",)
MODE_ROLES = {"audit": AUDIT_ROLES}
AUDIT_DECISIONS = {"correct", "incorrect", "ambiguous"}
AUDIT_ERROR_TYPES = {"missing_or_partial", "extra_or_wrong", "invalid_or_uncertain", "other"}
ID_RE = re.compile(r"^[^\x00-\x1f/\\]{1,80}$")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def dataset_label(group_id: str) -> str:
    dataset_id, separator, model = group_id.partition("__")
    known = {
        "ehrshot_new_diagnosis6_qa": "EHRSHOT · New diagnosis",
        "mimiciv_icu_phenotyping_qa": "MIMIC-IV · ICU phenotyping",
        "mimiciv_icu_phenotyping5_qa": "MIMIC-IV · ICU phenotyping (5 labels)",
        "mcmed_ed_dispo_qa": "MCMED · ED disposition",
    }
    base = known.get(dataset_id, dataset_id.replace("_", " "))
    return f"{base} · {model}" if separator else base


class AnnotationStore:
    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path, timeout=10)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize(self) -> None:
        with closing(self._connect()) as connection, connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS annotations (
                    mode TEXT NOT NULL,
                    dataset TEXT NOT NULL,
                    role TEXT NOT NULL,
                    reviewer_id TEXT NOT NULL,
                    item_id TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (mode, dataset, role, reviewer_id, item_id)
                )
                """
            )
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_annotations_lookup
                ON annotations(mode, dataset, role, item_id)
                """
            )

    def save(
        self,
        *,
        mode: str,
        dataset: str,
        role: str,
        reviewer_id: str,
        item_id: str,
        annotation: dict[str, Any],
    ) -> dict[str, str]:
        status = annotation_status(mode, annotation)
        updated_at = utc_now()
        payload = json.dumps(annotation, ensure_ascii=False, sort_keys=True)
        with closing(self._connect()) as connection, connection:
            connection.execute(
                """
                INSERT INTO annotations
                    (mode, dataset, role, reviewer_id, item_id, payload_json, status, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(mode, dataset, role, reviewer_id, item_id)
                DO UPDATE SET payload_json=excluded.payload_json,
                              status=excluded.status,
                              updated_at=excluded.updated_at
                """,
                (mode, dataset, role, reviewer_id, item_id, payload, status, updated_at),
            )
        return {"status": status, "updated_at": updated_at}

    def get_session(
        self, mode: str, dataset: str, role: str, reviewer_id: str
    ) -> dict[str, dict[str, Any]]:
        with closing(self._connect()) as connection, connection:
            rows = connection.execute(
                """
                SELECT item_id, payload_json, status, updated_at
                FROM annotations
                WHERE mode=? AND dataset=? AND role=? AND reviewer_id=?
                """,
                (mode, dataset, role, reviewer_id),
            ).fetchall()
        return {
            row["item_id"]: {
                "annotation": json.loads(row["payload_json"]),
                "status": row["status"],
                "updated_at": row["updated_at"],
            }
            for row in rows
        }

    def audit_comparisons(self, dataset: str) -> dict[str, list[dict[str, Any]]]:
        with closing(self._connect()) as connection, connection:
            rows = connection.execute(
                """
                SELECT role, reviewer_id, item_id, payload_json, status, updated_at
                FROM annotations
                WHERE mode='audit' AND dataset=? AND role IN ('reviewer_1', 'reviewer_2')
                ORDER BY updated_at DESC
                """,
                (dataset,),
            ).fetchall()
        result: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            result.setdefault(row["item_id"], []).append(
                {
                    "role": row["role"],
                    "reviewer_id": row["reviewer_id"],
                    "annotation": json.loads(row["payload_json"]),
                    "status": row["status"],
                    "updated_at": row["updated_at"],
                }
            )
        return result



def annotation_status(mode: str, annotation: dict[str, Any]) -> str:
    if mode != "audit":
        raise ValueError("Only audit mode is supported")
    decision = str(annotation.get("overall_correct_incorrect_ambiguous", ""))
    if decision == "incorrect" and annotation.get("primary_error_type") not in AUDIT_ERROR_TYPES:
        return "draft"
    return decision if decision in AUDIT_DECISIONS else "draft"


class Catalog:
    def __init__(self, project_root: Path, store: AnnotationStore):
        self.project_root = Path(project_root)
        self.store = store
        self.audit_root = self.project_root / "audit"

    def datasets(self) -> list[dict[str, Any]]:
        if not self.audit_root.exists():
            return []
        result = []
        for dataset_dir in sorted(path for path in self.audit_root.iterdir() if path.is_dir()):
            audit_path = dataset_dir / "reviewer_1_blinded.csv"
            if audit_path.exists():
                result.append({
                    "id": dataset_dir.name,
                    "label": dataset_label(dataset_dir.name),
                    "modes": {
                        "audit": {
                            "roles": list(AUDIT_ROLES),
                            "count": self._count_rows(audit_path),
                        }
                    },
                })
        return result

    @staticmethod
    def _count_rows(path: Path) -> int:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            return sum(1 for _ in csv.DictReader(handle))

    def source_path(self, mode: str, dataset: str, role: str) -> Path:
        validate_mode_role(mode, role)
        validate_identifier(dataset, "dataset")
        filename = f"{role}_blinded.csv"
        path = self.audit_root / dataset / filename
        if not path.is_file():
            raise ValueError(f"Could not find the annotation source file: {path}")
        return path

    def load_items(
        self, mode: str, dataset: str, role: str, reviewer_id: str
    ) -> list[dict[str, Any]]:
        path = self.source_path(mode, dataset, role)
        rows: list[dict[str, Any]] = read_csv(path)
        id_field = "audit_id"

        saved = self.store.get_session(mode, dataset, role, reviewer_id)
        comparisons = (
            self.store.audit_comparisons(dataset)
            if mode == "audit" and role == "adjudication"
            else {}
        )
        result: list[dict[str, Any]] = []
        for index, row in enumerate(rows, start=1):
            item_id = row[id_field]
            enriched: dict[str, Any] = dict(row)
            enriched["_index"] = index
            enriched["_item_id"] = item_id
            record = saved.get(item_id, {})
            enriched["_annotation"] = record.get("annotation", {})
            enriched["_status"] = record.get("status", "draft")
            enriched["_updated_at"] = record.get("updated_at", "")
            if comparisons:
                enriched["_reviewer_annotations"] = comparisons.get(item_id, [])
            result.append(enriched)
        return result

    def ensure_item_exists(self, mode: str, dataset: str, role: str, item_id: str) -> None:
        path = self.source_path(mode, dataset, role)
        id_field = "audit_id"
        if not any(row.get(id_field) == item_id for row in read_csv(path)):
            raise ValueError("item_id does not exist in the source file")

    def export_csv(
        self, mode: str, dataset: str, role: str, reviewer_id: str
    ) -> tuple[str, bytes]:
        path = self.source_path(mode, dataset, role)
        rows = read_csv(path)
        id_field = "audit_id"
        saved = self.store.get_session(mode, dataset, role, reviewer_id)

        extra_fields = [
            "annotation_reviewer_id",
            "annotation_role",
            "annotation_status",
            "annotation_updated_at",
        ]
        fieldnames = list(rows[0].keys()) if rows else [id_field]
        for record in saved.values():
            for key in record["annotation"]:
                if key not in fieldnames and key not in extra_fields:
                    fieldnames.append(key)
        fieldnames.extend(extra_fields)

        output = io.StringIO(newline="")
        writer = csv.DictWriter(output, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for source in rows:
            merged: dict[str, Any] = dict(source)
            record = saved.get(source[id_field])
            if record:
                for key, value in record["annotation"].items():
                    merged[key] = json.dumps(value, ensure_ascii=False) if isinstance(value, list) else value
                merged["annotation_status"] = record["status"]
                merged["annotation_updated_at"] = record["updated_at"]
            else:
                merged["annotation_status"] = "draft"
                merged["annotation_updated_at"] = ""
            merged["annotation_reviewer_id"] = reviewer_id
            merged["annotation_role"] = role
            writer.writerow(merged)

        safe_reviewer = re.sub(r"[^A-Za-z0-9_.-]+", "_", reviewer_id).strip("_") or "reviewer"
        filename = f"{dataset}__{mode}__{role}__{safe_reviewer}.csv"
        return filename, output.getvalue().encode("utf-8-sig")


def validate_mode_role(mode: str, role: str) -> None:
    if mode not in MODE_ROLES:
        raise ValueError("Only audit mode is supported")
    if role not in MODE_ROLES[mode]:
        raise ValueError(f"role does not match {mode} mode")


def validate_identifier(value: str, label: str) -> None:
    if not ID_RE.match(value):
        raise ValueError(f"Invalid {label} format")


def validate_annotation(mode: str, annotation: Any) -> dict[str, Any]:
    if not isinstance(annotation, dict):
        raise ValueError("annotation must be a JSON object")
    encoded = json.dumps(annotation, ensure_ascii=False)
    if len(encoded.encode("utf-8")) > 100_000:
        raise ValueError("The annotation is too large")
    if mode != "audit":
        raise ValueError("Only audit mode is supported")
    decision = annotation.get("overall_correct_incorrect_ambiguous", "")
    if decision and decision not in AUDIT_DECISIONS:
        raise ValueError("Invalid review decision")
    error_type = annotation.get("primary_error_type", "")
    if error_type and error_type not in AUDIT_ERROR_TYPES:
        raise ValueError("Invalid primary error category")
    return annotation


class AnnotationHTTPServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address: tuple[str, int], catalog: Catalog, static_dir: Path):
        super().__init__(address, AnnotationHandler)
        self.catalog = catalog
        self.static_dir = static_dir


class AnnotationHandler(BaseHTTPRequestHandler):
    server: AnnotationHTTPServer

    def log_message(self, fmt: str, *args: Any) -> None:
        sys.stderr.write("[%s] %s\n" % (self.log_date_time_string(), fmt % args))

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        try:
            if parsed.path == "/api/config":
                self.send_json(
                    {
                        "datasets": self.server.catalog.datasets(),
                        "audit_decisions": sorted(AUDIT_DECISIONS),
                    }
                )
            elif parsed.path == "/api/items":
                query = self.session_query(parsed.query)
                items = self.server.catalog.load_items(**query)
                self.send_json({"items": items, "count": len(items)})
            elif parsed.path == "/api/export.csv":
                query = self.session_query(parsed.query)
                filename, payload = self.server.catalog.export_csv(**query)
                self.send_bytes(
                    payload,
                    "text/csv; charset=utf-8",
                    {"Content-Disposition": f'attachment; filename="{filename}"'},
                )
            elif parsed.path == "/api/health":
                self.send_json({"ok": True})
            else:
                self.serve_static(parsed.path)
        except ValueError as exc:
            self.send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
        except Exception as exc:  # pragma: no cover - defensive server boundary
            self.log_error("Unhandled error: %r", exc)
            self.send_json(
                {"error": "Internal server error; please see the terminal log"},
                HTTPStatus.INTERNAL_SERVER_ERROR,
            )

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path != "/api/save":
            self.send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 1_000_000:
                raise ValueError("Invalid request body size")
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            mode = str(payload.get("mode", ""))
            dataset = str(payload.get("dataset", ""))
            role = str(payload.get("role", ""))
            reviewer_id = str(payload.get("reviewer_id", "")).strip()
            item_id = str(payload.get("item_id", ""))
            validate_mode_role(mode, role)
            validate_identifier(dataset, "dataset")
            validate_identifier(reviewer_id, "reviewer_id")
            validate_identifier(item_id, "item_id")
            annotation = validate_annotation(mode, payload.get("annotation"))
            self.server.catalog.ensure_item_exists(mode, dataset, role, item_id)
            result = self.server.catalog.store.save(
                mode=mode,
                dataset=dataset,
                role=role,
                reviewer_id=reviewer_id,
                item_id=item_id,
                annotation=annotation,
            )
            self.send_json({"ok": True, **result})
        except (ValueError, json.JSONDecodeError) as exc:
            self.send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
        except Exception as exc:  # pragma: no cover - defensive server boundary
            self.log_error("Unhandled error: %r", exc)
            self.send_json(
                {"error": "Internal server error; please see the terminal log"},
                HTTPStatus.INTERNAL_SERVER_ERROR,
            )

    def session_query(self, raw_query: str) -> dict[str, str]:
        query = parse_qs(raw_query)
        values = {
            key: query.get(key, [""])[0].strip()
            for key in ("mode", "dataset", "role", "reviewer_id")
        }
        validate_mode_role(values["mode"], values["role"])
        validate_identifier(values["dataset"], "dataset")
        validate_identifier(values["reviewer_id"], "reviewer_id")
        return values

    def serve_static(self, path: str) -> None:
        relative = "index.html" if path in ("", "/") else path.lstrip("/")
        target = (self.server.static_dir / relative).resolve()
        static_root = self.server.static_dir.resolve()
        if static_root not in target.parents and target != static_root:
            self.send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)
            return
        if not target.is_file():
            self.send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)
            return
        content_type = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        if content_type.startswith("text/") or content_type in {"application/javascript", "application/json"}:
            content_type += "; charset=utf-8"
        self.send_bytes(target.read_bytes(), content_type)

    def send_json(self, payload: Any, status: HTTPStatus = HTTPStatus.OK) -> None:
        self.send_bytes(
            json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            "application/json; charset=utf-8",
            status=status,
        )

    def send_bytes(
        self,
        payload: bytes,
        content_type: str,
        extra_headers: dict[str, str] | None = None,
        status: HTTPStatus = HTTPStatus.OK,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        if extra_headers:
            for key, value in extra_headers.items():
                self.send_header(key, value)
        self.end_headers()
        self.wfile.write(payload)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Local browser tool for clinical correctness review"
    )
    parser.add_argument(
        "--host", default="127.0.0.1", help="Local access only by default"
    )
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    store = AnnotationStore(args.db.resolve())
    catalog = Catalog(args.project_root.resolve(), store)
    datasets = catalog.datasets()
    if not datasets:
        raise SystemExit("No manual_audit input files were found")
    server = AnnotationHTTPServer((args.host, args.port), catalog, STATIC_DIR)
    actual_host, actual_port = server.server_address[:2]
    print(f"Review tool available at: http://{actual_host}:{actual_port}")
    print(f"Local database: {store.db_path}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
