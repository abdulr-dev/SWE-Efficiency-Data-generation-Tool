"""SWE Efficiency data-generation web UI: collector + previews + exports."""

from __future__ import annotations

import asyncio
import io
import json
import os
import sys
import uuid
import zipfile
from pathlib import Path
from typing import Any, Literal
from urllib.parse import quote

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field, model_validator

BASE = Path(__file__).resolve().parent
COLLECTOR = BASE / "collect" / "repo_tasks_collector.py"
BUNDLED_REGISTRY = BASE / "collect" / "repo_registry.json"
RUNS = Path(os.environ.get("RUNS_DIR", str(BASE / "runs")))
MAX_PREVIEW_BYTES = 4 * 1024 * 1024
EXPORT_JSONL = "jsonl"
EXPORT_ARRAY = "array"
EXPORT_PRETTY = "pretty"
RUN_LOG = "_run.log"
RUN_SCRUBBED = "_run.scrubbed.log"
LOG_TAIL_CHARS = 48_000

JOB_REGISTRY: dict[str, dict[str, Any]] = {}
JOB_SECRETS: dict[str, str] = {}

app = FastAPI(title="SWE Efficiency Data generation tool")
app.mount("/static", StaticFiles(directory=str(BASE / "static")), name="static")
templates = Jinja2Templates(directory=str(BASE / "templates"))


EMPTY_REGISTRY_NAME = "_registry_empty.json"
RegistryMode = Literal["none", "bundled", "custom"]


class RunBody(BaseModel):
    model_config = {"extra": "ignore"}

    repo: str = Field(..., min_length=3, description="owner/name")
    github_token: str = Field(..., min_length=1)
    max_tasks: int | None = Field(None, ge=1, le=5000)
    registry_mode: RegistryMode = Field(
        "none",
        description="none=no version scraping; bundled=shipped JSON; custom=user JSON",
    )
    registry: dict[str, Any] | None = Field(
        None,
        description="Required when registry_mode=custom",
    )
    skip_perf_filter: bool = False
    require_version: bool = False

    @model_validator(mode="after")
    def _registry_for_custom(self) -> RunBody:
        if self.registry_mode == "custom" and not self.registry:
            raise ValueError("registry JSON is required when registry_mode is custom")
        return self


def _registry_path_for_job(job_dir: Path, body: RunBody) -> Path:
    if body.registry_mode == "bundled":
        return BUNDLED_REGISTRY
    if body.registry_mode == "custom":
        return job_dir / "repo_registry.json"
    return job_dir / EMPTY_REGISTRY_NAME


def _write_registry_for_job(job_dir: Path, body: RunBody) -> None:
    path = _registry_path_for_job(job_dir, body)
    if body.registry_mode == "bundled":
        return
    if body.registry_mode == "custom":
        path.write_text(json.dumps(body.registry, indent=2), encoding="utf-8")
        return
    path.write_text("{}\n", encoding="utf-8")


def _list_artifact_files(job_dir: Path) -> list[str]:
    rel: list[str] = []
    skip_root = frozenset(
        {
            "repo_registry.json",
            RUN_LOG,
            RUN_SCRUBBED,
            EMPTY_REGISTRY_NAME,
        },
    )
    for p in sorted(job_dir.rglob("*")):
        if not p.is_file():
            continue
        if p.parent == job_dir and p.name in skip_root:
            continue
        rel.append(str(p.relative_to(job_dir)))
    return rel


def _safe_child(job_dir: Path, rel: str) -> Path:
    target = (job_dir / rel).resolve()
    root = job_dir.resolve()
    if not str(target).startswith(str(root)) or not target.is_file():
        raise HTTPException(status_code=404, detail="Not found")
    return target


def _load_json_records(path: Path, max_records: int) -> tuple[list[dict[str, Any]], bool]:
    truncated = False
    out: list[dict[str, Any]] = []
    suffix = path.suffix.lower()

    if suffix == ".jsonl":
        with path.open("r", encoding="utf-8", errors="replace") as fp:
            for line in fp:
                line = line.strip()
                if not line:
                    continue
                if len(out) >= max_records:
                    truncated = True
                    break
                try:
                    row = json.loads(line)
                    if isinstance(row, dict):
                        out.append(row)
                except json.JSONDecodeError:
                    continue
        return out, truncated

    if suffix == ".json":
        raw = path.read_text(encoding="utf-8")
        obj = json.loads(raw)
        if isinstance(obj, list):
            sliced = obj[:max_records]
            truncated = len(obj) > max_records
            for item in sliced:
                if isinstance(item, dict):
                    out.append(item)
                else:
                    out.append({"value": item})
            return out, truncated
        if isinstance(obj, dict):
            out.append(obj)
            return out, truncated
        out.append({"value": obj})
        return out, truncated

    return [], False


def _truncate_preview_row(row: dict[str, Any], max_str: int = 140) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in row.items():
        if isinstance(v, str) and len(v) > max_str:
            out[k] = v[: max_str - 1] + "…"
        else:
            out[k] = v
    return out


def _records_for_export(path: Path, cap: int = 500_000) -> list[dict[str, Any]]:
    rows, _ = _load_json_records(path, cap)
    return rows


def _export_payload(path: Path, fmt: Literal["jsonl", "array", "pretty"]) -> tuple[bytes, str, str]:
    base = path.stem
    suf = path.suffix.lower()

    if suf not in {".jsonl", ".json"}:
        raw = path.read_bytes()
        ext = suf or ".dat"
        return raw, "application/octet-stream", f"{base}{ext}"

    if fmt == EXPORT_JSONL and suf == ".jsonl":
        body = path.read_bytes()
        return body, "application/x-ndjson; charset=utf-8", f"{base}.jsonl"

    rows = _records_for_export(path)

    if fmt == EXPORT_JSONL:
        if not rows:
            return (
                b"\n",
                "application/x-ndjson; charset=utf-8",
                f"{base}.empty.jsonl",
            )
        text = "\n".join(json.dumps(r, ensure_ascii=False, default=str) for r in rows) + "\n"
        namesuf = ".as-json-lines.jsonl" if suf == ".json" else ".jsonl.copy.jsonl"
        return text.encode("utf-8"), "application/x-ndjson; charset=utf-8", f"{base}{namesuf}"

    if fmt == EXPORT_ARRAY:
        body = json.dumps(rows, ensure_ascii=False, separators=(",", ":"), default=str).encode(
            "utf-8"
        )
        return body, "application/json; charset=utf-8", f"{base}.array.compact.json"

    body = json.dumps(rows, ensure_ascii=False, indent=2, default=str).encode("utf-8")
    return body, "application/json; charset=utf-8", f"{base}.array.pretty.json"


def _file_rank(path_rel: str) -> tuple[int, str]:
    pref = (
        ("-perf-prs", 0),
        ("tasks/", 1),
        ("pull_requests/", 2),
        ("1_attributes", 3),
        ("2_versioning", 4),
        (".non-empty", 5),
    )
    for needle, idx in pref:
        if needle in path_rel:
            return idx, path_rel
    return 9, path_rel


def _preview_block(rel: str, resolved: Path, limit: int) -> dict[str, Any]:
    blob: dict[str, Any] = {
        "path": rel,
        "kind": resolved.suffix.lower().lstrip("."),
        "skipped": False,
        "truncated": False,
        "records": [],
        "shown": 0,
        "hint": "",
    }

    try:
        st = resolved.stat()
    except OSError:
        blob["skipped"] = True
        blob["hint"] = "Unreadable."
        return blob

    suf = resolved.suffix.lower()
    if suf not in {".jsonl", ".json"}:
        blob["skipped"] = True
        blob["hint"] = "Preview supports JSON Lines or JSON arrays only."
        return blob

    if st.st_size > MAX_PREVIEW_BYTES:
        blob["skipped"] = True
        blob["hint"] = f"Skipped (> {MAX_PREVIEW_BYTES // (1024 * 1024)} MB)."
        return blob

    rows, truncated = _load_json_records(resolved, limit)
    blob["truncated"] = truncated
    blob["records"] = [_truncate_preview_row(r) for r in rows]
    blob["shown"] = len(blob["records"])
    return blob


def _content_disposition_attachment(filename: str) -> dict[str, str]:
    safe = filename.replace('"', "_")
    return {
        "Content-Disposition": f"attachment; filename=\"{safe}\"; filename*=UTF-8''{quote(safe)}",
    }


def _tail_text(path: Path, max_chars: int) -> str:
    try:
        if not path.is_file():
            return ""
        data = path.read_bytes()
        if len(data) > max_chars:
            data = data[-max_chars:]
        return data.decode("utf-8", errors="replace")
    except OSError:
        return ""


def _scrub_token(text: str, token: str) -> str:
    if token and token in text:
        return text.replace(token, "***")
    return text


async def _collector_worker(job_id: str, body: RunBody) -> None:
    job_dir = RUNS / job_id
    log_path = job_dir / RUN_LOG
    scrub_path = job_dir / RUN_SCRUBBED
    meta = JOB_REGISTRY.setdefault(
        job_id,
        {"state": "queued", "exit_code": None, "ok": False, "files": [], "error": ""},
    )
    meta["state"] = "running"

    reg_arg = str(_registry_path_for_job(job_dir, body).resolve())

    cmd = [
        sys.executable,
        str(COLLECTOR),
        body.repo.strip(),
        "--token",
        body.github_token,
        "--artifacts",
        str(job_dir),
        "--registry",
        reg_arg,
    ]
    if body.max_tasks is not None:
        cmd.extend(["--max-pulls", str(body.max_tasks)])
    if body.skip_perf_filter:
        cmd.append("--skip-perf-filter")
    if body.require_version:
        cmd.append("--require-version")

    env = {**os.environ, "PYTHONUNBUFFERED": "1"}

    exit_code = -1
    try:
        with log_path.open("wb") as lf:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                cwd=str(job_dir),
                stdout=lf,
                stderr=asyncio.subprocess.STDOUT,
                env=env,
            )
            ec = await proc.wait()
            exit_code = ec if ec is not None else -1
    except Exception as e:  # noqa: BLE001 — job-level failure surface
        meta["state"] = "failed"
        meta["error"] = str(e)
        meta["exit_code"] = exit_code
        meta["ok"] = False
        meta["files"] = _list_artifact_files(job_dir)
        JOB_SECRETS.pop(job_id, None)
        return

    try:
        raw = log_path.read_text(encoding="utf-8", errors="replace")
        scrub_path.write_text(_scrub_token(raw, body.github_token), encoding="utf-8")
    except OSError:
        pass
    JOB_SECRETS.pop(job_id, None)

    meta["exit_code"] = exit_code
    meta["ok"] = exit_code == 0
    meta["state"] = "done" if exit_code == 0 else "failed"
    meta["files"] = _list_artifact_files(job_dir)


@app.get("/", response_class=HTMLResponse)
async def index(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(request, "index.html", {})


@app.get("/api/default-registry")
async def default_registry() -> Response:
    p = BASE / "collect" / "repo_registry.json"
    if not p.is_file():
        return Response(content="{}", media_type="application/json")
    return Response(content=p.read_text(encoding="utf-8"), media_type="application/json")


@app.post("/api/run")
async def run_collector(body: RunBody) -> JSONResponse:
    if not COLLECTOR.is_file():
        raise HTTPException(status_code=500, detail="Collector script missing")

    job_id = uuid.uuid4().hex
    job_dir = RUNS / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    if body.registry_mode == "bundled" and not BUNDLED_REGISTRY.is_file():
        raise HTTPException(status_code=500, detail="Built-in repo_registry.json missing from collect/")
    _write_registry_for_job(job_dir, body)

    JOB_REGISTRY[job_id] = {
        "state": "queued",
        "exit_code": None,
        "ok": False,
        "files": [],
        "error": "",
    }
    JOB_SECRETS[job_id] = body.github_token

    snap = RunBody.model_validate(body.model_dump())
    asyncio.create_task(_collector_worker(job_id, snap))

    return JSONResponse(
        {
            "started": True,
            "job_id": job_id,
        },
    )


@app.get("/api/jobs/{job_id}/status")
async def job_status(job_id: str) -> JSONResponse:
    job_dir = RUNS / job_id
    if not job_dir.is_dir():
        raise HTTPException(status_code=404)

    meta = JOB_REGISTRY.get(job_id, {})
    secret = JOB_SECRETS.get(job_id, "")
    scrubbed = job_dir / RUN_SCRUBBED
    log_src = scrubbed if scrubbed.is_file() else job_dir / RUN_LOG
    tail = await asyncio.to_thread(_tail_text, log_src, LOG_TAIL_CHARS)
    if secret:
        tail = _scrub_token(tail, secret)

    terminal = meta.get("state") in {"done", "failed"}
    return JSONResponse(
        {
            "job_id": job_id,
            "state": meta.get("state", "running"),
            "ok": meta.get("ok", False),
            "exit_code": meta.get("exit_code"),
            "log_tail": tail,
            "error": meta.get("error", ""),
            "files": meta.get("files", []) if terminal else [],
            "terminal": terminal,
        },
    )


@app.get("/api/jobs/{job_id}/file")
async def download_original(job_id: str, path: str = Query(..., min_length=1)) -> FileResponse:
    job_dir = RUNS / job_id
    if not job_dir.is_dir():
        raise HTTPException(status_code=404)
    resolved = _safe_child(job_dir, path)
    return FileResponse(path=str(resolved), filename=resolved.name)


@app.get("/api/jobs/{job_id}/export")
async def download_export(
    job_id: str,
    path: str = Query(..., min_length=1),
    format: str = Query(EXPORT_JSONL, alias="format"),
) -> Response:
    if format not in (EXPORT_JSONL, EXPORT_ARRAY, EXPORT_PRETTY):
        raise HTTPException(status_code=400, detail="format must be jsonl, array, or pretty")

    job_dir = RUNS / job_id
    if not job_dir.is_dir():
        raise HTTPException(status_code=404)
    resolved = _safe_child(job_dir, path)

    pfmt = format  # EXPORT_JSONL | EXPORT_ARRAY | EXPORT_PRETTY
    body, media_type, filename = _export_payload(resolved, pfmt)
    return Response(content=body, media_type=media_type, headers=_content_disposition_attachment(filename))


@app.get("/api/jobs/{job_id}/data-preview")
async def data_preview(
    job_id: str,
    limit: int = Query(20, ge=1, le=500),
    max_files: int = Query(16, ge=1, le=40),
) -> JSONResponse:
    job_dir = RUNS / job_id
    if not job_dir.is_dir():
        raise HTTPException(status_code=404)

    sorted_files = sorted(
        _list_artifact_files(job_dir),
        key=lambda r: (_file_rank(r)[0], r),
    )
    blobs: list[dict[str, Any]] = []
    for rel in sorted_files[:max_files]:
        resolved = _safe_child(job_dir, rel)
        blobs.append(_preview_block(rel, resolved, limit))
    return JSONResponse({"job_id": job_id, "limit": limit, "files": blobs})


@app.get("/api/jobs/{job_id}/archive.zip")
async def archive_zip(job_id: str) -> Response:
    job_dir = RUNS / job_id
    if not job_dir.is_dir():
        raise HTTPException(status_code=404)

    buf = io.BytesIO()
    manifest = sorted(_list_artifact_files(job_dir))
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for rel in manifest:
            p = job_dir / rel
            try:
                if p.is_file():
                    zf.write(p, arcname=rel)
            except OSError:
                continue
    short = job_id[:10]
    name = f"artifacts-{short}.zip"
    return Response(
        content=buf.getvalue(),
        media_type="application/zip",
        headers=_content_disposition_attachment(name),
    )


@app.get("/api/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}
