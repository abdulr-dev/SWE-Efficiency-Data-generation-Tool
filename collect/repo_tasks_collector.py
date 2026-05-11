#!/usr/bin/env python3
# Copyright 2026 Google LLC
#
# SPDX-License-Identifier: Apache-2.0
"""Collect performance-oriented PR snapshots without importing ``swefficiency``.

Depends only on PyPI packages: requests, unidiff, tqdm, pandas, certifi (recommended on macOS).

Phase 2 entry (this tree lives beside ``swefficiency``, not inside it):

  python collect/repo_tasks_collector.py matplotlib/matplotlib --token \"$GITHUB_TOKEN\" --artifacts ./out --max-pulls 20

**Why perf-prs can be empty:** (1) the perf-keyword gate often drops batches of recent PRs—use ``--skip-perf-filter``.
(2) when version lookup fails, rows were dropped previously; omit ``--require-version`` *(the default)* to keep those rows anyway.

Version paths live in ``repo_registry.json`` next to this file; extend that file for new repos.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from tqdm import tqdm
from unidiff import PatchSet

try:
    import certifi

    _HAVE_CERTIFI = True
except ImportError:
    certifi = None  # type: ignore[assignment]
    _HAVE_CERTIFI = False

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_REGISTRY = SCRIPT_DIR / "repo_registry.json"
RAWGITHUB = "https://raw.githubusercontent.com"

# --- Perf heuristics (aligned with ``swefficiency.perf_filter.attributes.constants``) ---

VERBATIM_KEYWORDS = ("PERF", "OPTIM")
BASE_PERF_KEYWORDS = (
    "performance",
    "speedup",
    "speeds up",
    "speed-up",
    "speed up",
    "faster",
    "memory",
    "optimize",
    "optimization",
    "profiling",
    "accelerate",
    "fast",
    "runtime",
    "efficiency",
    "benchmark",
    "latency",
    "throughput",
    "parallel",
    "concurrency",
    "cache",
)


def pull_text(val: Any) -> str:
    """Normalize PR title/body: JSON ``null`` and pandas NaN become ``\"\"``."""
    if val is None:
        return ""
    if isinstance(val, float) and pd.isna(val):
        return ""
    return str(val)


def remove_md_comments(s: str) -> str:
    return re.sub(r"<!--.*?-->", "", s, flags=re.DOTALL)


def check_labels(pull: dict, needles: tuple[str, ...]) -> bool:
    raw = pull.get("labels")
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        labs: list[Any] = []
    elif isinstance(raw, list):
        labs = raw
    else:
        labs = []
    labels = [str(l.get("name", "")).lower() for l in labs if isinstance(l, dict)]
    return any(n in lab for n in needles for lab in labels)


def filter_base(pull: dict) -> bool:
    body = pull_text(pull.get("body"))
    title = pull_text(pull.get("title"))
    for item in (body, title):
        low = remove_md_comments(item.lower())
        if any(k in low for k in BASE_PERF_KEYWORDS):
            return True
        if any(k in item for k in VERBATIM_KEYWORDS):
            return True
    return False


def filter_matplotlib(pull: dict) -> bool:
    pt = pull_text(pull.get("title")).lower()
    if check_labels(pull, ("performance",)):
        return True
    return "perf" in pt


def filter_astropy_pull(pull: dict) -> bool:
    pt = pull_text(pull.get("title")).lower()
    if check_labels(pull, ("performance",)):
        return True
    return any(k in pt for k in ("eff", "perf", "speed up"))


def filter_sklearn_pull(pull: dict) -> bool:
    pt = pull_text(pull.get("title")).lower()
    if check_labels(pull, ("performance",)):
        return True
    return any(k in pt for k in ("eff", "perf"))


REPO_SPECIFIC_FILTERS: dict[str, Any] = {
    "matplotlib": filter_matplotlib,
    "astropy": filter_astropy_pull,
    "scikit-learn": filter_sklearn_pull,
    "pandas": lambda p: check_labels(p, ("performance",))
    or any(
        k in pull_text(p.get("title")).lower()
        for k in ("perf", "speed up", "efficiency", "performance")
    ),
    "dask": lambda p: any(
        k in pull_text(p.get("title")).lower()
        for k in ("perf", "speed up", "efficiency", "overhead", "memory")
    ),
    "numpy": lambda p: any(
        k in pull_text(p.get("title")) for k in ("perf", "speed up", "efficiency", "performance")
    ),
    "scipy": lambda p: any(
        k in pull_text(p.get("title")) for k in ("perf", "speed up", "efficiency", "performance")
    ),
}


def perf_repo_key(repo_full: str) -> str:
    """Last path segment matches keys in upstream ``REPO_PERF_FILTERS``."""
    return repo_full.split("/", 1)[-1]


def merge_perf_pr_numbers(repo_full: str, pulls_df: pd.DataFrame) -> set[int]:
    if pulls_df.empty or "number" not in pulls_df.columns:
        return set()
    key = perf_repo_key(repo_full)
    spec = REPO_SPECIFIC_FILTERS.get(key)
    nums_g: set[int] = set()
    if spec is not None:
        m = pulls_df[pulls_df.apply(lambda row: spec(row.to_dict()), axis=1)]
        nums_g = {int(x) for x in m["number"].tolist()}
    m2 = pulls_df[pulls_df.apply(lambda row: filter_base(row.to_dict()), axis=1)]
    nums_p = {int(x) for x in m2["number"].tolist()}
    return nums_g | nums_p


# --- Minimal patch / edit helpers ---

TEST_PATH_MARKERS = ("test", "tests", "e2e", "testing")


def split_patch(code_patch: str) -> tuple[str, str]:
    fix, tst = [], []
    try:
        for hunk in PatchSet(code_patch):
            path_lower = (hunk.path or "").lower()
            block = str(hunk)
            if any(m in path_lower for m in TEST_PATH_MARKERS):
                tst.append(block)
            else:
                fix.append(block)
        return "".join(fix), "".join(tst)
    except Exception:
        return "", ""


def extract_edits(patch: str) -> list[tuple[str, str, str]]:
    """List (source_file, target_file, …) edits; prefers ``PatchSet`` (GitHub-safe)."""
    if not patch or not patch.strip():
        return []
    try:
        edits: list[tuple[str, str, str]] = []
        for pf in PatchSet(patch):
            a = pf.source_file or ""
            b = pf.target_file or ""
            edits.append((a, b, ""))
        return edits
    except Exception:
        pass
    if "diff --git" not in patch:
        return []
    parts = patch.split("diff --git")
    if parts[0] != "":
        return []
    out: list[tuple[str, str, str]] = []
    for blk in parts[1:]:
        blk = blk.strip()
        lines = blk.split("\n")
        if len(lines) < 2:
            continue
        try:
            sf = lines[0].split()[1]
            df = lines[1].split()[1]
        except IndexError:
            continue
        rest = "\n".join(lines[2:])
        out.append((sf, df, rest))
    return out


def is_doc_file(path: str) -> bool:
    return path.endswith((".md", ".rst"))


def has_lock_file_change(path: str) -> bool:
    return path.endswith(".lock")


def session(token: str) -> requests.Session:
    s = requests.Session()
    s.headers.update(
        {
            "Authorization": f"Bearer {token.strip()}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }
    )
    if os.environ.get("SSL_CERT_FILE"):
        pass
    elif _HAVE_CERTIFI:
        os.environ.setdefault("SSL_CERT_FILE", certifi.where())
        s.verify = certifi.where()
    return s


def fetch_diff(s: requests.Session, pull_url: str) -> str:
    r = s.get(
        pull_url,
        headers={
            "Accept": "application/vnd.github.v3.diff",
            "X-GitHub-Api-Version": "2022-11-28",
        },
        timeout=120,
    )
    r.raise_for_status()
    return r.text


def iter_closed_pulls(s: requests.Session, owner: str, repo: str, max_pulls: int | None):
    url = (
        f"https://api.github.com/repos/{owner}/{repo}/pulls"
        f"?state=closed&per_page=100&sort=created&direction=desc"
    )
    count = 0
    while url:
        r = s.get(url, timeout=120)
        if r.status_code == 403 and int(r.headers.get("X-RateLimit-Remaining", "1")) == 0:
            reset = int(r.headers.get("X-RateLimit-Reset", time.time() + 60))
            wait = max(0, reset - int(time.time())) + 2
            time.sleep(min(wait, 600))
            continue
        r.raise_for_status()
        page = r.json()
        if not isinstance(page, list):
            break
        for pull in page:
            yield pull
            count += 1
            if max_pulls is not None and count >= max_pulls:
                return
        url = (r.links or {}).get("next", {}).get("url")


def load_registry(path: Path) -> dict[str, dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def find_version(
    sess: requests.Session, repo_full: str, base_commit: str, reg: dict[str, Any]
) -> str | None:
    cfg = reg.get(repo_full)
    if not cfg:
        return None
    paths = cfg.get("version_paths") or []
    patterns = [re.compile(p) for p in (cfg.get("version_patterns") or [])]

    def keep_major_minor(text: str) -> str:
        return ".".join(text.strip().replace(",", ".").split(".")[:2])

    def scan(text: str) -> str | None:
        z = re.sub(r'""".*?"""', "", text, flags=re.DOTALL)
        for pat in patterns:
            m = pat.search(z)
            if m:
                v = str(m.group(1)).replace(" ", "")
                if "." in v:
                    v = keep_major_minor(v)
                v = re.sub(r"[^0-9\\.]", "", v)
                return v or None
        return None

    for rel in paths:
        u = f"{RAWGITHUB}/{repo_full}/{base_commit}/{rel}"
        t = sess.get(u, timeout=60).text
        v = scan(t)
        if v:
            return v
    return None


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fp:
        for row in rows:
            fp.write(json.dumps(row, ensure_ascii=False) + "\n")


def coerce_issue_numbers(val: Any) -> list[Any]:
    if isinstance(val, float) and pd.isna(val):
        return []
    if val is None:
        return []
    if hasattr(val, "tolist"):
        out = []
        for x in val.tolist():  # type: ignore[attr-defined]
            out.append(x.item() if hasattr(x, "item") else x)
        return out
    if isinstance(val, list):
        return val
    return list(val) if val else []


def perf_filter_instances(
    repo_full: str,
    pulls_df: pd.DataFrame,
    instances: list[dict],
    skip_perf_keyword_filter: bool,
) -> list[dict]:
    if not instances:
        print(f"[info] No task instances to filter for {repo_full} — skipping performance keyword gate.", file=sys.stderr)
        return []
    if skip_perf_keyword_filter:
        allowed = {int(i["pull_number"]) for i in instances}
    else:
        allowed = merge_perf_pr_numbers(repo_full, pulls_df)
    out: list[dict] = []
    for inst in instances:
        pn = int(inst["pull_number"])
        if pn not in allowed:
            continue
        patch = inst.get("patch") or ""
        edits = extract_edits(patch)
        if not edits:
            continue
        if all(is_doc_file(a) or is_doc_file(b) for a, b, _ in edits):
            continue
        if any(has_lock_file_change(a) or has_lock_file_change(b) for a, b, _ in edits):
            continue
        out.append(inst)
    if not out and not skip_perf_keyword_filter:
        print(
            f"[warning] All {len(instances)} task instance(s) were removed by the performance keyword filter. "
            f"None of the merged PRs matched performance-related keywords. "
            f"Try running with 'Skip perf filter' enabled to include all PRs.",
            file=sys.stderr,
        )
    return out


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("repo", help="GitHub slug, e.g. matplotlib/matplotlib")
    p.add_argument("--token", default=os.environ.get("GITHUB_TOKEN"))
    p.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    p.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
    p.add_argument("--max-pulls", type=int, default=None)
    p.add_argument(
        "--skip-perf-filter",
        action="store_true",
        help="Skip title/body perf-keyword gating (union of heuristic PR ids). Keeps merged PRs unless doc-only or lockfile-only.",
    )
    p.add_argument(
        "--require-version",
        action="store_true",
        help="Drop rows when version lookup fails at base_commit (default: keep rows for perf-prs JSONL).",
    )
    args = p.parse_args(argv)

    if not args.token:
        print("GitHub token required: --token or GITHUB_TOKEN", file=sys.stderr)
        return 1

    repo_full = args.repo.strip()
    owner, repo = repo_full.split("/", 1)
    slug = repo_full.replace("/", "__")

    art = args.artifacts
    pr_path = art / "pull_requests" / f"{slug}-prs.jsonl"
    task_all = art / "tasks" / f"{slug}-task-instances.jsonl.all"
    task_tests = art / "tasks" / f"{slug}-task-instances.jsonl"
    attr_out = art / "1_attributes" / f"{slug}-task-instances_attribute.jsonl"
    ver_json = art / "2_versioning" / f"{slug}-task-instances_attribute_versions.json"
    fin_path = art / f"{slug}-perf-prs.jsonl"

    reg = load_registry(args.registry)

    sess = session(args.token)
    pulls_written: list[dict] = []
    pr_path.parent.mkdir(parents=True, exist_ok=True)
    tqdm_kw: dict[str, Any] = {"desc": "Fetching PR metadata", "unit": "pr"}
    if args.max_pulls is not None:
        tqdm_kw["total"] = args.max_pulls
    with pr_path.open("w", encoding="utf-8") as fp:
        for pull in tqdm(iter_closed_pulls(sess, owner, repo, args.max_pulls), **tqdm_kw):
            pull.setdefault("resolved_issues", [])
            fp.write(json.dumps(pull, ensure_ascii=False, default=str) + "\n")
            pulls_written.append(pull)

    if pulls_written:
        pulls_df = pd.DataFrame(pulls_written)
        print(f"[info] Fetched {len(pulls_written)} closed PRs for {repo_full}.", file=sys.stderr)
    else:
        pulls_df = pd.DataFrame(columns=["number", "title", "body", "labels"])
        print(f"[warning] No closed PRs found for {repo_full}. The repo may be empty or the token may lack access.", file=sys.stderr)

    instances_all: list[dict] = []
    instances_with_tests: list[dict] = []
    for pull in tqdm(pulls_written, desc="Patches + instances", unit="pr"):
        if pull.get("merged_at") is None:
            continue
        try:
            diff = fetch_diff(sess, pull["url"])
        except Exception:
            continue
        fix, tst = split_patch(diff)
        if not fix.strip():
            continue
        inst = {
            "repo": repo_full,
            "pull_number": int(pull["number"]),
            "instance_id": f"{slug}-{pull['number']}",
            "issue_numbers": pull.get("resolved_issues") or [],
            "base_commit": pull["base"]["sha"],
            "patch": fix,
            "test_patch": tst or "",
            "problem_statement": "",
            "hints_text": "",
            "created_at": pull.get("created_at"),
        }
        instances_all.append(inst)
        if (tst or "").strip():
            instances_with_tests.append(inst)

    merged_count = sum(1 for p in pulls_written if p.get("merged_at") is not None)
    if merged_count == 0 and pulls_written:
        print(f"[warning] None of the {len(pulls_written)} fetched PRs were merged. No task instances will be generated.", file=sys.stderr)
    elif instances_all == [] and merged_count > 0:
        print(f"[warning] {merged_count} merged PRs found but none produced usable code patches (diffs may be empty or doc-only).", file=sys.stderr)

    write_jsonl(task_all, instances_all)
    write_jsonl(task_tests, instances_with_tests)

    filtered = perf_filter_instances(
        repo_full, pulls_df, instances_all, args.skip_perf_filter
    )
    write_jsonl(attr_out, filtered)

    versioned: list[dict] = []
    for inst in tqdm(filtered, desc="Resolve versions"):
        v = find_version(sess, repo_full, inst["base_commit"], reg)
        row = dict(inst)
        row["version"] = v
        versioned.append(row)

    ver_json.parent.mkdir(parents=True, exist_ok=True)
    with ver_json.open("w", encoding="utf-8") as fp:
        json.dump(versioned, fp, indent=2, ensure_ascii=False)

    resolved_n = sum(1 for row in versioned if row.get("version"))
    print(
        "[collect_perf_standalone] merged_instances=%d perf_gate_after=%d (skip_perf_filter=%s)"
        % (len(instances_all), len(filtered), args.skip_perf_filter),
        file=sys.stderr,
    )
    print(
        "[collect_perf_standalone] version_resolved=%d/%d (--require-version=%s)"
        % (resolved_n, len(versioned), args.require_version),
        file=sys.stderr,
    )

    ver_df = pd.read_json(
        ver_json,
        orient="records",
        lines=False,
        dtype={
            "created_at": str,
            "problem_statement": str,
            "hints_text": str,
            "patch": str,
            "test_patch": str,
            "base_commit": str,
            "repo": str,
            "instance_id": str,
        },
    )
    nonempty = Path(str(ver_json).replace(".json", ".non-empty.jsonl"))
    nonempty.parent.mkdir(parents=True, exist_ok=True)

    if ver_df.empty:
        nonempty.write_text("", encoding="utf-8")
    else:
        nonempty_df = ver_df[ver_df["version"].notna()].copy()
        if nonempty_df.empty:
            nonempty.write_text("", encoding="utf-8")
        else:
            nonempty_df["version"] = nonempty_df["version"].astype(str)
            nonempty_df.to_json(nonempty, lines=True, orient="records")

    fin_path.parent.mkdir(parents=True, exist_ok=True)
    export_n = 0
    with fin_path.open("w", encoding="utf-8") as fp:
        for inst in versioned:
            if args.require_version and not inst.get("version"):
                continue
            export_n += 1
            iq = inst.get("issue_numbers")
            payload = {
                "repo": inst["repo"],
                "pull_number": int(inst["pull_number"]),
                "instance_id": inst["instance_id"],
                "issue_numbers": coerce_issue_numbers(iq),
                "base_commit": inst["base_commit"],
                "patch": inst["patch"],
                "test_patch": inst.get("test_patch") or "",
                "problem_statement": inst.get("problem_statement") or "",
                "hints_text": inst.get("hints_text") or "",
                "created_at": inst.get("created_at") or "",
                "test_cmd": "",
            }
            v = inst.get("version")
            if v:
                payload["version"] = str(v)
            fp.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")

    print(
        f"Wrote PRs→{pr_path}, tasks→{task_all}, perf-filtered→{attr_out}, versions→{ver_json}",
        file=sys.stderr,
    )
    print(
        f"Final: {fin_path} ({export_n} rows). Mirrors ``task-instances`` fields (+ ``test_cmd``, optional ``version``); emitted from RAM so ``created_at`` matches GitHub JSON.",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
