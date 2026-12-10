"""Hugging Face Hub access: metadata, revision pinning, selective download.

Authentication, when needed for a private dataset, comes from ``HF_TOKEN`` /
``HUGGINGFACE_HUB_TOKEN`` in the environment or from a prior ``hf auth login``.
A token is never written to a config file, a manifest or a log line -- only the
boolean *whether* one was present.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..io_utils import read_json

#: File patterns that make up a LeRobot v3.0 dataset, by cost class.
META_PATTERNS = ["meta/*", "meta/**"]
DATA_PATTERNS = ["data/**"]
VIDEO_PATTERNS = ["videos/**"]


class HubUnavailable(RuntimeError):
    """Raised when hub access is needed but impossible (offline / no package)."""


def token_present() -> bool:
    """Whether an HF token is reachable. The value itself is never returned."""
    if os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN"):
        return True
    try:
        from huggingface_hub import get_token
    except Exception:  # pragma: no cover - old/absent hub package
        return False
    try:
        return bool(get_token())
    except Exception:  # pragma: no cover - keyring/permission issues
        return False


@dataclass
class RepoMetadata:
    """Hub-side facts about a dataset or model repo."""

    repo_id: str
    repo_type: str
    revision: str | None
    sha: str | None
    last_modified: str | None
    tags: list[str] = field(default_factory=list)
    card_data: dict[str, Any] = field(default_factory=dict)
    siblings: list[str] = field(default_factory=list)
    card_text: str | None = None

    @property
    def license(self) -> str | None:
        lic = self.card_data.get("license")
        if isinstance(lic, list):
            return ", ".join(str(x) for x in lic) or None
        return str(lic) if lic else None

    @property
    def homepage(self) -> str | None:
        if not self.card_text:
            return None
        m = re.search(r"\*\*Homepage:\*\*\s*(\S+)", self.card_text)
        if m and not m.group(1).startswith("["):
            return m.group(1)
        return None

    @property
    def paper(self) -> str | None:
        if not self.card_text:
            return None
        m = re.search(r"\*\*Paper:\*\*\s*(?:\[[^\]]*\]\()?(\S*?)[\)\s]*$", self.card_text, re.M)
        if m and m.group(1) and not m.group(1).startswith("["):
            return m.group(1)
        for t in self.tags:
            if t.startswith("arxiv:"):
                return f"https://arxiv.org/abs/{t.split(':', 1)[1]}"
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "repo_id": self.repo_id,
            "repo_type": self.repo_type,
            "requested_revision": self.revision,
            "resolved_sha": self.sha,
            "last_modified": self.last_modified,
            "license": self.license,
            "homepage": self.homepage,
            "paper": self.paper,
            "tags": list(self.tags),
            "num_files": len(self.siblings),
        }


def _as_plain_dict(obj: Any) -> dict[str, Any]:
    """Normalise ``cardData`` to a plain dict.

    ``huggingface_hub>=2`` returns a ``DatasetCardData``/``ModelCardData``
    object whose ``__getitem__`` is key-based, so ``dict(obj)`` raises.
    """
    if obj is None:
        return {}
    if isinstance(obj, dict):
        return dict(obj)
    for attr in ("to_dict", "to_yaml_dict"):
        fn = getattr(obj, attr, None)
        if callable(fn):
            try:
                out = fn()
            except Exception:  # pragma: no cover
                continue
            if isinstance(out, dict):
                return out
    data = getattr(obj, "__dict__", None)
    return dict(data) if isinstance(data, dict) else {}


def _api(token: str | bool | None = None):
    try:
        from huggingface_hub import HfApi
    except Exception as exc:  # pragma: no cover
        raise HubUnavailable(
            "huggingface_hub is required for hub access: pip install huggingface_hub"
        ) from exc
    return HfApi(token=token if token is not None else None)


def fetch_repo_metadata(
    repo_id: str,
    *,
    repo_type: str = "dataset",
    revision: str | None = None,
    with_card: bool = True,
) -> RepoMetadata:
    """Read repo metadata without downloading payload files."""
    api = _api()
    try:
        if repo_type == "dataset":
            info = api.dataset_info(repo_id, revision=revision, timeout=30)
        else:
            info = api.model_info(repo_id, revision=revision, timeout=30)
    except Exception as exc:
        raise HubUnavailable(f"could not read {repo_type} {repo_id!r}: {exc}") from exc

    siblings = [s.rfilename for s in (getattr(info, "siblings", None) or [])]
    card_text: str | None = None
    if with_card and "README.md" in siblings:
        try:
            path = download_file(repo_id, "README.md", repo_type=repo_type, revision=revision)
            card_text = Path(path).read_text(encoding="utf-8", errors="replace")
        except Exception:  # card is a nicety, not a requirement
            card_text = None

    return RepoMetadata(
        repo_id=repo_id,
        repo_type=repo_type,
        revision=revision,
        sha=getattr(info, "sha", None),
        last_modified=(
            getattr(info, "lastModified", None) or getattr(info, "last_modified", None)
        )
        and str(getattr(info, "lastModified", None) or getattr(info, "last_modified", None)),
        tags=list(getattr(info, "tags", None) or []),
        card_data=_as_plain_dict(getattr(info, "cardData", None)),
        siblings=siblings,
        card_text=card_text,
    )


def download_file(
    repo_id: str,
    filename: str,
    *,
    repo_type: str = "dataset",
    revision: str | None = None,
    cache_dir: str | None = None,
    local_files_only: bool = False,
) -> str:
    """Download (or reuse the cached copy of) one file."""
    try:
        from huggingface_hub import hf_hub_download
    except Exception as exc:  # pragma: no cover
        raise HubUnavailable("huggingface_hub is required") from exc
    try:
        return hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            repo_type=repo_type,
            revision=revision,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )
    except Exception as exc:
        raise HubUnavailable(f"could not download {repo_id}/{filename}: {exc}") from exc


def fetch_dataset_info_json(
    repo_id: str,
    *,
    revision: str | None = None,
    cache_dir: str | None = None,
    local_files_only: bool = False,
) -> dict[str, Any]:
    """Read ``meta/info.json``, the authoritative feature schema."""
    path = download_file(
        repo_id,
        "meta/info.json",
        repo_type="dataset",
        revision=revision,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
    )
    info = read_json(path)
    if not isinstance(info, dict):
        raise HubUnavailable(f"meta/info.json of {repo_id} is not a JSON object")
    return info


def fetch_tasks(
    repo_id: str,
    *,
    revision: str | None = None,
    cache_dir: str | None = None,
) -> list[str]:
    """Read task strings.

    v3.0 stores them in ``meta/tasks.parquet`` (needs pyarrow); v2.1 used
    ``meta/tasks.jsonl``. Both are optional: a missing task list degrades to
    an empty list plus a manifest warning rather than an error.
    """
    for filename in ("meta/tasks.jsonl", "meta/tasks.parquet"):
        try:
            path = download_file(
                repo_id, filename, repo_type="dataset", revision=revision, cache_dir=cache_dir
            )
        except HubUnavailable:
            continue
        if filename.endswith(".jsonl"):
            rows = []
            for line in Path(path).read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line:
                    import json

                    rows.append(json.loads(line).get("task"))
            return [r for r in rows if r]
        try:
            import pandas as pd

            df = pd.read_parquet(path)
        except Exception:
            # pyarrow missing: the task string is nice-to-have, not critical.
            return []
        for col in ("task", "tasks", "task_description"):
            if col in df.columns:
                return [str(v) for v in df[col].tolist()]
        if df.index.name == "task":
            return [str(v) for v in df.index.tolist()]
        return []
    return []


def _scan_parquet_strings(path: str | Path, *, min_len: int = 10) -> list[str]:
    """Best-effort task extraction from a parquet file without pyarrow.

    Parquet stores short UTF-8 strings uncompressed in the data page for these
    tiny single-column task tables, so a printable-run scan recovers them. Used
    only as a labelled fallback (``tasks_source="byte_scan_fallback"``) on hosts
    where pyarrow is unavailable; install ``svdt[lerobot]`` for the real reader.
    """
    blob = Path(path).read_bytes()
    runs = re.findall(rb"[\x20-\x7e]{%d,}" % min_len, blob)
    drop = (
        "parquet",
        "ARROW:",
        "__index_level",
        "pandas_type",
        "index_columns",
        "field_name",
    )
    out: list[str] = []
    for run in runs:
        text = run.decode("utf-8", "replace")
        if any(d in text for d in drop):
            continue
        if re.fullmatch(r"[A-Za-z0-9+/=]{24,}", text):  # base64 schema blob
            continue
        # Data pages prefix each value with a length byte; strip leading noise
        # up to the first capital letter so the sentence starts cleanly.
        m = re.search(r"[A-Z][A-Za-z0-9 ,.'\-]{%d,}" % min_len, text)
        if not m:
            continue
        cand = m.group(0).strip()
        # A value's length prefix can itself be a printable capital, giving
        # "EOpen the ..." -- drop it when two capitals open the string.
        if len(cand) > 1 and cand[0].isupper() and cand[1].isupper():
            cand = cand[1:]
        out.append(cand)

    # Dictionary page and data page hold the same value, and parquet's internal
    # offsets slice fragments out of it; keep only complete sentences that are
    # not tails of a longer candidate.
    uniq: list[str] = []
    for s in sorted(set(out), key=len, reverse=True):
        if not s.endswith((".", "!", "?")):
            continue
        tails = {s[k:] for k in range(4) if len(s) - k >= 8}
        if any(any(t in kept for t in tails) for kept in uniq):
            continue
        uniq.append(s)
    return uniq


def fetch_tasks_best_effort(
    repo_id: str,
    *,
    revision: str | None = None,
    cache_dir: str | None = None,
) -> tuple[list[str], str]:
    """``(tasks, source)`` where source names how the tasks were obtained."""
    tasks = fetch_tasks(repo_id, revision=revision, cache_dir=cache_dir)
    if tasks:
        return tasks, "parquet_reader"
    try:
        path = download_file(
            repo_id,
            "meta/tasks.parquet",
            repo_type="dataset",
            revision=revision,
            cache_dir=cache_dir,
        )
    except HubUnavailable:
        return [], "unavailable"
    scanned = _scan_parquet_strings(path)
    return scanned, "byte_scan_fallback" if scanned else "unavailable"


def estimate_download_size(
    repo_id: str,
    *,
    revision: str | None = None,
    include_videos: bool = True,
    include_data: bool = True,
) -> dict[str, Any]:
    """Per-class byte totals, so a dry-run can say what a download will cost."""
    api = _api()
    try:
        info = api.dataset_info(
            repo_id, revision=revision, files_metadata=True, timeout=60
        )
    except Exception as exc:
        raise HubUnavailable(f"could not size {repo_id!r}: {exc}") from exc

    buckets = {"meta": 0, "data": 0, "videos": 0, "other": 0}
    counts = {k: 0 for k in buckets}
    for sib in getattr(info, "siblings", None) or []:
        name = sib.rfilename
        size = getattr(sib, "size", None)
        if size is None:
            lfs = getattr(sib, "lfs", None)
            size = (lfs.get("size") if isinstance(lfs, dict) else getattr(lfs, "size", None)) or 0
        bucket = (
            "meta"
            if name.startswith("meta/")
            else "data"
            if name.startswith("data/")
            else "videos"
            if name.startswith("videos/")
            else "other"
        )
        buckets[bucket] += int(size)
        counts[bucket] += 1

    selected = buckets["meta"] + buckets["other"]
    if include_data:
        selected += buckets["data"]
    if include_videos:
        selected += buckets["videos"]
    return {
        "bytes_by_class": buckets,
        "files_by_class": counts,
        "selected_bytes": selected,
        "selected_mb": round(selected / 1e6, 1),
        "selected_gb": round(selected / 1e9, 3),
        "total_bytes": sum(buckets.values()),
        "total_gb": round(sum(buckets.values()) / 1e9, 3),
        "resolved_sha": getattr(info, "sha", None),
    }


def snapshot(
    repo_id: str,
    *,
    revision: str | None = None,
    repo_type: str = "dataset",
    local_dir: str | None = None,
    cache_dir: str | None = None,
    allow_patterns: list[str] | None = None,
    ignore_patterns: list[str] | None = None,
) -> str:
    """Download a subset of a repo. Re-running reuses the cache (idempotent)."""
    try:
        from huggingface_hub import snapshot_download
    except Exception as exc:  # pragma: no cover
        raise HubUnavailable("huggingface_hub is required") from exc
    try:
        return snapshot_download(
            repo_id=repo_id,
            repo_type=repo_type,
            revision=revision,
            local_dir=local_dir,
            cache_dir=cache_dir,
            allow_patterns=allow_patterns,
            ignore_patterns=ignore_patterns,
        )
    except Exception as exc:
        raise HubUnavailable(f"snapshot of {repo_id!r} failed: {exc}") from exc


def human_bytes(n: int | float) -> str:
    n = float(n)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(n) < 1024 or unit == "TiB":
            return f"{n:,.1f} {unit}"
        n /= 1024
    return f"{n:,.1f} TiB"  # pragma: no cover
