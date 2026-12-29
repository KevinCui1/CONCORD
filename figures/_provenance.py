"""Record the source hashes, JSON field paths and computations behind a display."""

from __future__ import annotations

import csv
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "figures" / "out"


class FieldPathError(KeyError):
    """A requested field path is absent from, or malformed for, an artifact."""

    def __str__(self) -> str:  # KeyError repr-quotes its message; undo that.
        return self.args[0] if self.args else ""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(REPO_ROOT), *args],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


_SEGMENT_RE = re.compile(
    r"""
      \['(?P<quoted>(?:[^']|'')*)'\]   # ['literal key']  -- '' escapes one quote
    | (?P<plain>[^.\[]+)               # ordinary dotted component
    """,
    re.VERBOSE,
)


def split_path(path: str) -> list[str]:
    """Split a field path into components.

    Dots separate components, but several artifacts use dict keys that *contain*
    a literal dot -- the G2 stress-grid cells are keyed ``1000g_eur|tau2x0.5``,
    and the multi-causal cells ``K=2|ld=1000g_eur|tau2f=0.5``. Those keys are
    unreachable by plain dot-splitting, so a component may instead be written in
    bracket-quote form and is then taken literally:

        per_cell_metrics.['1000g_eur|tau2x0.5'].susie_rss.n_loci

    Use :func:`quote_key` to build such a component rather than writing it by hand.
    """
    parts: list[str] = []
    i = 0
    while i < len(path):
        if path[i] == ".":
            i += 1
            continue
        m = _SEGMENT_RE.match(path, i)
        if m is None:
            raise FieldPathError(
                f"malformed field path {path!r}: cannot parse a component at offset {i}"
            )
        if m.group("quoted") is not None:
            parts.append(m.group("quoted").replace("''", "'"))
        else:
            parts.append(m.group("plain"))
        i = m.end()
    if not parts:
        raise FieldPathError(f"empty field path {path!r}")
    return parts


def quote_key(key: str) -> str:
    """Render one dict key as a path component, bracket-quoting it if it needs it."""
    if "." in key or "[" in key or "]" in key:
        return "['" + key.replace("'", "''") + "']"
    return key


def render_path(parts: Sequence[str]) -> str:
    """Inverse of :func:`split_path`."""
    return ".".join(quote_key(str(p)) for p in parts)


def _traverse(root: Any, path: str, artifact_name: str) -> Any:
    """Walk a field path. Integer components index into lists."""
    cur = root
    parts = split_path(path)
    for i, part in enumerate(parts):
        here = render_path(parts[: i + 1])
        if isinstance(cur, dict):
            if part not in cur:
                raise FieldPathError(
                    f"{artifact_name}: field path {path!r} is missing at {here!r}. "
                    f"Keys present at this level: {sorted(map(str, cur))[:25]}"
                )
            cur = cur[part]
        elif isinstance(cur, list):
            try:
                idx = int(part)
            except ValueError:
                raise FieldPathError(
                    f"{artifact_name}: field path {path!r} indexes a list at {here!r} "
                    f"with non-integer key {part!r} (list has {len(cur)} elements)."
                ) from None
            if not -len(cur) <= idx < len(cur):
                raise FieldPathError(
                    f"{artifact_name}: field path {path!r} indexes element {idx} at "
                    f"{here!r} but the list has {len(cur)} elements."
                )
            cur = cur[idx]
        else:
            raise FieldPathError(
                f"{artifact_name}: field path {path!r} descends into a "
                f"{type(cur).__name__} at {here!r}, which is not indexable."
            )
    return cur


class Artifact:
    """A frozen evaluator JSON, read by explicit field path with access recording."""

    def __init__(self, relpath: str | Path) -> None:
        self.relpath = str(relpath)
        self.path = REPO_ROOT / relpath
        if not self.path.exists():
            raise FileNotFoundError(
                f"Source artifact not found: {self.relpath} (looked in {self.path})"
            )
        self.sha256 = sha256_file(self.path)
        with open(self.path) as fh:
            self._data = json.load(fh)
        self.accesses: dict[str, Any] = {}

    def get(self, path: str) -> Any:
        """Read one scalar. Raises if the path is missing or resolves to a container."""
        val = _traverse(self._data, path, self.relpath)
        if isinstance(val, (dict, list)):
            raise FieldPathError(
                f"{self.relpath}: field path {path!r} resolves to a "
                f"{type(val).__name__} of length {len(val)}, not a scalar. "
                f"Use get_list() or get_records()."
            )
        self.accesses[path] = val
        return val

    def get_list(self, path: str) -> list[Any]:
        val = _traverse(self._data, path, self.relpath)
        if not isinstance(val, list):
            raise FieldPathError(
                f"{self.relpath}: field path {path!r} is a {type(val).__name__}, not a list."
            )
        for i, item in enumerate(val):
            if isinstance(item, (dict, list)):
                raise FieldPathError(
                    f"{self.relpath}: {path!r}[{i}] is a {type(item).__name__}; "
                    f"use get_records() for lists of objects."
                )
            self.accesses[f"{path}.{i}"] = item
        return list(val)

    def get_records(self, path: str, fields: Sequence[str]) -> list[dict[str, Any]]:
        """Read selected fields from every object in a list, recording each."""
        val = _traverse(self._data, path, self.relpath)
        if not isinstance(val, list):
            raise FieldPathError(
                f"{self.relpath}: field path {path!r} is a {type(val).__name__}, not a list."
            )
        rows: list[dict[str, Any]] = []
        for i, rec in enumerate(val):
            row: dict[str, Any] = {}
            for f in fields:
                full = f"{path}.{i}.{f}"
                v = _traverse(rec, f, self.relpath)
                if isinstance(v, (dict, list)):
                    raise FieldPathError(
                        f"{self.relpath}: {full!r} resolves to a {type(v).__name__}, "
                        f"not a scalar."
                    )
                self.accesses[full] = v
                row[f] = v
            rows.append(row)
        return rows

    def keys_at(self, path: str = "") -> list[str]:
        """Exploration helper for interactive use. Not for use inside display scripts."""
        node = self._data if path == "" else _traverse(self._data, path, self.relpath)
        if isinstance(node, dict):
            return sorted(map(str, node))
        if isinstance(node, list):
            return [f"[0..{len(node) - 1}]"]
        return [repr(node)]


class Display:
    """One manuscript display item: its artifacts, its plotted values, its sidecars."""

    def __init__(self, name: str, script: str, description: str = "") -> None:
        self.name = name
        self.script = script
        self.description = description
        self._artifacts: list[Artifact] = []
        self._derived: dict[str, dict[str, Any]] = {}
        OUT_DIR.mkdir(parents=True, exist_ok=True)

    def artifact(self, relpath: str | Path) -> Artifact:
        a = Artifact(relpath)
        self._artifacts.append(a)
        return a

    def derived(self, key: str, value: Any, formula: str) -> Any:
        """Record a value computed by this script rather than read from an artifact."""
        self._derived[key] = {"value": value, "formula": formula}
        return value

    def write_data(self, rows: Iterable[dict[str, Any]], fieldnames: Sequence[str]) -> Path:
        """Write the numbers actually drawn, one row per plotted element."""
        path = OUT_DIR / f"{self.name}_data.csv"
        rows = list(rows)
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(fieldnames))
            w.writeheader()
            w.writerows(rows)
        return path

    def write_provenance(self, notes: str | list[str] | None = None) -> Path:
        if isinstance(notes, str):
            notes = [notes]
        try:
            import matplotlib

            mpl_version = matplotlib.__version__
        except ImportError:
            mpl_version = None
        payload = {
            "display": self.name,
            "description": self.description,
            "generated_by": self.script,
            "command": f"python -m {self.script.removesuffix('.py').replace('/', '.')}",
            "git_commit": _git("rev-parse", "HEAD"),
            "git_dirty": bool(_git("status", "--porcelain")),
            "python": sys.version.split()[0],
            "matplotlib": mpl_version,
            "notes": notes or [],
            "sources": [
                {
                    "path": a.relpath,
                    "sha256": a.sha256,
                    "n_fields": len(a.accesses),
                    "fields": dict(sorted(a.accesses.items())),
                }
                for a in self._artifacts
            ],
            "derived": self._derived,
        }
        path = OUT_DIR / f"{self.name}_provenance.json"
        with open(path, "w") as fh:
            json.dump(payload, fh, indent=2, sort_keys=False)
            fh.write("\n")
        return path

    def finish(
        self,
        rows: Iterable[dict[str, Any]] | None = None,
        fieldnames: Sequence[str] | None = None,
        notes: str | list[str] | None = None,
    ) -> list[Path]:
        written = []
        if rows is not None:
            if fieldnames is None:
                raise ValueError("fieldnames is required when writing a data sidecar")
            written.append(self.write_data(rows, fieldnames))
        written.append(self.write_provenance(notes))
        return written


def load_provenance(name: str) -> dict[str, Any]:
    with open(OUT_DIR / f"{name}_provenance.json") as fh:
        return json.load(fh)


def list_provenance() -> list[Path]:
    if not OUT_DIR.exists():
        return []
    return sorted(OUT_DIR.glob("*_provenance.json"))
