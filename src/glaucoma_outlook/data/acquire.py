"""Download, verify and record provenance for the registered datasets.

Layout on disk:  <data_dir>/raw/<dataset>/<file>  +  PROVENANCE.json
Nothing is kept unless its SHA-256 matches the pinned value (direct datasets) or the value
recorded at registration (manual datasets).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import pooch
import requests

from glaucoma_outlook import __version__
from glaucoma_outlook.data.registry import Dataset

PROVENANCE = "PROVENANCE.json"
Status = Literal["ok", "missing", "mismatch", "unpinned"]

pooch.get_logger().setLevel("WARNING")


class DataError(RuntimeError):
    """A dataset could not be fetched, registered or verified. The message says what to do."""


class LicenceNotAccepted(DataError):
    """The dataset's licence must be accepted explicitly (e.g. non-commercial terms)."""


@dataclass(frozen=True)
class FileStatus:
    name: str
    status: Status
    expected: str | None = None
    actual: str | None = None
    note: str = ""


# ------------------------------------------------------------------------------------ helpers
def dataset_dir(data_dir: Path, key: str) -> Path:
    return Path(data_dir) / "raw" / key


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _read_provenance(target: Path) -> dict | None:
    p = target / PROVENANCE
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise DataError(f"{p} is corrupted ({e}); delete it and fetch/register again") from e


def _write_provenance(ds: Dataset, target: Path, files: list[dict]) -> None:
    record = {
        "dataset": ds.key,
        "title": ds.title,
        "licence": ds.licence,
        "licence_url": ds.licence_url,
        "citation": ds.citation,
        "homepage": ds.homepage,
        "access": ds.access,
        "recorded_at": _now(),
        "tool": f"glaucoma-outlook {__version__}",
        "files": sorted(files, key=lambda f: f["name"]),
    }
    (target / PROVENANCE).write_text(json.dumps(record, indent=2), encoding="utf-8")


def _data_files(target: Path) -> list[Path]:
    if not target.exists():
        return []
    return sorted(
        p
        for p in target.iterdir()
        if p.is_file() and p.name != PROVENANCE and not p.name.startswith(".")
    )


def _manual_message(ds: Dataset, target: Path) -> str:
    return (ds.manual_instructions or "").format(target=target)


# ------------------------------------------------------------------------------------ verify
def verify(ds: Dataset, data_dir: Path, include_optional: bool = False) -> list[FileStatus]:
    """Recompute SHA-256 of every file and compare with the pinned/recorded value.

    Optional files are checked when present (or when `include_optional`); otherwise skipped.
    Returns an empty list for a manual dataset that has never been downloaded.
    """
    target = dataset_dir(data_dir, ds.key)
    out: list[FileStatus] = []

    if ds.files:  # pinned in the registry
        for f in ds.files:
            path = target / f.name
            if f.optional and not include_optional and not path.exists():
                continue
            if not path.exists():
                out.append(FileStatus(f.name, "missing", f.sha256))
                continue
            actual = sha256_file(path)
            out.append(
                FileStatus(f.name, "ok" if actual == f.sha256 else "mismatch", f.sha256, actual)
            )
        return out

    # manual dataset, not pinned in the registry: compare with what `register` recorded
    prov = _read_provenance(target)
    recorded = {f["name"]: f["sha256"] for f in (prov or {}).get("files", [])}
    on_disk = {p.name: p for p in _data_files(target)}
    for name, expected in recorded.items():
        if name not in on_disk:
            out.append(FileStatus(name, "missing", expected))
        else:
            actual = sha256_file(on_disk[name])
            out.append(
                FileStatus(name, "ok" if actual == expected else "mismatch", expected, actual)
            )
    for name, path in on_disk.items():
        if name not in recorded:
            out.append(
                FileStatus(
                    name,
                    "unpinned",
                    None,
                    sha256_file(path),
                    note=f"not registered; run `outlook data register {ds.key}`",
                )
            )
    return out


def summarize(statuses: list[FileStatus]) -> str:
    """One word for a dataset: ok / missing / modified / unregistered / partial."""
    if not statuses:
        return "missing"
    kinds = {s.status for s in statuses}
    if "mismatch" in kinds:
        return "modified"
    if "unpinned" in kinds:
        return "unregistered"
    if kinds == {"missing"}:
        return "missing"
    if "missing" in kinds:
        return "partial"
    return "ok"


# ------------------------------------------------------------------------------------ fetch
def fetch(
    ds: Dataset,
    data_dir: Path,
    *,
    accept_licence: bool = False,
    include_optional: bool = False,
    progress: bool = False,
) -> list[FileStatus]:
    """Download a direct dataset (or check a manual one) and write PROVENANCE.json.

    Files already present with the right hash are not downloaded again.
    """
    target = dataset_dir(data_dir, ds.key)

    if ds.access == "manual":
        statuses = verify(ds, data_dir)
        if not statuses:
            raise DataError(f"{ds.key} must be downloaded by hand.\n{_manual_message(ds, target)}")
        return statuses

    if ds.requires_licence_ack and not accept_licence:
        raise LicenceNotAccepted(
            f"{ds.key} is licensed {ds.licence}. Read {ds.licence_url} and re-run with "
            f"--accept-licence if your use complies."
        )

    target.mkdir(parents=True, exist_ok=True)
    out: list[FileStatus] = []
    for f in ds.required_files(include_optional):
        assert f.url and f.sha256  # guaranteed by the registry validator
        path = target / f.name
        if path.exists() and sha256_file(path) == f.sha256:
            out.append(FileStatus(f.name, "ok", f.sha256, f.sha256, note="already present"))
            continue
        try:
            pooch.retrieve(
                url=f.url,
                known_hash=f"sha256:{f.sha256}",
                fname=f.name,
                path=target,
                progressbar=progress,
            )
        except ValueError as e:  # pooch: hash mismatch; the bad download is discarded
            raise DataError(
                f"checksum mismatch for {ds.key}/{f.name}: the server sent different bytes "
                f"from the pinned version, so the file was not kept. Details: {e}"
            ) from e
        except (requests.RequestException, OSError) as e:
            raise DataError(f"download failed for {ds.key}/{f.name} from {f.url}: {e}") from e
        out.append(FileStatus(f.name, "ok", f.sha256, f.sha256, note="downloaded"))

    present = [
        {"name": f.name, "url": f.url, "sha256": f.sha256, "size": f.size}
        for f in ds.files
        if (target / f.name).exists()
    ]
    _write_provenance(ds, target, present)
    return out


def register_manual(ds: Dataset, data_dir: Path, *, force: bool = False) -> list[FileStatus]:
    """Record the SHA-256 of every file placed by hand in data/raw/<key>/ (trust on first use)."""
    if ds.access != "manual":
        raise DataError(f"{ds.key} is downloaded automatically; use `outlook data fetch {ds.key}`")
    target = dataset_dir(data_dir, ds.key)
    files = _data_files(target)
    if not files:
        raise DataError(f"no files found in {target}.\n{_manual_message(ds, target)}")

    current = verify(ds, data_dir)
    changed = [s for s in current if s.status in ("mismatch", "missing")]
    if changed and not force:
        names = ", ".join(f"{s.name} ({s.status})" for s in changed)
        raise DataError(
            f"{ds.key}: files differ from the earlier registration: {names}. If you replaced "
            f"them on purpose, re-run with --force."
        )

    records = [
        {"name": p.name, "url": None, "sha256": sha256_file(p), "size": p.stat().st_size}
        for p in files
    ]
    _write_provenance(ds, target, records)
    return [
        FileStatus(r["name"], "ok", r["sha256"], r["sha256"], note="registered") for r in records
    ]
