"""Shared fixtures: a throw-away local HTTP server so download tests never touch the internet."""

from __future__ import annotations

import hashlib
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

from glaucoma_outlook.data.registry import Dataset, FileSpec


@pytest.fixture
def http_server(tmp_path: Path):
    root = tmp_path / "server"
    root.mkdir()
    hits: list[str] = []

    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *a, **k):
            super().__init__(*a, directory=str(root), **k)

        def log_message(self, *a):  # keep test output quiet
            pass

        def do_GET(self):
            hits.append(self.path)
            super().do_GET()

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield SimpleNamespace(root=root, url=f"http://127.0.0.1:{srv.server_port}", hits=hits)
    srv.shutdown()
    srv.server_close()


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


@pytest.fixture
def fake_direct(http_server):
    """A two-file direct dataset (one optional) served by the local server.

    `model_construct` skips the registry's https-only rule, which exists for real URLs.
    """
    a, big = b"PatID,Eye\n1,R\n", b"x" * 2048
    (http_server.root / "a.csv").write_bytes(a)
    (http_server.root / "big.bin").write_bytes(big)

    def make(*, ack: bool = False, sha_a: str | None = None) -> Dataset:
        return Dataset.model_construct(
            key="fake",
            title="Fake",
            role="test",
            licence="CC0-1.0" if not ack else "CC-BY-NC-ND-4.0",
            licence_url="https://example.org",
            citation="Fake 2026",
            homepage="https://example.org",
            access="direct",
            default=False,
            requires_licence_ack=ack,
            manual_instructions=None,
            notes="",
            files=[
                FileSpec(name="a.csv", url=f"{http_server.url}/a.csv", sha256=sha_a or sha(a)),
                FileSpec(
                    name="big.bin", url=f"{http_server.url}/big.bin", sha256=sha(big), optional=True
                ),
            ],
        )

    return make


@pytest.fixture
def fake_manual() -> Dataset:
    return Dataset(
        key="manualfake",
        title="Manual",
        role="test",
        licence="terms",
        licence_url="https://x.org",
        citation="Manual 2026",
        homepage="https://x.org",
        access="manual",
        default=False,
        manual_instructions=(
            "Download by hand into {target} then run: outlook data register manualfake"
        ),
    )
