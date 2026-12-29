"""M9 local API: valid, invalid and identifier uploads (JSON and CSV), privacy, no engine."""

import asyncio
import json

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from glaucoma_outlook.api import app as A
from glaucoma_outlook.cli import app as cli
from glaucoma_outlook.engine import OutlookResult
from tests.api.test_upload import to_csv
from tests.engine.helpers import field_series, history, toy_engine
from tests.engine.test_outlook import flat, with_loss

CSV = {"Content-Type": "text/csv"}


@pytest.fixture(scope="module")
def client():
    return TestClient(A.create_app(toy_engine()))


@pytest.fixture
def no_engine(tmp_path):
    return TestClient(A.create_app(data_dir=tmp_path))


def test_health_docs_and_template(client, no_engine):
    assert client.get("/health").json()["engine"] == "toy"
    h = no_engine.get("/health").json()
    assert h["status"] == "no engine" and "engine build" in h["message"]
    paths = client.get("/openapi.json").json()["paths"]
    assert {"/validate", "/predict", "/validate/csv", "/predict/csv"} <= set(paths)
    assert "text/csv" in paths["/predict/csv"]["post"]["requestBody"]["content"]
    assert client.get("/docs").status_code == 200
    assert client.get("/template.csv").text.startswith("years,eye,age,sex,td_1,")


def test_predict_json_all_pathways(client):
    for (y, td), pathway in ((flat(5, -1.0), "at_risk"), (with_loss(6), "field_loss")):
        r = client.post("/predict", json=history(y, td))
        assert r.status_code == 200 and r.headers["cache-control"] == "no-store"
        out = OutlookResult.model_validate(r.json())
        assert out.status == "ok" and out.pathway == pathway and "not a diagnosis" in out.disclaimer


def test_out_of_scope_is_200_refused(client):
    y, td = flat(2)
    r = client.post("/predict", json=history(y, td))
    assert r.status_code == 200 and r.json()["status"] == "refused"
    assert "At least 3" in r.json()["reasons"][0]


def test_malformed_json_is_422_without_echo(client):
    y, td = flat()
    h = history(y, td) | {"name": "Jane Doe", "mrn": "998877"}
    r = client.post("/predict", json=h)
    assert r.status_code == 422
    assert "Jane" not in r.text and "998877" not in r.text
    assert {tuple(d["loc"]) for d in r.json()["detail"]} == {("body", "name"), ("body", "mrn")}
    bad = history(y, td)
    bad["visits"][0]["td"] = ["x"] * 54
    r = client.post("/validate", json=bad)
    assert r.status_code == 422 and '"x"' not in r.text


def test_validate_needs_no_engine(no_engine):
    y, td = field_series(5, n=4)
    r = no_engine.post("/validate", json=history(y, td, age=None))
    rep = r.json()
    assert r.status_code == 200 and rep["valid"] and rep["summary"]["tests"] == 4
    assert rep["summary"]["age_given"] is False and "median" in rep["warnings"][0]
    r = no_engine.post("/validate", json=history(y, td) | {"pattern": "30-2"})
    assert r.json()["valid"] is False and "24-2" in r.json()["reasons"][0]
    r = no_engine.post("/predict", json=history(y, td))
    assert r.status_code == 503 and "No outlook engine" in r.json()["detail"]


def test_csv_upload_valid(client):
    y, td = with_loss(6)
    text = to_csv(history(y, td, eye="L"), points=52, extra={"iop": 17})
    r = client.post("/predict/csv", content=text, headers=CSV)
    out = r.json()
    assert r.status_code == 200 and out["pathway"] == "field_loss"
    assert out["warnings"][0] == "Ignored column(s): iop."  # parser warnings come first
    r = client.post("/validate/csv", content=text, headers=CSV)
    assert r.json()["valid"] and r.json()["summary"]["eye"] == "L"


def test_csv_upload_invalid_and_identifiers(client):
    y, td = flat(4)
    h = history(y, td)
    r = client.post("/predict/csv", content=to_csv(h).replace("td_", "sens_"), headers=CSV)
    assert r.status_code == 422 and "sensitivity" in r.json()["detail"][0]
    r = client.post("/predict/csv", content=to_csv(h, extra={"Patient Name": "Jane Doe"}),
                    headers=CSV)  # fmt: skip
    assert r.status_code == 422 and "identifying" in r.text and "Jane" not in r.text
    r = client.post("/validate/csv", content=b"\xff\xfe\x00garbage", headers=CSV)
    assert r.status_code == 422


def test_body_size_limit(client):
    big = "years,eye\n" + "0,R\n" * (A.MAX_BYTES // 4 + 10)
    r = client.post("/predict/csv", content=big, headers=CSV)
    assert r.status_code == 413 and r.headers["cache-control"] == "no-store"


@pytest.mark.parametrize("path", ["/validate", "/predict", "/validate/csv", "/predict/csv"])
def test_body_size_limit_without_content_length(client, path):
    sent = []

    def chunks():  # an iterator body is sent chunked, with no Content-Length
        for _ in range(40):
            sent.append(1)
            yield b" " * (A.MAX_BYTES // 10)

    r = client.post(path, content=chunks(), headers=CSV)
    assert "content-length" not in r.request.headers
    assert r.status_code == 413 and r.headers["cache-control"] == "no-store"


def test_body_limit_stops_reading_early():
    """The rest of an oversized body is never received, and the app is never called."""
    received, sent = [], []

    async def app(scope, receive, send):
        raise AssertionError("the app must not see an oversized body")

    async def receive():
        received.append(1)
        return {"type": "http.request", "body": b"x" * 60, "more_body": True}

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "method": "POST", "path": "/", "headers": []}
    asyncio.run(A.BodyLimit(app, max_bytes=100)(scope, receive, send))
    assert len(received) == 2 and sent[0]["status"] == 413


def test_chunked_body_under_the_limit_is_unchanged(client):
    h = history(*with_loss(5))
    raw = json.dumps(h).encode()
    parts = (raw[i : i + 1000] for i in range(0, len(raw), 1000))
    r = client.post("/predict", content=parts, headers={"Content-Type": "application/json"})
    assert r.status_code == 200 and r.json() == client.post("/predict", json=h).json()


def test_cell_values_are_never_echoed(client):
    h = history(*flat())
    for change in ({"eye": "Jane Doe"}, {"sex": "Jane Doe"}):
        r = client.post("/validate/csv", content=to_csv(h | change), headers=CSV)
        assert "Jane" not in r.text and "not recognised" in r.text
    r = client.post("/predict", json=h | {"pattern": "Jane Doe"})
    assert r.json()["status"] == "refused" and "Jane" not in r.text


def test_nothing_is_written(client, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    y, td = with_loss(5)
    client.post("/predict", json=history(y, td))
    client.post("/predict/csv", content=to_csv(history(y, td)), headers=CSV)
    assert list(tmp_path.iterdir()) == []


def test_serve_binds_to_localhost_only(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr("uvicorn.run", lambda app, **kw: seen.update(kw))
    res = CliRunner().invoke(cli, ["serve", "--port", "8765", "--data-dir", str(tmp_path)])
    assert res.exit_code == 0, res.output
    assert seen["host"] == "127.0.0.1" and seen["port"] == 8765 and seen["access_log"] is False
    res = CliRunner().invoke(cli, ["serve", "--host", "0.0.0.0"])
    assert res.exit_code != 0  # no option to expose it on the network
