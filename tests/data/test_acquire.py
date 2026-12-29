import json

import pytest

from glaucoma_outlook.data import acquire as F
from glaucoma_outlook.data.registry import get_dataset


def test_download_verify_and_provenance(tmp_path, fake_direct):
    ds = fake_direct()
    res = F.fetch(ds, tmp_path)
    assert [(s.name, s.status, s.note) for s in res] == [("a.csv", "ok", "downloaded")]
    target = F.dataset_dir(tmp_path, "fake")
    assert (target / "a.csv").exists() and not (target / "big.bin").exists()
    prov = json.loads((target / F.PROVENANCE).read_text())
    assert prov["dataset"] == "fake" and prov["citation"] == "Fake 2026"
    assert prov["files"][0]["sha256"] == ds.files[0].sha256
    assert F.summarize(F.verify(ds, tmp_path)) == "ok"


def test_second_fetch_does_not_redownload(tmp_path, fake_direct, http_server):
    ds = fake_direct()
    F.fetch(ds, tmp_path)
    n = len(http_server.hits)
    res = F.fetch(ds, tmp_path)
    assert len(http_server.hits) == n
    assert res[0].note == "already present"


def test_checksum_mismatch_is_rejected_and_not_kept(tmp_path, fake_direct):
    ds = fake_direct(sha_a="0" * 64)
    with pytest.raises(F.DataError, match="checksum mismatch"):
        F.fetch(ds, tmp_path)
    assert not (F.dataset_dir(tmp_path, "fake") / "a.csv").exists()


def test_licence_must_be_accepted(tmp_path, fake_direct, http_server):
    with pytest.raises(F.LicenceNotAccepted, match="--accept-licence"):
        F.fetch(fake_direct(ack=True), tmp_path)
    assert http_server.hits == []
    assert F.fetch(fake_direct(ack=True), tmp_path, accept_licence=True)[0].status == "ok"


def test_optional_files_only_on_request(tmp_path, fake_direct):
    res = F.fetch(fake_direct(), tmp_path, include_optional=True)
    assert {s.name for s in res} == {"a.csv", "big.bin"}


def test_verify_detects_tampering_and_missing(tmp_path, fake_direct):
    ds = fake_direct()
    F.fetch(ds, tmp_path)
    p = F.dataset_dir(tmp_path, "fake") / "a.csv"
    p.write_bytes(b"edited by hand")
    assert F.summarize(F.verify(ds, tmp_path)) == "modified"
    p.unlink()
    assert F.verify(ds, tmp_path)[0].status == "missing"


def test_unreachable_server_gives_clear_error(tmp_path, fake_direct, http_server):
    ds = fake_direct()
    ds.files[0].url = f"{http_server.url}/does-not-exist.csv"
    with pytest.raises(F.DataError, match="download failed"):
        F.fetch(ds, tmp_path)


def test_manual_dataset_explains_what_to_do(tmp_path, fake_manual):
    with pytest.raises(F.DataError) as e:
        F.fetch(fake_manual, tmp_path)
    msg = str(e.value)
    assert str(F.dataset_dir(tmp_path, "manualfake")) in msg and "register" in msg


def test_manual_register_then_verify_then_tamper(tmp_path, fake_manual):
    target = F.dataset_dir(tmp_path, "manualfake")
    target.mkdir(parents=True)
    (target / "vf.csv").write_text("id,td\n1,-3\n")
    assert F.summarize(F.verify(fake_manual, tmp_path)) == "unregistered"

    F.register_manual(fake_manual, tmp_path)
    assert F.summarize(F.verify(fake_manual, tmp_path)) == "ok"
    assert F.summarize(F.fetch(fake_manual, tmp_path)) == "ok"

    (target / "vf.csv").write_text("changed")
    assert F.summarize(F.verify(fake_manual, tmp_path)) == "modified"
    with pytest.raises(F.DataError, match="--force"):
        F.register_manual(fake_manual, tmp_path)
    F.register_manual(fake_manual, tmp_path, force=True)
    assert F.summarize(F.verify(fake_manual, tmp_path)) == "ok"

    (target / "extra.txt").write_text("new")
    assert F.summarize(F.verify(fake_manual, tmp_path)) == "unregistered"


def test_register_empty_manual_dir(tmp_path, fake_manual):
    with pytest.raises(F.DataError, match="no files found"):
        F.register_manual(fake_manual, tmp_path)


def test_register_refuses_direct_datasets(tmp_path):
    with pytest.raises(F.DataError, match="automatically"):
        F.register_manual(get_dataset("uwhvf"), tmp_path)


def test_corrupt_provenance_is_reported(tmp_path, fake_manual):
    target = F.dataset_dir(tmp_path, "manualfake")
    target.mkdir(parents=True)
    (target / F.PROVENANCE).write_text("{not json")
    with pytest.raises(F.DataError, match="corrupted"):
        F.verify(fake_manual, tmp_path)


def test_summarize_states():
    s = F.FileStatus
    assert F.summarize([]) == "missing"
    assert F.summarize([s("a", "ok"), s("b", "missing")]) == "partial"
    assert F.summarize([s("a", "missing")]) == "missing"
    assert F.summarize([s("a", "ok"), s("b", "mismatch")]) == "modified"
