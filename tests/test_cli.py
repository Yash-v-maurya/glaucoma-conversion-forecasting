from typer.testing import CliRunner

from glaucoma_outlook import __version__
from glaucoma_outlook.cli import app

runner = CliRunner()


def run(*args, tmp_path=None):
    env = {"OUTLOOK_DATA_DIR": str(tmp_path)} if tmp_path else None
    return runner.invoke(app, list(args), env=env)


def test_version():
    r = run("--version")
    assert r.exit_code == 0 and __version__ in r.output


def test_list_shows_all_datasets(tmp_path):
    r = run("data", "list", tmp_path=tmp_path)
    assert r.exit_code == 0
    for key in ("uwhvf", "grape", "harvard_gdp", "rotterdam"):
        assert key in r.output


def test_fetch_requires_names_or_all(tmp_path):
    r = run("data", "fetch", tmp_path=tmp_path)
    assert r.exit_code == 2 and "--all" in r.output


def test_fetch_unknown_dataset(tmp_path):
    assert run("data", "fetch", "nope", tmp_path=tmp_path).exit_code == 2


def test_fetch_non_commercial_needs_acceptance(tmp_path):
    r = run("data", "fetch", "harvard_gdp", tmp_path=tmp_path)
    assert r.exit_code == 1 and "accept-licence" in r.output


def test_rotterdam_info_and_acknowledgement(tmp_path):
    r = run("data", "info", "rotterdam", tmp_path=tmp_path)
    assert r.exit_code == 0 and "Bryan" in r.output and "VFPoints.csv" in r.output
    r = run("data", "fetch", "rotterdam", tmp_path=tmp_path)
    assert r.exit_code == 1 and "accept-licence" in r.output


def test_verify_empty_dir(tmp_path):
    r = run("data", "verify", tmp_path=tmp_path)
    assert r.exit_code == 1 and "fetch --all" in r.output


def test_harmonise_refuses_missing_raw_data(tmp_path):
    r = run("data", "harmonise", tmp_path=tmp_path)
    assert r.exit_code == 1 and "outlook data fetch" in r.output


def test_harmonise_prints_table(tmp_path, monkeypatch):
    from glaucoma_outlook.data import harmonise as H
    from glaucoma_outlook.data.acquire import dataset_dir

    from .data.factories import write_rotterdam, write_uwhvf

    write_uwhvf(dataset_dir(tmp_path, "uwhvf"))
    write_rotterdam(dataset_dir(tmp_path, "rotterdam"))
    real = H.harmonise
    monkeypatch.setattr(H, "harmonise", lambda d, k: real(d, k, check_raw=False))
    r = run("data", "harmonise", tmp_path=tmp_path)
    assert r.exit_code == 0, r.output
    assert "uwhvf" in r.output and "rotterdam" in r.output
    assert (tmp_path / "interim" / "visits.parquet").exists()


def test_register_refuses_direct_dataset(tmp_path):
    r = run("data", "register", "uwhvf", tmp_path=tmp_path)
    assert r.exit_code == 1 and "automatically" in r.output


def test_cohort_build_end_to_end(tmp_path):
    from .cohort.helpers import visits

    v = visits(
        {f"{p}:{e}": [(t, p % 3 == 0 and e == "R" and t >= 3) for t in range(6)]
         for p in range(30) for e in ("R", "L")},
        dataset="uwhvf",
    )  # fmt: skip
    (tmp_path / "interim").mkdir()
    v.to_parquet(tmp_path / "interim" / "visits.parquet", index=False)
    r = run("cohort", "build", tmp_path=tmp_path)
    assert r.exit_code == 0, r.output
    assert "splits created" in r.output and "uwhvf" in r.output
    assert (tmp_path / "processed" / "onset_landmarks.parquet").exists()
    assert "splits unchanged" in run("cohort", "build", tmp_path=tmp_path).output


def test_cohort_build_errors(tmp_path):
    r = run("cohort", "build", tmp_path=tmp_path)
    assert r.exit_code == 1 and "harmonise" in r.output
    assert run("cohort", "build", "--criterion", "nope", tmp_path=tmp_path).exit_code == 1
