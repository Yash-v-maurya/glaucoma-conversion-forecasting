"""M3 on the real data. Opt-in: `uv run pytest -m network`."""

import pytest

from glaucoma_outlook.data import acquire as F
from glaucoma_outlook.data.registry import get_dataset

pytestmark = pytest.mark.network


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    import pandas as pd

    from glaucoma_outlook.cohort.cohorts import build
    from glaucoma_outlook.cohort.splits import freeze
    from glaucoma_outlook.data.harmonise import harmonise, load_visits

    d = tmp_path_factory.mktemp("real")
    F.fetch(get_dataset("uwhvf"), d)
    F.fetch(get_dataset("rotterdam"), d, accept_licence=True)
    harmonise(d)
    report = build(load_visits(d), d)
    eyes = pd.read_parquet(d / "processed" / "eyes.parquet")
    vl = pd.read_parquet(d / "processed" / "visit_labels.parquet")
    splits, _ = freeze(eyes, d)
    return report, vl, splits


def test_exclusions_and_eye_counts(built):
    report, _, _ = built
    assert report["exclusions"]["uwhvf"] == {"implausible_mtd_tests": 29, "eyes_lost": 0}
    assert report["cohorts"]["uwhvf"]["eyes"] == 7_428
    assert report["cohorts"]["rotterdam"]["eyes"] == 278


def test_rule_port_reproduces_legacy_cohort(built):
    """Legacy (eye-level): >= 5 tests, clean first test -> 926 eyes, 304 confirmed converters."""
    _, vl, _ = built
    vl = vl[vl["eye_id"].str.startswith("uwhvf:")]
    n = conv = 0
    for _, g in vl.groupby("eye_id"):
        f = g.sort_values("visit")["field_loss"].to_numpy()
        if len(f) < 5 or f[0]:
            continue
        n += 1
        conv += any(f[i] and f[i + 1] for i in range(1, len(f) - 1))
    assert (n, conv) == (926, 304)


def test_cohort_sizes_and_censoring(built):
    report, _, _ = built
    oc = report["cohorts"]["uwhvf"]["onset_cohort"]
    assert (oc["eyes"], oc["converters"], oc["landmark_rows"]) == (792, 181, 2008)
    assert oc["3y"]["censored"] > 0 and oc["3y"]["labelled"] + oc["3y"]["censored"] == 2008
    assert report["cohorts"]["uwhvf"]["progression_cohort"]["eyes"] == 1_714
    s = report["criterion_sensitivity"]["uwhvf"]
    assert s["lenient"] > s["moderate"] > s["strict"]


def test_splits_on_real_patients(built):
    _, _, splits = built
    a = splits["assignment"]
    groups = [a["test"], *a["folds"]]
    flat = [p for g in groups for p in g]
    assert len(flat) == len(set(flat)) == 3_871  # every UWHVF patient once, no overlap
    assert not any(p.startswith("rotterdam") for p in flat)  # external only
