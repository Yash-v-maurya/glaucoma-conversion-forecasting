import pytest
from pydantic import ValidationError

from glaucoma_outlook.data.registry import REGISTRY, Dataset, FileSpec, get_dataset


def test_expected_datasets_and_defaults():
    assert set(REGISTRY) == {"uwhvf", "grape", "harvard_gdp", "rotterdam"}
    assert {k for k, d in REGISTRY.items() if d.default} == {"uwhvf", "grape"}


@pytest.mark.parametrize("ds", REGISTRY.values(), ids=REGISTRY.keys())
def test_entries_revalidate(ds: Dataset):
    Dataset.model_validate(ds.model_dump())


@pytest.mark.parametrize("ds", REGISTRY.values(), ids=REGISTRY.keys())
def test_attribution_present(ds: Dataset):
    assert ds.licence and ds.licence_url and ds.citation and ds.homepage


@pytest.mark.parametrize("ds", REGISTRY.values(), ids=REGISTRY.keys())
def test_urls_are_pinned_not_moving_branches(ds: Dataset):
    for f in ds.files:
        assert "/master/" not in f.url and "/main/" not in f.url, f.url


def test_rotterdam_is_pinned_mirror_with_acknowledgement():
    ds = get_dataset("rotterdam")
    assert ds.access == "direct" and ds.requires_licence_ack and not ds.default
    assert {f.name for f in ds.files} == {"Patients.csv", "VisualFields.csv", "VFPoints.csv"}
    assert "Bryan" in ds.citation and "Research use only" in ds.licence


def test_non_commercial_licences_need_explicit_acceptance():
    for ds in REGISTRY.values():
        if "NC" in ds.licence:
            assert ds.requires_licence_ack and not ds.default


def test_big_files_are_optional():
    for ds in REGISTRY.values():
        for f in ds.files:
            if (f.size or 0) > 500_000_000:
                assert f.optional, f"{ds.key}/{f.name} is large and must be opt-in"


def test_uwhvf_has_core_files():
    names = {f.name for f in get_dataset("uwhvf").files}
    assert {"VF_Data.csv", "Coord_242.csv", "LICENSE"} <= names


def test_unknown_key_lists_known():
    with pytest.raises(KeyError, match="uwhvf"):
        get_dataset("nope")


@pytest.mark.parametrize("bad", ["ABC", "0" * 63, "G" * 64])
def test_bad_sha_rejected(bad):
    with pytest.raises(ValidationError):
        FileSpec(name="x", sha256=bad)


@pytest.mark.parametrize("bad", ["a/b.csv", "..\\x", "", ".."])
def test_path_like_names_rejected(bad):
    with pytest.raises(ValidationError):
        FileSpec(name=bad)


def _base(**kw):
    d = dict(
        key="k",
        title="t",
        role="r",
        licence="l",
        licence_url="u",
        citation="c",
        homepage="h",
        default=False,
    )
    d.update(kw)
    return d


def test_direct_needs_https_and_hash():
    with pytest.raises(ValidationError):
        Dataset(**_base(access="direct", files=[FileSpec(name="a", url="http://x/a")]))
    with pytest.raises(ValidationError):
        Dataset(**_base(access="direct", files=[]))


def test_manual_needs_instructions():
    with pytest.raises(ValidationError):
        Dataset(**_base(access="manual"))


def test_duplicate_file_names_rejected():
    f = FileSpec(name="a", url="https://x/a", sha256="0" * 64)
    with pytest.raises(ValidationError):
        Dataset(**_base(access="direct", files=[f, f]))
