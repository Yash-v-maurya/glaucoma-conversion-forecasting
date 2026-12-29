import numpy as np
import pandas as pd
import pytest

from glaucoma_outlook.calibration import conformal as CF


def test_conformal_quantile_known_answer():
    s = np.arange(1, 10.0)  # n = 9
    assert CF.conformal_quantile(s, 0.9) == 9  # ceil(10 * 0.9) = 9th smallest
    assert CF.conformal_quantile(s, 0.5) == 5
    assert CF.conformal_quantile(s, 0.95) == np.inf  # not enough rows for that level


def test_group_keys():
    k = CF.groups(np.array([-2.0, -8.0, -15.0]), np.array([0.0, -1.0, -2.5]),
                  np.array([0.5, 2.0, 4.0]))  # fmt: skip
    assert k["g3"].tolist() == ["early|slow|0-1y", "moderate|fast|1-2y", "advanced|fast|3-5y"]
    assert k["g1"].tolist() == ["slow", "fast", "fast"] and (k["g0"] == "all").all()


def synthetic(n: int, seed: int):
    """Most eyes slow (noise SD 1); a minority fast with 3x larger errors than the model thinks."""
    rng = np.random.default_rng(seed)
    fast = rng.random(n) < 0.2
    slope = np.where(fast, -2.0, -0.2)
    horizon = rng.uniform(0.2, 5, n)
    truth = rng.normal(0, np.where(fast, 3.0, 1.0))
    keys = CF.groups(np.full(n, -3.0), slope, horizon)
    return truth, np.zeros(n), np.ones(n), keys


def test_mondrian_covers_each_group_where_global_fails():
    cal, ev = synthetic(20_000, 0), synthetic(20_000, 1)
    out = {}
    for name, min_n in (("mondrian", 100), ("global", 10**9)):
        b = CF.MondrianBands(min_n=min_n).fit(*cal)
        half = {lv: b.half_width(ev[2], ev[3], lv) for lv in CF.LEVELS}
        out[name] = CF.coverage_table(ev[0], ev[1], half, ev[3]["g2"].to_numpy())
    for lv in ("0.5", "0.8", "0.9", "0.95"):
        for g in ("early|fast", "early|slow"):
            assert abs(out["mondrian"][g][lv] - float(lv)) <= 0.02, (g, lv)
    assert out["global"]["early|fast"]["0.9"] < 0.8  # one band for all under-covers fast eyes


def test_small_groups_fall_back_to_speed_then_all():
    keys = CF.groups(np.r_[np.full(300, -3.0), np.full(5, -8.0), [-20.0]],
                     np.r_[np.full(300, -2.0), np.full(5, -2.0), [0.0]],
                     np.full(306, 1.5))  # fmt: skip
    b = CF.MondrianBands(min_n=100).fit(np.ones(306), np.zeros(306), np.ones(306), keys)
    used = b.group_used(keys)
    assert used[0] == "early|fast|1-2y"  # 300 rows: its own quantile
    assert used[300] == "fast"  # 5 moderate-fast rows: pooled with all fast eyes
    assert used[-1] == "all"  # 1 slow row
    d = b.to_dict()
    assert d["n"]["early|fast|1-2y"] == 300 and "moderate|fast" not in d["quantiles"]
    again = CF.MondrianBands.from_dict(d)
    assert np.array_equal(again.half_width(np.ones(306), keys, 0.9),
                          b.half_width(np.ones(306), keys, 0.9))  # fmt: skip


def test_coverage_table_counts_eyes():
    t = CF.coverage_table(np.zeros(4), np.zeros(4), {0.9: np.ones(4)}, np.array(list("aabb")),
                          np.array(["e1", "e1", "e2", "e3"]))  # fmt: skip
    assert t["a"] == {"n": 2, "eyes": 1, "0.9": 1.0} and t["all"]["eyes"] == 3


def test_half_width_scales_with_sd():
    keys = pd.DataFrame({"g3": ["x"] * 200, "g2": ["x"] * 200, "g1": ["x"] * 200,
                         "g0": ["all"] * 200})  # fmt: skip
    rng = np.random.default_rng(0)
    b = CF.MondrianBands(min_n=10).fit(rng.normal(size=200), np.zeros(200), np.ones(200), keys)
    w1 = b.half_width(np.ones(200), keys, 0.9)
    assert b.half_width(np.full(200, 2.0), keys, 0.9) == pytest.approx(2 * w1)
