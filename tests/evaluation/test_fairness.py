import numpy as np
import pandas as pd

from glaucoma_outlook.evaluation import fairness as FA


def test_age_band():
    assert FA.age_band(np.array([np.nan, 30, 50, 69.9, 70])).tolist() == [
        "unknown", "<50", "50-69", "50-69", ">=70"
    ]  # fmt: skip


def onset_frame(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({"sex_M": (np.arange(n) % 2 == 0).astype(float),
                      "sex_F": (np.arange(n) % 2 == 1).astype(float),
                      "eye_L": 0.0, "age": 60.0, "mtd": 0.5})  # fmt: skip
    p = rng.uniform(0.01, 0.6, n)
    y = (rng.random(n) < p).astype(int)
    d["y_2y"], d["m_2y"], d["p_2y"], d["flag_2y"] = y, 1, p, p >= 0.1
    return d


def test_well_behaved_groups_pass():
    d = onset_frame()
    rep = FA.onset_report(d, FA.onset_groups(d), (2.0,), alpha=0.10)
    assert rep["failures"] == []
    assert set(rep["groups"]["2y"]["sex"]) == {"M", "F"}


def test_each_rule_fires():
    d = onset_frame()
    women = d["sex_F"] == 1
    d.loc[women, "p_2y"] *= 0.3  # under-predicts women, and the flag misses them
    d.loc[women, "flag_2y"] = False
    rules = {(f["group"], f["rule"]) for f in
             FA.onset_report(d, FA.onset_groups(d), (2.0,), 0.10)["failures"]}  # fmt: skip
    assert ("2y sex=F", "calibration_gap") in rules
    assert ("2y sex=F", "missed_converters") in rules
    d = onset_frame()
    women = (d["sex_F"] == 1).to_numpy()
    d.loc[~women, "y_2y"] = (d.loc[~women, "p_2y"] > 0.45).astype(int)  # men: scores separate
    d.loc[women, "p_2y"] = np.random.default_rng(1).permutation(d.loc[women, "p_2y"].to_numpy())
    fails = FA.onset_report(d, FA.onset_groups(d), (2.0,), 0.10)["failures"]
    assert ("2y sex=F", "auroc_gap") in {(f["group"], f["rule"]) for f in fails}


def test_small_groups_are_reported_not_judged():
    d = onset_frame(60)  # 30 per sex: below MIN_ROWS
    d["p_2y"] = 0.9
    rep = FA.onset_report(d, FA.onset_groups(d), (2.0,), 0.10)
    assert rep["failures"] == [] and rep["groups"]["2y"]["sex"]["M"]["n"] == 30


def test_progression_coverage_rule():
    n = 600
    d = pd.DataFrame({"pred": 0.0, "truth": np.r_[np.full(300, 0.5), np.full(300, 3.0)],
                      "half_0.9": 1.0})  # fmt: skip
    g = pd.DataFrame({"sex": ["M"] * 300 + ["F"] * 300})
    rep = FA.progression_report(d, g)
    assert rep["groups"]["sex"]["M"]["coverage_0.9"] == 1.0 and len(d) == n
    assert [f["group"] for f in rep["failures"]] == ["sex=F", "sex=M"]  # 0 % and 100 %
