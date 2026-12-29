import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from glaucoma_outlook.cohort.criterion import (
    ADJ,
    PRESETS,
    field_loss,
    largest_cluster,
    last_onset_free,
    onset_index,
    route,
)
from glaucoma_outlook.data.grid import BLIND_IDX, COORDS, N_POINTS, loc_index

from .helpers import CLUSTER, td

L = loc_index


# ------------------------------------------------------------------ grid adjacency
def test_interior_point_has_eight_neighbours():
    assert sorted(ADJ[L(-3, 9)]) == sorted(
        L(x, y) for x, y in [(-9, 15), (-3, 15), (3, 15), (-9, 9), (3, 9), (-9, 3), (-3, 3), (3, 3)]
    )


def test_neighbours_never_cross_meridian_or_touch_blind_spots():
    assert sorted(ADJ[L(-3, 3)]) == sorted(
        L(x, y) for x, y in [(-9, 9), (-3, 9), (3, 9), (-9, 3), (3, 3)]
    )
    for i, nbs in enumerate(ADJ):
        for j in nbs:
            assert (COORDS[i][1] > 0) == (COORDS[j][1] > 0)
            assert i in ADJ[j]  # symmetric
            assert j not in BLIND_IDX
    assert all(ADJ[b] == () for b in BLIND_IDX)


def test_largest_cluster():
    m = np.zeros(N_POINTS, bool)
    m[[L(-9, 15), L(-3, 15), L(3, 15), L(15, -15)]] = True
    assert largest_cluster(m) == 3


# ------------------------------------------------------------------ the rule
def test_flat_field_has_no_loss():
    assert not field_loss(td())


def test_superior_cluster_with_deep_point_is_loss():
    assert field_loss(td(CLUSTER))


def test_cluster_straddling_meridian_is_not_loss():
    # 2 superior + 1 inferior, all adjacent across y = 0: largest one-hemifield cluster is 2
    assert not field_loss(td({(-9, 3): -12, (-3, 3): -7, (-3, -3): -7}))


def test_scattered_points_are_not_loss():
    assert not field_loss(td({(-9, 21): -12, (9, 9): -7, (-15, -15): -7}))


def test_cluster_without_deep_point_needs_lenient_rule():
    shallow = td({(-9, 15): -6, (-3, 15): -6, (3, 15): -6})
    assert not field_loss(shallow, PRESETS["moderate"])
    assert field_loss(shallow, PRESETS["lenient"])


def test_strict_rule_needs_four_points_and_global_loss():
    four = {(-9, 15): -13, (-3, 15): -7, (3, 15): -7, (-3, 9): -7}
    assert not field_loss(td(CLUSTER), PRESETS["strict"])
    assert not field_loss(td(four), PRESETS["strict"])  # mtd ~ -0.65 > -3 gate
    assert field_loss(td(four, base=-3.5), PRESETS["strict"])


def test_blind_spot_values_are_ignored():
    v = td({(-9, 15): -12, (-3, 15): -7})
    v[list(BLIND_IDX)] = -30  # even if a source filled them, they never count
    assert not field_loss(v)


def test_matrix_input_and_shape_check():
    out = field_loss(np.vstack([td(), td(CLUSTER)]))
    assert out.tolist() == [False, True]
    with pytest.raises(ValueError, match="54"):
        field_loss(np.zeros((2, 52)))


@settings(max_examples=150, deadline=None)
@given(
    base=arrays(float, N_POINTS, elements=st.floats(-15, 5)),
    drop=arrays(float, N_POINTS, elements=st.floats(0, 10)),
    preset=st.sampled_from(list(PRESETS)),
)
def test_more_loss_never_removes_the_flag(base, drop, preset):
    crit = PRESETS[preset]
    if field_loss(base, crit):
        assert field_loss(base - drop, crit)


# ------------------------------------------------------------------ confirmation and routing
@pytest.mark.parametrize(
    ("flags", "onset", "free"),
    [
        ([0, 0, 0], None, 2),
        ([0, 1, 0, 1, 1], 3, 2),  # single flagged test (visit 1) is not onset
        ([0, 0, 1], None, 1),  # last test flagged, unconfirmed
        ([1, 1, 0], 0, -1),  # onset at the first test
        ([1], None, -1),
    ],
)
def test_onset_and_last_onset_free(flags, onset, free):
    assert onset_index(flags) == onset
    assert last_onset_free(flags) == free


def test_route():
    assert route([0, 0]).pathway == "at_risk"
    r = route([0, 0, 1])
    assert (r.pathway, r.needs_confirmation) == ("at_risk", True)
    r = route([0, 1, 1, 0])
    assert (r.pathway, r.onset_visit, r.needs_confirmation) == ("glaucoma", 1, False)
    with pytest.raises(ValueError):
        route([])
