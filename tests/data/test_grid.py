import pytest

from glaucoma_outlook.data import grid


def test_grid_shape_and_blind_spots():
    assert grid.N_POINTS == 54 and len(set(grid.COORDS)) == 54
    assert grid.COORDS[25] == (15, 3) and grid.COORDS[34] == (15, -3)  # LocID 26, 35
    assert len(grid.TESTED_IDX) == 52 and not set(grid.TESTED_IDX) & set(grid.BLIND_IDX)


def test_grid_is_symmetric_about_horizontal_midline():
    assert {(x, -y) for x, y in grid.COORDS} == set(grid.COORDS)


def test_mirroring_is_an_involution_and_maps_left_blind_spot():
    for x, _ in grid.COORDS:
        assert grid.to_canonical_x(grid.to_canonical_x(x, "L"), "L") == x
        assert grid.to_canonical_x(x, "R") == x
    assert grid.loc_index(grid.to_canonical_x(-15, "L"), 3) == grid.BLIND_IDX[0]


def test_off_grid_coordinate_raises():
    with pytest.raises(KeyError, match="not a 24-2 location"):
        grid.loc_index(27, 3)  # exists only in left-eye (native) layout


def test_hemifields_split_26_and_26():
    sup = [i for i in grid.TESTED_IDX if grid.hemifield(i) == "superior"]
    assert len(sup) == 26
