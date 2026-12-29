"""The Humphrey 24-2 test grid in canonical right-eye layout.

Location ids are 1-based and follow UWHVF `Coord_242.csv` (row by row, top to bottom, X in
degrees: negative = left of fixation as seen in a right-eye printout). The physiological blind
spot of a right eye is at (+15, +/-3), i.e. LocIDs 26 and 35. Left eyes are converted to this
layout by mirroring X (x -> -x).
"""

from __future__ import annotations

from typing import Literal

# (x, y) in degrees for LocID 1..54, identical to UWHVF Coord_242.csv (verified by a test)
COORDS: tuple[tuple[int, int], ...] = (
    (-9, 21), (-3, 21), (3, 21), (9, 21),
    (-15, 15), (-9, 15), (-3, 15), (3, 15), (9, 15), (15, 15),
    (-21, 9), (-15, 9), (-9, 9), (-3, 9), (3, 9), (9, 9), (15, 9), (21, 9),
    (-27, 3), (-21, 3), (-15, 3), (-9, 3), (-3, 3), (3, 3), (9, 3), (15, 3), (21, 3),
    (-27, -3), (-21, -3), (-15, -3), (-9, -3), (-3, -3), (3, -3), (9, -3), (15, -3), (21, -3),
    (-21, -9), (-15, -9), (-9, -9), (-3, -9), (3, -9), (9, -9), (15, -9), (21, -9),
    (-15, -15), (-9, -15), (-3, -15), (3, -15), (9, -15), (15, -15),
    (-9, -21), (-3, -21), (3, -21), (9, -21),
)  # fmt: skip

N_POINTS = len(COORDS)  # 54
BLIND_SPOTS: tuple[int, int] = (26, 35)  # 1-based LocIDs, right-eye layout
BLIND_IDX: tuple[int, int] = (BLIND_SPOTS[0] - 1, BLIND_SPOTS[1] - 1)  # 0-based
TESTED_IDX: tuple[int, ...] = tuple(i for i in range(N_POINTS) if i not in BLIND_IDX)  # 52

_INDEX = {xy: i for i, xy in enumerate(COORDS)}

Eye = Literal["R", "L"]


def to_canonical_x(x: int, eye: Eye) -> int:
    """X in right-eye layout. Left eyes are mirrored."""
    return x if eye == "R" else -x


def loc_index(x: int, y: int) -> int:
    """0-based index of a canonical (right-eye layout) coordinate. Raises KeyError if off-grid."""
    try:
        return _INDEX[(int(x), int(y))]
    except KeyError:
        raise KeyError(f"({x}, {y}) is not a 24-2 location in right-eye layout") from None


def hemifield(i: int) -> Literal["superior", "inferior"]:
    """Hemifield of a 0-based location (y > 0 = superior visual field)."""
    return "superior" if COORDS[i][1] > 0 else "inferior"
