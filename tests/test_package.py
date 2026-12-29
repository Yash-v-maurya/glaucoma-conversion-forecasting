import tomllib
from pathlib import Path

import glaucoma_outlook


def test_version_matches_pyproject():
    pyproject = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())
    assert glaucoma_outlook.__version__ == pyproject["project"]["version"]


def test_docstring_states_not_a_diagnosis():
    assert "does not diagnose" in glaucoma_outlook.__doc__
