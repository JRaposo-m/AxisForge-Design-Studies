"""s001 radial load distribution: bearing families and levels onto Harris Eq. 7.22 (README).

Public API: the family studies and their inputs; another study runs a family with its own inputs and folder::

    runs = DeepGrooveStudy(dataclasses.replace(DeepGrooveInputs(), levels=("N1",))).run(my_results_dir)
    runs["N1"].cases

Whole study: ``python -m studies.s000_axisforge.s001_radial_load_distribution.study [--family F] [--level L]``.
"""
from ._base import FamilyInputs, FamilyStudy, Level, LevelRun
from .cylindrical_roller import CylindricalRollerInputs, CylindricalRollerStudy
from .deep_groove import DeepGrooveInputs, DeepGrooveStudy

STUDIES: tuple[type[FamilyStudy], ...] = (DeepGrooveStudy, CylindricalRollerStudy)

__all__ = ["CylindricalRollerInputs", "CylindricalRollerStudy", "DeepGrooveInputs", "DeepGrooveStudy", "FamilyInputs",
           "FamilyStudy", "Level", "LevelRun", "STUDIES"]
