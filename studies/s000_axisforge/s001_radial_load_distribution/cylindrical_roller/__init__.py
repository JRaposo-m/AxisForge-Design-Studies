"""Cylindrical roller bearings (NU, n = 10/9, ISO profile: law Phi of D5): inputs, levels N0-N2, figures."""
from .._base import Family
from .inputs import INPUTS
from .levels import LEVELS

FAMILY = Family(name="cylindrical_roller", kind="roller", n=10 / 9, levels=LEVELS, inputs=INPUTS)
