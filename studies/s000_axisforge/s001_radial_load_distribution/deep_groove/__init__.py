"""Deep groove ball bearings (balls, n = 3/2): inputs, levels N0 and N1, figures."""
from .._base import Family
from .inputs import INPUTS
from .levels import LEVELS

FAMILY = Family(name="deep_groove", kind="ball", n=1.5, levels=LEVELS, inputs=INPUTS)
