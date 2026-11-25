"""Figure styles of the studies: ``paper.mplstyle`` (PAPER, accepted by Jose 2026-10-17) and the grey
``thesis_gray.mplstyle`` (THESIS, s001 rework 2026-11-25, indicative)."""
from pathlib import Path

__all__ = ["PAPER", "THESIS"]

PAPER = Path(__file__).with_name("paper.mplstyle")      # matplotlib.pyplot.style.context(PAPER)
THESIS = Path(__file__).with_name("thesis_gray.mplstyle")   # grey, s001 load_field / ring_displacement
