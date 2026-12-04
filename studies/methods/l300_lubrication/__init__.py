"""Level 300, lubricated contact: the SlipPY lubricant of dimensional laws and the steady smooth EHL solve with its record."""
from .ehl import REYNOLDS, SPAN_EHL, EhlResult, node_scale, read_field, solve_ehl, write_field
from .lubricant import slippy_lubricant

__all__ = ["slippy_lubricant", "solve_ehl", "EhlResult", "REYNOLDS", "SPAN_EHL", "node_scale", "write_field", "read_field"]
