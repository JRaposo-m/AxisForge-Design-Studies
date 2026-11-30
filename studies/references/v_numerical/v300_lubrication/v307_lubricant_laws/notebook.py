# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # v307 lubricant laws: AxisForge and SlipPY against r302 and the printed values
#
# **Question.** Do the lubricant laws of AxisForge (`core/lubricants`) and SlipPY (`contact.lubricant_models`)
# reproduce the published laws (r302) and the printed worked values (Houpert 1985, Seabra 2002, ISO/TR 14179-2)?
#
# **Criteria (README section 6, fixed before the run).** L1 law vs r302 with the same constants within rel 1e-12
# (1e-9 for the quadrature of `p_iv`); S1 SlipPY vs AxisForge within 1e-12; R1, R2, R4, R5 printed values at half a
# unit (plus the half units of the printed inputs); R6 the re-hosted Larsson-Andersson reference values within 1e-12.
# Other constant sets, Turbo 33 Z and the Seeton rows: RECORD.

# %%
from axisforge.outputs._format import format_table

from studies.references.v_numerical.v300_lubrication.v307_lubricant_laws import study

out = study.run()
print(format_table(study.COLUMNS, out["check"]))
print(study.summary(out["check"]))
