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
# # v301 smooth point: circular EHL film against Venner and Lubrecht 2000
#
# **Question.** Does SlipPY, through `studies.methods.l300_lubrication`, reproduce the converged central and minimum
# film of Venner's own circular EHL code (Venner and Lubrecht 2000, Tables 6.9-6.15; `M` 20 and 200, `L` 10, Barus
# incompressible and Roelands with Dowson-Higginson), on the same grid spacing?
#
# **Criteria (README section 6, fixed before the first run).** C0 converged and load error <= 1e-5; C1 `H_c` and
# C2 `H_m` within 1 % of the book at `n_x` 129 (the book's 128 x 128). RECORD: the finer grid, Venner and Bos 1994
# Table 3 (errata doubt LP-11), the film fits. SlipPY settings: `rtol_pressure = rtol_interference = 1e-6`,
# `max_it_pressure = 30000`.

# %%
from axisforge.outputs._format import format_table

from studies.references.v_numerical.v300_lubrication.v301_ehl_smooth_point import study

out = study.run()
print(format_table(study.COLUMNS, out["check"]))
print(study.summary(out["check"]))
