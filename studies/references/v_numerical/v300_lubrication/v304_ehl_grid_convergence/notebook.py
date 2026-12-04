# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.6
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # v304 grid convergence: smooth EHL film against grid, domain and tolerance
#
# **Question.** How do `H_c` and `H_m` of SlipPY's smooth EHL solve (point: Venner and Lubrecht 2000 case 1; line: Venner and Bos 1994
# Table 1) change with the grid, the inlet length and the solver tolerance?
#
# **Criteria (README section 6, fixed before the first run).** G1 observed order 0.7..2.3; G2 Richardson limit within 1 % of
# the book's converged film; G3 inlet 4.5 -> 6 half-widths within 0.5 %; G4 `rtol` 1e-6 -> 1e-7 within 0.1 %. RECORD: finer grids,
# 3 -> 4.5 half-widths, 1e-5 -> 1e-6, iterations and seconds. G5 is not run.

# %%
from axisforge.outputs._format import format_table

from studies.references.v_numerical.v300_lubrication.v304_ehl_grid_convergence import study

out = study.run()
print(format_table(study.COLUMNS, out["check"]))
print(study.summary(out["check"]))

# %% [markdown]
# ## Figures
# Drawn from the stored fields and records of the run above (`studies.outputs.l300_lubrication.plots.ehl`: monochrome, the
# variables of the sources); the caption under each figure states the case, the grid, the tolerance and the commit.

# %%
from IPython.display import Image, Markdown, display

for row in study.figures():
    display(Image(study.RESULTS / row["file"]))
    display(Markdown(f"**{row['id']}.** {row['caption']}"))
