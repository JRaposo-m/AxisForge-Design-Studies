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
# # v303 smooth line: line EHL film on a periodic strip against Venner and Bos 1994
#
# **Question.** Does SlipPY, through `studies.methods.l300_lubrication` (one period of a strip periodic along axis 1),
# reproduce the converged central and minimum film of the line EHL contact of Venner and Bos (1994) Table 1 (`M` 20,
# `L` 10, Roelands with Dowson-Higginson, and incompressible)?
#
# **Criteria (README section 6, fixed before the first run).** C0 converged and load error <= 1e-5; C1 `H_c` within 2 %
# and C2 `H_m` within 3 % of the book's finest level on the judged grid 449 x 16; C3 uniformity along the strip <= 1e-3.
# RECORD: the book's level of the same `dX`, finer grid, strip widths, the film fits. SlipPY settings:
# `rtol_pressure = rtol_interference = 1e-6`, `max_it_pressure = 30000`.

# %%
from axisforge.outputs._format import format_table

from studies.references.v_numerical.v300_lubrication.v303_ehl_smooth_line import study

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
