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
# # v302 smooth ellipse: elliptical EHL film against Nijenbanning et al. 1994
#
# **Question.** Does SlipPY, through `studies.methods.l300_lubrication`, reproduce the central and minimum film of the two elliptical contacts of
# Kweh et al. (`D` 0.125, rolling along the short axis) as solved by Nijenbanning, Venner and Moes (1994, Table 2, finest level 257 x 1025)?
#
# **Criteria (README section 6, fixed before the first run).** C0 converged and load error <= 1e-5; C1 `H_c` within 3 % and C2 `H_m` within 5 % of the
# paper's level 8, on the judged grid `n_x` 129 (the paper's level 7). RECORD: the level of the same `dX`, Kweh et al., Nijenbanning Eq. (9).
# SlipPY settings: `rtol_pressure = rtol_interference = 1e-6`, `max_it_pressure = 30000`.

# %%
from axisforge.outputs._format import format_table

from studies.references.v_numerical.v300_lubrication.v302_ehl_smooth_ellipse import study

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
