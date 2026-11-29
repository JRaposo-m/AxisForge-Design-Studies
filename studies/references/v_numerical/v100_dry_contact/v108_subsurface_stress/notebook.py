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
# # v108 subsurface stress: numerical superposition against the closed forms
#
# **Question.** Does the subsurface stress field computed from a surface pressure on a grid (SlipPY's Love kernels,
# one convolution per depth, `slippy_bridge.contact.subsurface_stress`) reproduce the closed forms: Love's uniform
# rectangle (r102), the Hertz circle axis and line field (r101, Johnson 1985), Love's uniform circle (Love 1929)?
#
# **Systems.** Prescribed pressures (not solved): one loaded cell; the exact Hertz pressure of a 12.7 mm steel ball
# on a flat (500 N) and of the r101 rollers (1e5 N/m) on a strip 400 b long; a uniform circle (nu 1/4).
#
# **Criteria (README section 6, fixed before the run).** K1, K2 one cell vs r102 within 1e-10 p; H1 (circle axis),
# G1 (d0 = 2 d1), H2 (line section, incl. the sign of the rolling shear), U1 (Love 0.689 p) within 0.01 p0 from
# a/d 32; S1 parity within 1e-12. Coarser grids and the observed order: RECORD.

# %%
from IPython.display import Image, display
from axisforge.outputs._format import format_table

from studies.references.v_numerical.v100_dry_contact.v108_subsurface_stress import study

out = study.run()
print(format_table((("id", "id", "s"), ("a_over_d", "a/d", ".1f"), ("d0_over_d1", "d0/d1", ".2f"),
                    ("quantity", "quantity", "s"), ("measured", "numerical", ".5g"), ("reference", "reference", ".5g"),
                    ("rel_err", "|err|/p0", ".2e"), ("tol", "tol", ".0e"), ("verdict", "verdict", "s")),
                   out["check"]))
print(format_table((("a_over_d_coarse", "a/d from", ".0f"), ("a_over_d_fine", "to", ".0f"), ("status", "status", "s"),
                    ("observed_order", "order", ".3f"), ("extrapolated", "extrapolated", ".6f")), out["convergence"]))

# %% [markdown]
# ## Errors against the grid spacing; the line section (closed form, numerical, difference)

# %%
for path in out["figures"]:
    display(Image(filename=str(path)))

# %%
judged = [r for r in out["check"] if r["verdict"] != "RECORD"]
print(f"judged {len(judged)}, MISS {sum(r['verdict'] == 'MISS' for r in judged)}")
