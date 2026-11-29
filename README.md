# AxisForge Design Studies

The proof that [AxisForge](https://github.com/JRaposo-m/AxisForge-Shaft-Bearing-Gear-System-Analysis-Platform)
works — a deterministic, standards-based CAE engine for shafts, rolling bearings
and parallel-axis gear systems — and the place where it is used to answer
engineering questions, including local contact with
[SlipPY](https://github.com/FrictionTribologyEnigma/slippy).

Neither AxisForge nor SlipPY knows this repository exists. Every system here is
built by its own script, directly against the AxisForge API: there is no wrapper
layer between the reader and the library being proven.

## Layout

```
references/     closed-form solutions — the independent judges (beams; Hertz, planned)
slippy_bridge/  the only AxisForge -> SlipPY link: contact cases from AxisForge bearings, surfaces
    contact/README_rough_surfaces.md: no rough-surface code; SlipPY surfaces used as they are.
validation/     AxisForge vs a known answer, criteria fixed before running
    _support/     reports, figures, convergence adapters — for the validation cases only
    shafts/  bearings/  gears/
examples/       the libraries being used, no acceptance criterion (slippy/)
studies/        engineering questions: shafts/ bearings/ gears/ systems/ contact/
style/          axisforge.mplstyle — the one report style
tests/          imports + regression of the validation cases
<case>/results/  (git-ignored) what the scripts of a study or validation case generate, next to
                them (D-0020); examples still write to the old top-level artifacts/
```

**validation vs studies.** If the answer is known (a closed form, a standard's
worked example, a textbook example), it is validation. If it is an open question,
it is a study. **examples** teach how a library is driven.

**Inside a case or study folder:** a README (objective, AxisForge commit,
criteria, files, result), an optional `construction.py` that returns the system
**not solved**, and scripts numbered by stage (`01_…`, `02_…`). Construction is
never shared between folders.

## Dependency rules

| Folder | May import from this repository |
|---|---|
| `references` | nothing |
| `slippy_bridge` | nothing from this repository (imports axisforge and slippy) |
| `validation/<case>` | `references`, `validation._support`, `slippy_bridge`, its own files |
| `examples/<topic>` | `references`, `slippy_bridge`, its own files |
| `studies/<study>` | `references`, `slippy_bridge`, its own files |

No case or study imports another. Checked on every vault sync
(`tools/vault_sync.py`) in the `axisforge-design-studies` vault.

## Coverage — what is proven, and where

| AxisForge capability | Validation | Studies |
|---|---|---|
| Shaft FEM, Euler–Bernoulli / Timoshenko, point loads | `validation/shafts/fem_uniform_radial_load` | `studies/shafts/slenderness_eb_vs_timoshenko` (planned) |
| Shaft FEM, stepped sections, distributed loads | `validation/shafts/fem_stepped_distributed_gear` | — |
| Mesh convergence (GCI) | both shaft cases, notebook 02 (verification) | — |
| Fatigue | — | `studies/shafts/stepped_fatigue_fillet` (planned) |
| Bearings — ISO 281 life | `validation/bearings/iso281_catalogue_life` (planned) | — |
| Bearings — ISO/TS 16281 load distribution | `validation/bearings/iso16281_harris_examples` (planned) | `studies/bearings/clearance_load_distribution` (planned) |
| Gears — ISO 6336 | `validation/gears/iso6336_tr30_examples` (planned) | `studies/gears/khbeta_shaft_deflection` (planned) |
| System — hyperstatic shafts | — | `studies/systems/hyperstatic_reactions_vs_bearing_stiffness` (planned) |
| Contact data for SlipPY (ADR-002) | — | `studies/contact/ball_on_raceway` (planned) |

## Setup

```bash
git clone https://github.com/JRaposo-m/AxisForge-Shaft-Bearing-Gear-System-Analysis-Platform.git axisforge
git clone <this-repo-url> axisforge-design-studies
cd axisforge-design-studies
pip install -r requirements.txt
pip install -e ../axisforge
pip install -e .                      # references/ and validation/_support/
pip install -e <slippy repo>          # only for examples/slippy and studies/contact
```

Check:

```bash
pytest                                            # imports + regression of the validation cases
pytest --doctest-modules references validation/_support
```

Run a case or study from its own folder (its scripts import `construction` as a
sibling module).

## Notebooks

The `.ipynb` files are paired with `.py` (jupytext `py:percent`). Edit either;
jupytext keeps them in sync. The `.py` is the one to review in diffs.

## History

- 2026-09-18/19 — repository created with two bridges (`axisforge_bridge`, `slippy_bridge`).
- 2026-10-06 (morning) — bridges reorganised (`common/`, shared construction helpers).
- 2026-10-06 (evening) — bridges removed: a repository of validation cases,
  examples and studies, each building its own system. Reasoning in the project
  doc `design_studies_architecture_next_steps.md` (addendum 2026-10-06, part 2).

## Vault

Obsidian vault at `Projeto_Universidade/axisforge-design-studies/vault`, a sibling
of the AxisForge and SlipPY vaults, generated by the same tools. See
`README_SETUP.md` there.
