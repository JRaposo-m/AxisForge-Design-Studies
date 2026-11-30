---
name: studies-structure
description: Rules of AxisForge-Design-Studies studies/ (r, v, s cases, level folders and numbering, the case template as of 2026-11-27, the layer law with the s -> r allow-list, results/ git-ignored, the studies/outputs library, tests); use before creating, moving, renaming, reviewing or importing between cases, and when a prompt asks for a new case.
kind: knowledge
status: proposed
date: 2026-11-28
scope: [skills, agents_runner, design-studies, studies]
concepts: [studies-structure, case-template, layer-law, levels, numbering, results, outputs-library, tests]
summary: Draft repository skill for agents_runner - the studies/ rules with sources, the 13 disagreements of skill_assessment resolved as of 2026-11-27, open items named.
code_as_of: "design-studies refactor/s001-classes HEAD f62df4e (README 9.2 committed 2026-11-27; code and report-grade run at 2977132), not pushed"
---
# studies/ structure (agents_runner, AxisForge-Design-Studies)

Single sources (this skill cites them in one line each and never restates a decision; when one changes, update the
line): vault `01_Decisions/D-0036_design-studies-numbered-studies.md` (proposed) and
`01_Decisions/D-0036_amendment_notes_2026-10-27.md` (ruled items 1-13); D-0043 and its update of 2026-11-27
(`80_Inbox/2026-11-27/study_method/D-0043_update_2026-11-27.md`, to be appended to D-0043); D-0018 (reuse first),
D-0020 (results git-ignored), D-0022 (notebooks for v); in the repository `studies/README.md` and
`tests/test_imports.py`. Vault paths are relative to `C:/Users/jmrap/Documents/Projeto_Universidade/Tese`.
For how to build an s study like s001, load `s-study-method` after this skill.

**Warning:** the repository file `CLAUDE.local.md` (2026-10-10) still describes the layout before D-0036 (folders
references, validation, studies by family, `_common/`, "no study imports another study"). It is stale: follow this
skill and `studies/README.md`, except two lines of that README not amended yet: "s: ... never calls an r directly"
(the rule in force is `S_USES_R` in `tests/test_imports.py`, José 2026-11-27) and "outputs/ ... (to come at run O1)"
(it exists); its link to the amendment notes points to the inbox of 2026-10-27 (now `01_Decisions/`).

## 1. Where a case goes (D-0036 item 1; amendment item 1)
- Letters: **r** analytical reference (independent judge), **v** validation (AxisForge or SlipPY against a known
  answer), **s** study (open engineering question). Other letters only by a new decision.
- Level = the highest physics the case uses: 0 AxisForge, 1 dry contact, 2 rough contact and wear, 3 lubrication,
  4 system, 5 optimisation. Folders `references/v_numerical/v000_axisforge/`, `references/v_numerical/v100_dry_contact/`, `s000_axisforge/`, `s100_dry_contact/`, ...;
  a series or level folder exists only when it holds a case.
- Number inside its hundred (`s101_` to `s199_`); r cases sit in series folders below
  `studies/references/r_analytical/` (`r000_axisforge/r001_beams`, `r002_load_zone`, `r003_involute`;
  `r100_dry_contact/r101_hertz_contact`, `r102_love_patch`; `r300_lubrication/r301_ehl_film_and_rheology`), numbered
  in the series of the highest physics they give; v cases below `studies/references/v_numerical/` (numbers
  unchanged) (D-0036 amendment 2026-11-29).
- Name: `<letter><NNN>_<what>` in English, snake case; a case is imported as
  `studies.references.r_analytical.<series>.<case>`, `studies.references.v_numerical.<level>.<case>` (r, v) or
  `studies.<level>.<case>` (s), and run as `python -m <that>.study` (`studies/README.md`).
- **One case = one validation or one study** (amendment item 11). Resolved 2026-11-27: family sub-studies that answer
  the same question are one case (s001 deep groove and cylindrical roller; D-0043 update item 2). The text of item 11
  is not amended yet (open, D-0043 update item 7 does not list it).

## 2. The case template, as of 2026-11-27
Every case is a small repository (amendment item 2): `README.md`, `__init__.py` (public API, explicit imports and
`__all__`), `tests/`, its own data, `results/` (generated, git-ignored, read by no other case).
| letter | files beyond the common ones | source |
|---|---|---|
| r | one module of formulas with sources (a second past about 400 lines), `published/` tables, tests against the printed tables; no `study.py`, no `results/`, no notebook | `studies/README.md`; amendment item 8 |
| v | `construction.py` (system unsolved), `check.py` (`check(system, ...)` -> comparison records, takes any system), `literature/` (published systems + `published/`), `study.py`, `notebook.py` + `notebook.ipynb` (jupytext pair, committed with outputs from a clean run) | amendment items 4, 7, 9; D-0022; e.g. `studies/references/v_numerical/v000_axisforge/v003_iso16281_load_zone/` |
| s with a system (old template) | `construction.py`, `model.py`, `study.py` (or `study/` with `__main__.py` for several steps) | amendment item 7; `studies/README.md`; s002-s006 follow it and are to be redone; s101, s102 too, s103, s104 TO CONFIRM (studies status note) |
| s without a system (new, s001) | `study.py` (whole-study CLI), `_base.py`, `study_levels.py`, `evaluation.py`, `outputs.py`, one sub-package per family with `inputs.py` (frozen dataclass) + `study.py` (family class + entry point); no `construction.py`, no `model.py` | D-0043 update item 2; s001 README section 4 |
Open: whether the s001 shape becomes the template for every new s (also with a system) is not decided; D-0036 item 2
("construction.py in every case") and amendment item 7 are not amended yet. Until José rules, a new s without a
system follows s001; a new s with a system asks José in the plan run.

README sections (vault rule, `studies/README.md`): 1 question or reference, 2 sources, 3 scope, 4 public API, 5 data,
6 criteria, 7 depends on (s001: 7 figures, 8 depends on), 8 how to run, 9 result. Section 9 results are
**generated** from a clean committed run, never typed (decision 11 of the s001 plan, D-0043 update item 3; a run from a
dirty tree never fills it).

## 3. Imports: the layer law (D-0036 item 4; amendment items 6, 13; José's ruling 2026-11-27)
| from \ to | r | v | s (lower number or lower level) | `studies/outputs` | libraries |
|---|---|---|---|---|---|
| r | never another case | never | never | never | only functions in `R_VERIFIED` (today r101 -> `slippy.contact.hertz.hertz_full`, verified 2026-10-27 (size, pressure) and 2026-11-29 (stress closures)); NumPy, SciPy, stdlib; an r is a leaf: any v or s level may use it (amendment 2026-11-29 (c)) |
| v | yes (its `check` calls the matching r) | no other v | no | `common` + `l<M>` for M <= its level | AxisForge, SlipPY, `slippy_bridge` |
| s | **no**, except an r that is the model studied, listed in `S_USES_R` with reason and date (today s001 -> r101, r002, 2026-11-27) | public API (`__init__`) of any v | public API of a lower-numbered s, own or lower level | same as v | same as v |
- Never the `study.py`, tests or results of another case; no cycles (D-0036 item 4).
- `slippy_bridge` and `numerical_solvers` import nothing from `studies` (`tests/test_imports.py`).
- The exception (option C of `80_Inbox/2026-11-27/s001_restructure_plan/layer_law.md`) needs: an `S_USES_R` entry, the
  reason in the case README section "Depends on", José's date. Option B (the judge through v003) is a later phase.
  The amendments of D-0036 item 4 and amendment item 6 are still to be written (D-0043 update item 7): **open as
  text, decided in practice**.
- The vault layer law in `.vault_tools/config.py` changes only with José's permission (00_MANUAL §4).

## 4. No plot, colour or report formatting in a case (amendment items 3, 10)
Plot and report models live in `studies/outputs/`: `common/style/` (`paper.mplstyle`, `thesis_gray.mplstyle`),
`common/figures.py` (naming, saving), `common/plots/`, `l000_axisforge/plots/` (`shaft.py`, `bearing_loads.py`),
`l000_axisforge/reports/application_report.py` (new 2026-11-27), `l100_dry_contact/plots/contact.py`. Every public
function is in the index of `studies/outputs/README.md` (test `studies/outputs/tests/test_index.py`). A case builds
records and calls a model; tables use `axisforge.outputs._format` (`write_records_csv`, `format_table`) directly.
Resolved 2026-11-27: the s001 report formatter and colour maps moved to `studies/outputs` (decisions 9, 10); no
exception to item 3.

## 5. Results (D-0020; s001 decisions 3, 8)
- `results/` inside the case, git-ignored (`.gitignore`: `studies/**/results/`), cleared and rewritten by a run.
- Provenance per level: `<case>_provenance.json` (commits and dirty flags of design-studies, AxisForge, SlipPY;
  versions; the inputs object; named constants; dependencies; `validated_by`) (option D; `_run.json` dropped).
- Figure names: default `<case>_<file>_<function>[_<variant>].png` (amendment item 10); a case may pass `name=` for a
  short name and index its figures in `figures.csv` (s001: `<id>_s001_<dg|cr>_<level>_<what>.png`). The amendment of
  item 10 is still to be written (D-0043 update item 7): open as text.
- Reference runs only inside `axisforge-py312` and from a committed state (the commit is the provenance).

## 6. Tests and checks
| check | command (inside `conda activate axisforge-py312`) |
|---|---|
| every case imports, `__all__` declared, layer law (r rule 13, `S_USES_R`, bridge, `numerical_solvers`) | `python -m pytest tests/test_imports.py` (110 passed at 02e8d14) |
| a case's own tests | `python -m pytest studies/<level>/<case>/tests` (s001: 62 at 2977132) |
| `studies/outputs` index | `python -m pytest studies/outputs/tests` |
| full suite | `python -m pytest -p no:cacheprovider` (testpaths tests, numerical_solvers, studies): 1354 passed, 26 skipped, 24 xfailed, 1 xpassed at 02e8d14 (SlipPY review-fixes-sr1 e68f95d) |
| equivalence of a refactor | the BEM cases v101-v104 are not bit-reproducible (SlipPY pyfftw plans, RR-13): no verdict may change and every differing cell must lie within the dispersion measured at one commit (José 2026-11-29) |
| results not tracked | `git check-ignore -v <case>/results/x` and `git ls-files <case>/results` (read-only) |
| what exists before writing | vault `.vault_tools/query.py find <concept>` (graph as of the L0 commit) |
Changing a case runs its tests and those of the cases that import it (D-0036 item 6).

## 7. Reuse first (D-0018, proposed; `C:/Users/jmrap/Documents/GitHub/CLAUDE.md`)
Search before writing (`query.py find`, grep AxisForge and SlipPY); call > pass other arguments > extend (with OK) >
new. No pass-through wrappers, single-use helpers, a module for a few functions, a class without state. Before a change
that adds more than 3 files or public API: the file list and reused functions, then wait for José.

## 8. Review checklist (one line per rule)
1. Letter, level and number right; name in English; one question per case (family sub-studies allowed).
2. Template of its letter (section 2); README sections 1-9; section 9 results generated, not typed.
3. `tests/test_imports.py` passes; any s -> r import is in `S_USES_R` with reason and date, and in the README.
4. No matplotlib styling, colour maps or report formatting inside the case; models in `studies/outputs` and indexed.
5. `results/` untracked; provenance file per level with all three commits; figures named or indexed.
6. No new object without its D-0018 reason; more than 3 new files -> plan first.
7. Old-template cases (s002-s006, s101, s102; s103, s104 TO CONFIRM) and the old s001 package are not models; do not import the old s001 in
   new code (studies status note section 2).

## 9. The 13 disagreements of `skill_assessment.md` section 5, as of 2026-11-27
| # | topic | resolution | status |
|---|---|---|---|
| 1 | D-0043 "Structure (done)" | family sub-packages, `FamilyStudy` / `Level` abstract classes, `study_levels.py`, `evaluation.py`, `outputs.py` (update item 2) | decided; D-0043 text to append |
| 2 | `construction.py` in every case (D-0036 item 2, B.1/B.2) | s without a system has none (s001) | decided for s001; template rule open |
| 3 | amendment item 7: `study/` folder for several steps | third form: family sub-studies with their own `study.py` | decided for s001; item 7 text open |
| 4 | amendment item 11: one case = one study | family sub-studies of one question are one case | decided in practice; text open |
| 5 | no report formatting in a case | formatter and colour maps moved to `studies/outputs` (decisions 9, 10) | decided, done (91651fd) |
| 6 | s never imports r | exception "r as the model studied", `S_USES_R` (option C) | decided; D-0036 amendment to write (update item 7) |
| 7 | H.3 study base class with question subclasses | superseded by `FamilyStudy` with family subclasses (banner on `classes_and_workflow.md`) | decided |
| 8 | H.5 results list, `_run.json`, long names | `s001_provenance.json` per level, short names + `figures.csv` (decisions 3, 8) | decided; amendment item 10 to write |
| 9 | ratings per level | per family (`C_source`, `C0_source` in the inputs; decision 5) | decided |
| 10 | A3 rule | removed; `phi_zone`, `N_zone`, `n_load`, `Q1/Q_max`, `Q2/Q_max`, band half-width are indicators (update item 1) | decided, done (7ea46a2) |
| 11 | README section 9 typed | 9.2 generated by `--readme` (decision 11) | decided, done (README 9.2 committed f62df4e, 2026-11-27) |
| 12 | `published/` for s tables | s001 keeps sourced tables as inputs defaults; `published/` stays for r and v | open (flagged, no change proposed) |
| 13 | H.4 `outputs.common.reports` | does not exist; s001 writes criteria with `write_records_csv` | no change (H.4 is a plan) |
