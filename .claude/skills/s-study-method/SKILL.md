---
name: s-study-method
description: Method for building or restructuring an s study of AxisForge-Design-Studies like s001 (families as runnable sub-studies, frozen inputs objects, generic levels with needs / validated_by, criteria vs rules vs indicators, provenance, generated README results, equivalence runs for refactors, reviews), with s001 as the worked example; use when designing, coding, restructuring or reviewing an s study, after loading studies-structure.
kind: knowledge
status: proposed
date: 2026-11-28
scope: [skills, agents_runner, design-studies, studies, method]
concepts: [study-method, s001, family-study, levels, inputs, rules-vs-indicators, provenance, equivalence, reviews]
summary: Draft repository skill for agents_runner - how to build an s study like s001, with the s001 code at 2977132 as the worked example.
code_as_of: "design-studies refactor/s001-classes HEAD f62df4e (README 9.2 committed 2026-11-27; code and report-grade run at 2977132), not pushed"
---
# Building an s study like s001 (agents_runner)

Load `studies-structure` first (where files go, imports, results). This skill is the method; its sources are the vault
notes `80_Inbox/2026-11-27/study_method/study_method_from_s001.md` (method, José 2026-11-27 14:58),
`80_Inbox/2026-11-27/s001_restructure_plan/` (plan, class design, phases) and
`80_Inbox/2026-11-27/s001_restructure_code/_summary.md` (what was built). cowork plans and explains studies with the
claude.ai skill `thesis-study-method`; this skill is the coding side and does not repeat its teaching format.
Decisions: D-0036 (proposed, amended), D-0043 with its update of 2026-11-27, D-0018 (classes only with state).

## 1. Before code: question, hypotheses, derivations, levels
- One falsifiable question; hypotheses H and approximations A numbered, each with the study that later breaks it.
- Derive before you run: the derivation gives the dimensionless groups to sweep, the one approximation to measure and
  the exact values to judge against (s001: D1 proof of Harris Eq. 7.22, D2 the group s_hat; vault
  `05_Thesis/s001_derivations/`).
- Levels (each: question, cases, criteria fixed before the run, `needs`, `validated_by`):
  N0 one known case validates the solver at the study's conditions; N1 the family collapses on a group;
  N2 where the model and the ratings stop holding; N3 the parameters the library fixes (analytical when the library
  cannot vary them; s001 N3 conformity is ball-only, `ConformityN3`).

## 2. Code shape (template method; s001 at 2977132, lines)
```text
s001_radial_load_distribution/
  README.md            526  contract, sections 1-9; 9.2 generated between markers
  __init__.py           17  __all__: family studies and inputs, FamilyStudy, FamilyInputs, Level, LevelRun, STUDIES
  study.py              33  whole-study CLI: --family --levels --results --export --readme
  _base.py             433  FamilyInputs (frozen, validated, from_json), LevelRun, Level (ABC), FamilyStudy (ABC)
  study_levels.py      229  N0, N1, N2 written once (N2 shared ring steps)
  evaluation.py        491  Ratings, Rule, Rules (+ indicators), judge functions, TOLERANCES
  outputs.py           355  write_level, provenance, report, summary, export, readme_results, plot, jr_curve
  deep_groove/         __init__ 5, inputs 73, study 608 (DeepGrooveStudy, ConformityN3, figures F0-F10)
  cylindrical_roller/  __init__ 6, inputs 78, study 914 (CylindricalRollerStudy, figures F3, F11-F18)
  tests/test_s001.py   713
```
- Abstract parents hold the flow; a family implements only physics and what differs. `FamilyStudy` hooks
  (`_base.py`): `solve`, `bearing`, `groups`, `z_rule`, `geometry`, `case_tags`, `judge_case`, `family_criteria`,
  `analyses`, `case_indicators`, `figures`, `n2_phase_sweep`, `n2_band`, `n2_limits`, `n2_axisforge_band`,
  `n2_records`. Hooks that only read the inputs (`n0_geometry`, `geometries`, `clearances`, `n2_geometries`) have a
  default in the parent (refinement a of the code prompt).
- Generic levels never test the family name; a level only one family has is a class of that family.
- `Level` declares `needs` (data it uses; run in memory if not requested, not written; its provenance goes into the
  dependent level's provenance) and `validated_by` (reported, not run; compares the commits of design-studies,
  AxisForge and SlipPY).
- Classes only with state (D-0018): the judge is module functions in `evaluation.py`; `Ratings` and `Rules` stay
  classes. Outputs are functions.
- Size: José kept the family `study.py` files at 914 / 608 lines and `evaluation.py` at 491 (D-0043 update item 5,
  2026-11-27 15:48). The method note's "split past about 400 lines" (`figures.py`, `n2.py`, `evaluation_ratings.py`) was
  proposed but not adopted: do not split without a new ruling.
- Shared figure builders only where they save lines in total (s001 has one, `jr_curve`; SRC-08 accepted).

## 3. Inputs objects
One frozen, validated dataclass per family (`deep_groove/inputs.py`, `cylindrical_roller/inputs.py`), data only;
defaults = the study's values; every value marked sourced / ASSUMED / choice. What another study may change is an
input (envelopes, clearance groups, levels, grids, rating sources `C_source`, `C0_source` per family); sourced
constants, tolerances and numerical internals are not. Another study runs a family with its own inputs and folder:
`DeepGrooveStudy(dataclasses.replace(DeepGrooveInputs(), levels=("N1",))).run(results_dir)`; the provenance rebuilds
the inputs with `DeepGrooveInputs.from_json(<results>/deep_groove/N1/s001_provenance.json)`.

## 4. Three kinds of checks, never mixed
| kind | question | verdicts | s001 |
|---|---|---|---|
| criteria C / S / B / R (validation) | does the toolchain compute right, against an independent reference | PASS / FAIL / RECORD, tolerances fixed before the run | judge against r101, r002, Harris tables |
| rules A (application limits) | does the standard or rating apply to this case | fire = finding (invalidates the application, not the computation) | A1 St/5 > 1, A2 minimum load, A4 static overload |
| indicators | describe the case | never fire | `phi_zone`, `N_zone`, `N_zone_lo/hi`, `n_load`, `Q1/Q_max`, `Q2/Q_max`, band half-width |
A "rule" that fires on every case is a mis-built indicator (old A3, removed 2026-11-27 10:27). Before making a quantity
a rule, check whether another rule already implies it (St > 5 iff `phi_zone < 0.3994`). Counts of fired rules depend
on the domain: report the boundaries, not the counts.

## 5. Run side and provenance
- `run(results_dir)`; levels are an inputs field (default all); `results/<family>/<level>/` cleared and rewritten.
- Per level: `s001_provenance.json` (commits and dirty flags of the three repositories, Python / NumPy / SciPy /
  Matplotlib versions, date with time zone, run time, tolerances, the inputs object and its hash, named constants,
  dependencies, `validated_by`, figures), the record CSVs (`s001_cases.csv`, `s001_elements.csv`, `s001_judge.csv`,
  `s001_findings.csv`, `s001_criteria.csv`), the level's tables, `s001_report.txt`, `figures/` + `figures.csv`.
- A level without AxisForge cases writes no case CSVs and no empty "PASS 0/0" (SRP-02, SRP-03).
- README 9.2 generated by `--readme` from a clean committed run; `tests/test_s001.py::test_readme_results_block`
  compares it with `results/`.
- Reference runs only in `axisforge-py312` (a run in Python 3.13 gave the B0/B1 difference, SRC-01).

## 6. Restructuring an existing study (equivalence)
1. Baseline: B0 = current results; B1 = fresh run of HEAD into a scratch folder (never `results/`), with a figure-record
   capture (`80_Inbox/2026-11-27/s001_restructure_code/evidence/tools/run_capture.py`).
2. Few groups, one commit each (s001: G1 move + inputs + evaluation, G2 classes and levels, G3 figures, provenance,
   names, G4 physics change and close); the change of numbers in its own commit.
3. After each group: tests (never below the baseline), `tests/test_imports.py`, a full run, `compare_runs.py` against
   B1 column by column (tolerance 0), PNG pixel comparison where figures may change; intended differences written as a
   map (`map_G<n>.py`) and asserted.
4. Abort after two failed attempts on an unlisted difference; resumable through `_progress.md`.
5. `function_map_final.csv`: every old object and where it went, each target checked to exist.

## 7. Reviews
Plan run (read-only) -> Fable review of the plan -> José answers the numbered decisions -> code run -> independent
Fable review of physics jobs (claims checked against the code) -> cowork spot checks -> José. In code loops:
`coder` -> `minimal-reviewer` + `physics-reviewer` (+ `bearing-expert`, `gear-expert`, `slippy-expert` as the
physics needs) -> `coder` applies -> José (`03_Knowledge/tools/claude_code_setup/README.md`).

## 8. Pitfalls met in s001 (study method §7, code summary)
Typed README numbers drifted (4 wrong); N2 read N1 from disk without checking which run wrote it (SRP-01); SlipPY
commit missing from provenance although r101 uses it (SRP-04); diagrams ahead of the run (N2c "real 62xx" while the
geometry is ASSUMED); the wrong environment; a repeated count ("577/577") that was wrong.

## 9. Open for s001 (variables review, D-0043 update item 6)
Roller N2 grid below F_hat 0.1 (N1 reaches 0.015, SRC-07); key `Dw` meaning D_we (SRC-10); ball / roller band
unification (later phase U); real 62xx geometry; ASSUMED roller ranges; A2 0.02 C for rollers; f_c table; D5 text;
export to `07_Data` and merge; old s001 migration M (builders and model to v003); judge through v003 (option B).
