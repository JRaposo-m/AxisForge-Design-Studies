"""
Every case package imports, and the layer law holds where an import test can see it (D-0036).

- A case package is ``studies/s<level>/<case>/``, ``studies/references/r_analytical/r<series>/<case>/`` or
  ``studies/references/v_numerical/v<level>/<case>/`` with an ``__init__.py``; it is imported through
  its public API. Case folders without ``__init__.py`` (not migrated yet) are not imported.
- An r module (rule 13 of the D-0036 amendment, AST scan) imports nothing from ``studies`` (no other case, no
  outputs) and only NumPy, SciPy and the standard library, plus the library functions of ``R_VERIFIED``:
  analytical formulas José verified, one entry per function with the date. Relative imports only inside the
  case. The case tests may import the case package itself.
- ``slippy_bridge`` no longer exists (removed in G5 of the no-bridge change): nothing imports it.
- ``studies/methods`` (the function library, D2) imports no case, except r101 from
  ``l100_dry_contact/hertz_tools.py`` (D6: the one wrapper ``hertz(contact, load, materials)``, so no further s
  case needs ``S_USES_R`` for Hertz) and r301 from ``l300_lubrication/ehl.py`` (LD-5: the film scaling). An r imports no ``methods`` (rule 13 above). v and s cases may import it.
- ``numerical_solvers`` imports only NumPy, SciPy, the standard library and, relatively, its own subpackage
  (its tests also pytest and ``numerical_solvers``); its public names are unique, none a subpackage name;
  never ``studies``, SlipPY or AxisForge (the port cross-checks reach AxisForge through
  ``pytest.importorskip``, not an import statement). ``studies`` may import it; an r
  may not (rule 13: ``numerical_solvers`` is neither in ``ALLOWED_IN_R`` nor in ``R_VERIFIED``).
"""
from __future__ import annotations

import ast
import importlib
import importlib.util
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
STUDIES = ROOT / "studies"
R_LEVEL = STUDIES / "references" / "r_analytical"
V_LEVEL = STUDIES / "references" / "v_numerical"
ALLOWED_IN_R = {"numpy", "scipy", "__future__"} | set(sys.stdlib_module_names)
LIBRARIES = {"axisforge", "slippy"}
METHODS = STUDIES / "methods"
# D6 (José 2026-12-01 00:45): the one methods -> r edge, keyed by the module path below studies/methods
# José 2026-12-02 (LD-5 A): l300 reads the film scaling of r301 (one definition of H = h R_x / a^2)
METHODS_USES_R = {"l100_dry_contact/hertz_tools.py": {"r101_hertz_contact"},
                  "l300_lubrication/ehl.py": {"r301_ehl_film_and_rheology"}}
CASE_PREFIXES = ("studies.references.", "studies.s")        # r, v and s cases (studies.s<level>...)
R_VERIFIED = {   # r case -> {library function it may import: date José verified it} (rule 13)
    # against Johnson / Hamrock-Brewe; stress closures from the SlipPY review-fixes-sr1 checks (José 2026-11-29)
    "r101_hertz_contact": {"slippy.contact.hertz.hertz_full":
                           "2026-10-27 (size, pressure); 2026-11-29 (stress closures: SlipPY review-fixes-sr1 checks "
                           "SR1a-12, SR1a-21)"},
}

# cases: s<level>/<case>/, references/r_analytical/r<series>/<case>/, references/v_numerical/v<level>/<case>/;
# studies/outputs holds plot and report models, not cases
CASES = sorted([p.parent for p in STUDIES.glob("s*/*/__init__.py")]
               + [p.parent for p in R_LEVEL.glob("*/*/__init__.py")]
               + [p.parent for p in V_LEVEL.glob("*/*/__init__.py")])


def _imports(path: pathlib.Path):
    """(top-level module name or None, relative level, line, dotted names) of every import in a file; the
    dotted names are ``pkg.mod`` for ``import``, ``pkg.mod.name`` for ``from``."""
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), filename=str(path))):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name.split(".")[0], 0, node.lineno, (alias.name,)
        elif isinstance(node, ast.ImportFrom):
            dotted = tuple(f"{node.module}.{alias.name}" for alias in node.names)
            yield (node.module or "").split(".")[0] or None, node.level, node.lineno, dotted


def _r_modules():
    """Every module of an r case, its tests excluded."""
    return sorted(p for p in R_LEVEL.glob("r*/r*/**/*.py") if "tests" not in p.relative_to(R_LEVEL).parts)


@pytest.mark.parametrize("case", CASES, ids=[c.name for c in CASES])
def test_case_package_imports(case):
    module = importlib.import_module(".".join(case.relative_to(ROOT).parts))
    assert module.__all__, f"{case.name}: the public API is declared in __all__"


@pytest.mark.parametrize("path", _r_modules(), ids=lambda p: p.relative_to(R_LEVEL).as_posix())
def test_r_module_imports_no_study(path):
    bad = [f"line {line}: {name or '.' * level}" for name, level, line, _ in _imports(path)
           if name == "studies" or level > 1]
    assert not bad, f"{path.name} imports from studies/ or outside its case: {bad}"


@pytest.mark.parametrize("path", _r_modules(), ids=lambda p: p.relative_to(R_LEVEL).as_posix())
def test_r_module_imports_only_numpy_scipy_stdlib_and_verified_functions(path):
    verified = R_VERIFIED.get(path.relative_to(R_LEVEL).parts[1], {})
    bad = [f"line {line}: {', '.join(dotted)}" for name, level, line, dotted in _imports(path)
           if level == 0 and name not in ALLOWED_IN_R and name != "studies"
           and not (name in LIBRARIES and all(d in verified for d in dotted))]
    assert not bad, (f"{path.name} imports {bad}: an r case writes the analytical formula itself, or José "
                     f"verifies the library function and it is added to R_VERIFIED with the date")


# An s case does not import r00 directly (D-0036 item 4; amendment item 6: the v is the bridge), except an r used as
# the model the study is about, declared in the case README section 8 (José's ruling of 2026-11-27, layer law
# option C): s case -> {r case: (reason, date)}.
S_USES_R = {
    "s001_radial_load_distribution": {
        "r101_hertz_contact": ("exact Hertz cp of the ball contacts (C6, F6, N3) and the 4200 MPa check of C0; "
                              "through v003 later (option B)", "2026-11-27"),
        "r002_load_zone": ("the analytical load zone studied: master curve D2, continuous ring and roller law D5, "
                          "phase sweep and band of N2; the judge C1, C3, C7 through v003 later (option B)",
                          "2026-11-27"),
    },
}
R_PREFIX = "studies.references.r_analytical."
S_LEVEL = sorted(p for p in STUDIES.glob("s*") if p.is_dir())


def _s_modules():
    """Every module of an s case (``studies/s<level>/<case>/``), its tests excluded."""
    return sorted(p for level in S_LEVEL for p in level.glob("*/**/*.py")
                  if "tests" not in p.relative_to(level).parts)


@pytest.mark.parametrize("path", _s_modules(), ids=lambda p: p.relative_to(STUDIES).as_posix())
def test_s_module_imports_an_r_only_as_the_written_exception(path):
    case = path.relative_to(STUDIES).parts[1]
    allowed = S_USES_R.get(case, {})
    bad = [f"line {line}: {d}" for _, _, line, dotted in _imports(path) for d in dotted
           if d.startswith(R_PREFIX) and (d.split(".") + [""])[4] not in allowed]
    assert not bad, (f"{path.name} imports an r directly {bad}: an s case reaches an r through a v (D-0036), or José "
                     f"rules an exception (the r is the model studied) and it is added to S_USES_R with the date")


def _methods_modules():
    """Every module of the function library, its tests excluded."""
    return sorted(p for p in METHODS.rglob("*.py") if "tests" not in p.relative_to(METHODS).parts)


@pytest.mark.parametrize("path", _methods_modules(), ids=lambda p: p.relative_to(METHODS).as_posix())
def test_methods_import_no_case_except_r101_hertz(path):
    """The library imports no case except its ``METHODS_USES_R`` edges: r101 (D6) and, since LD-5, r301 from
    ``l300_lubrication/ehl.py`` (the name is kept from when r101 was the only edge)."""
    allowed = METHODS_USES_R.get(path.relative_to(METHODS).as_posix(), set())
    bad = [f"line {line}: {d}" for _, _, line, dotted in _imports(path) for d in dotted
           if d.startswith(CASE_PREFIXES)
           and not (d.startswith(R_PREFIX) and (d.split(".") + [""])[4] in allowed)]
    assert not bad, (f"{path.name} imports a case {bad}: the library imports no case; the only edges are "
                     f"hertz_tools -> r101 (D6) and l300 ehl -> r301 (LD-5)")


def test_numerical_solvers_import_only_numpy_scipy_stdlib():
    allowed = {"numpy", "scipy", "__future__"} | set(sys.stdlib_module_names)
    bad = []
    for p in sorted((ROOT / "numerical_solvers").rglob("*.py")):
        rel = p.relative_to(ROOT)
        ok = allowed | ({"pytest", "numerical_solvers"} if "tests" in rel.parts else set())
        bad += [f"{rel.as_posix()}:{line}: {'.' * level}{name or ''}"
                for name, level, line, _ in _imports(p) if (level == 0 and name not in ok) or level > 1]
    assert not bad, ("numerical_solvers imports only numpy, scipy, the standard library and, relatively, its "
                     "own subpackage (tests also pytest and numerical_solvers): " + ", ".join(bad))


def test_numerical_solvers_public_names_unique_and_not_subpackage_names():
    import numerical_solvers
    names = list(numerical_solvers.__all__)
    subs = {p.parent.name for p in (ROOT / "numerical_solvers").glob("*/__init__.py")}
    assert len(names) == len(set(names)) and not set(names) & subs, (
        f"numerical_solvers.__all__ {names}: names unique and none equal to a subpackage {sorted(subs)}")


def test_the_bridge_is_gone():
    """G5: the AxisForge -> SlipPY link is ``studies/methods`` plus AxisForge's own contact geometry; no package
    ``slippy_bridge`` is importable and no module of the repository imports one."""
    assert importlib.util.find_spec("slippy_bridge") is None
    bad = [f"{p.relative_to(ROOT).as_posix()}:{line}"
           for top in ("studies", "numerical_solvers", "tests") for p in sorted((ROOT / top).rglob("*.py"))
           for name, _, line, _ in _imports(p) if name == "slippy_bridge"]
    assert not bad, bad
