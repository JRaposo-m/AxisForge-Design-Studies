# r04 involute

## 1. Reference
Involute geometry of an external or internal cylindrical gear pair (spur or helical, profile-shifted), its path of
contact (points A..E, contact ratios), the flank radii of curvature and specific sliding along the path, the mesh
forces at the working pitch circle, the gear loss factor H_V (Ohlendorf) and the interference limits of the pinion
of an internal gear (SDP-SI / KHK). The independent judge of v107 (FZG contact along the path) and, later, of
AxisForge's H_V (`cylindrical.py:946`, Q53, through a v107 row, D2) and internal pairs (`assemble_pair`,
`_internal_interference`): own formulas, NumPy / SciPy only (amendment rule 13); it never calls AxisForge.

## 2. Sources
ISO 21771:2007 read from the page images (text layer garbled; librarian 2026-10-28; PDF page = document page + 4):
| relation | ISO 21771 | PDF |
|---|---|---|
| `inv(alpha) = tan(alpha) - alpha` | 4.3.9 Eq. (18) | 25 |
| `tan(alpha_n) = tan(alpha_t) cos(beta)` (printed this way round) | 4.3.6 Eq. (14) | 24 |
| `d = z m_n / cos(beta)`; `d_b = d cos(alpha_t)` | Eqs (1), (19) | 18, 25 |
| `tan(beta_b) = tan(beta) cos(alpha_t)`, `sin(beta_b) = sin(beta) cos(alpha_n)` | Eqs (5), (6) | 22 |
| `inv(alpha_wt) = inv(alpha_t) + 2 tan(alpha_n)(x1 + x2)/(z1 + z2)` (zero backlash only) | 5.2.4 Eq. (55) | 33 |
| `d_w = d_b / cos(alpha_wt)`; `a_w = (d_w1 + d_w2)/2` (the form `a cos(alpha_t)/cos(alpha_wt)` is not printed) | Eqs (56)-(58) | 33-34 |
| `d_a = d + 2 (x m_n + h_aP + k m_n)` (h_aP a length; k tip alteration; r04 takes `h_aP = m_n`, `k = 0`) | 4.5.3 Eq. (33) | 28 |
| `p_bt = pi d_b / z` | 4.4.5 Eq. (28) | 27 |
| `g_alpha`, points A..E from T1 (`rho_C1 = d_b1 tan(alpha_wt)/2`, `rho_B1 = rho_E1 - p_et`, `T1T2 = a_w sin(alpha_wt)`) | 5.4.5.2-5.4.5.3 Eqs (77)-(87) | 39-40 |
| `eps_alpha = g_alpha / p_et`, `p_et = p_bt`; `eps_beta = b sin(beta)/(pi m_n)` | Eqs (90), (93) | 41, 42 |
| `rho_y = r_b tan(alpha_yt)` (transverse section) | 4.3.8 Eq. (17) | 25 |
| `zeta1 = 1 - rho2/(u rho1)`, `zeta2 = 1 - u rho1/rho2`, `u = z2/z1` | 5.6.3 Eqs (114)-(115); (52) | 48; 32 |
| `tan(beta_y) = tan(beta) d_y/d` (gives `beta_w`) | 4.3.3 Eq. (8) | 23 |
Not in ISO 21771: the normal-plane radius `rho_n = rho_t / cos(beta_b)` (the convention of AxisForge and the
bridge, D-0035; OPEN R2-11: source to cite), and the mesh forces (`F_t = 2T/d_w`, `F_r = F_t tan(alpha_wt)`,
`F_a = F_t tan(beta_w)`, `F_bn = F_t/(cos(alpha_wt) cos(beta_b))`: the usual ISO 6336-1 / textbook forms, checked
here against Martins 2015 Table 4). Misprints of ISO 21771 noticed (none changes a result): Eq. (90) text calls
p_et the "transverse normal base pitch"; Eqs (91)-(92) use b_w, Eq. (93) b; Eq. (107) lower-case rho_c.
Tables: Fernandes2015b Table 1 (PDF p. 4), Martins2015 Tables 3-4 (PDF p. 4), in
`published/fernandes2015b_t1_martins2015_t3_t4.csv` (vault extraction 2026-10-16 through the tag).

**Internal pairs (signs).** ISO 21771 4.1.5 and 3.3 NOTE as ruled in D-0010 items 7-8: the ring has z2 < 0; the
diameters d, d_b, d_a, d_f, d_w and the centre distances a, a_w are positive; radial offsets carry z/|z| (Eqs (33),
(34)); u = z2/z1 < 0; T1T2 (Eq. (87)) and rho2 are negative for the ring. ISO 6336-1 Table 2 footnote a (negative
a, d, d_a for internal gearing) is NOT used for geometry (D-0010 item 9, alternatives rejected). KHK / SDP-SI print
z2 > 0 and the ring shift with the opposite sign: x2(ISO) = -x2(KHK) (vault note `internal_gears_validation_khk.md`,
2026-10-15).
| relation | source | page |
|---|---|---|
| internal pair: `inv(alpha_w) = 2 tan(alpha)(x2 - x1)/(z2 - z1) + inv(alpha)`, `a_x`, `d_a2 = d2 - 2(1 - x2) m`, `d_f2 = d_a2 + 2h` (KHK signs) | SDPSI2026a Table 5-1 | web print 8/20 |
| internal pairs of small tooth difference (z2 50, z1 49..42) | SDPSI2026a Table 5-4 | 10/20 |
| interference of an internal pair: involute Eq. (5-2), (5-3); trochoid (5-6)-(5-8); trimming (5-9)-(5-10) | SDPSI2026a 5.2 | 9/20, 10/20 |
| external shifted pair, tip from `h_a1 = (1 + y - x2) m` (tip alteration k = y - (x1 + x2)) | SDPSI2026a Table 4-4 | 5/20 |
| helical pair, normal system; radial system and the conversion (6-12) `x_n = x_t / cos(beta)`, `m_n = m_t cos(beta)` | SDPSI2026b Tables 6-1, 6-3 | 1/15, 2/15 |
| `eps_alpha` (Table 11-1, worked example below it), `eps_beta = b sin(beta)/(pi m_n)` (Table 11-4) | SDPSI2026c | 12/22, 13/22 |
| allowable mating pinions of internal gears z2 60..200 (x = 0, 20 deg **assumed**, not printed; D12) | KHK2025 | catalogue p. 208 (PDF 2) |
| `H_V = pi (u + 1)/(z1 u cos(beta_b)) (1 - eps_alpha + eps_1^2 + eps_2^2)` (Ohlendorf) | Michaelis2011 Eq. (5), (6); ISO/TR 14179-2:2001 5.2.3, Eq. (14) | p. 51 (PDF 7); 5.2.3 PDF 18 (F-GR-02; the page of Eq. (14) not re-read here) |
| H_V of C40, H501, H951 (Ohlendorf column); Eq. (2) printed without u (F-GR-08) | Fernandes2015b Table 2; Eq. (2) | p. 84 (PDF 4); PDF 2 |
| sample: three stages, tip contact ratios of Table 10, H_V of 8.3.1.2 (F-GR-04, F-GR-05) | ISO/TR 14179-2:2001 | PDF 35-37 |
Formulas ported from the 2026-10-15 vault script (`internal_gears_validation_khk/_evidence/validate_internal_khk.py`),
re-read on the SDP-SI pages; nothing is called from AxisForge.

## 3. Scope and validity
External and internal pairs (internal: z2 < 0, gear 1 the external pinion, |z2| > z1, D-0010 item 10); ideal
involutes, rigid teeth, no flank or tip modification, zero backlash. The tips are given or built from `x` (a tip
alteration k enters as `x + k`, a root as `h_a_star = -h_f_star`, both through `tip_diameter`). `path_point` stays
external only (its guard `0 < T1Y < T1T2` rejects T1T2 < 0). H_V: Ohlendorf's closed form, i.e. the sliding loss
of a pair with the spur load sharing (whole load in the single-pair zone B-D, half in A-B and D-E), constant
friction; derived for 1 <= eps_alpha <= 2 and applied as printed outside it (H951, eps_alpha 0.93).
Interference limits: spur, the SDP-SI conditions as printed, the module drops out. Left out: the L0 share (OPEN
R2-10); internal helical pairs are computed but no printed internal helical example is judged.

## 4. Public API
```python
from studies.references.r_analytical.r000_axisforge.r003_involute import inv, inv_inverse, pair_geometry, path_point, mesh_forces
pair_geometry(z1, z2, m_n, alpha_n_deg, beta_deg, x1, x2, b, *, d_a1=None, d_a2=None) -> PairGeometry
    # alpha_t, beta_b, d, d_b, d_a, alpha_wt, a, a_w, d_w, beta_w, p_bt, T1T2, T1A..T1E, g_alpha, eps_alpha, eps_beta
path_point(geometry, T1Y) -> PathPoint     # on_path, single_pair, rho1_t, rho2_t, rho1_n, rho2_n, rho_red_n, zeta1, zeta2
mesh_forces(geometry, torque_Nm, *, on=2) -> MeshForces   # F_t (at d_w), F_r, F_a, F_bn [N]; couple_k = F_a r_wk [N.m],
                                                          # the tilting moment of F_a (not about the gear axis)
tip_diameter(z, m_n, beta_deg, x, h_a_star=1.0)   # signed z: internal tip d - 2 m_n (h_a* + x); root with -h_f*
gear_loss_factor(*, z1, u, beta_b_rad, eps_1, eps_2) -> float   # H_V (Ohlendorf); u signed (< 0 internal)
internal_interference_limits(z2, *, alpha_deg=20.0, x1=0.0, x2=0.0) -> dict
    # z2 < 0; per z1 = 1 .. |z2| - 1: involute_ok, trochoid_ok, trimming_ok; z1_min_involute, z1_max_trochoid, z1_max_trimming
```
`pair_geometry` takes `z2 < 0` for an internal pair (ISO x2; D-0010 signs; results of external pairs unchanged
bit for bit).
mm, N, N.m; angles in degrees in, radians out (`_rad`); force magnitudes (directions are the caller's, D-0010).

## 5. Data
`published/fernandes2015b_t1_martins2015_t3_t4.csv`: Fernandes Table 1 (7 pairs: z, m, a, alpha, beta, b, x, d_a,
eps_alpha, eps_beta), Martins Table 3 (C40, H501) and Table 4 (wheel torques K1-K9, F_r, F_a).
`published/hv_fernandes2015b_t2_iso14179_2_t10.csv`: rows copied unchanged from the harvest test data
(`Fernandes2015b_test_data.csv` Table 2; `ISO_TR_14179-2_2001_test_data.csv` Table 10 and 8.3.1.2), rows GR-016,
GR-006. `published/sdpsi2026_khk2025_pairs.csv`: SDP-SI Tables 4-4, 5-1, 5-4, 6-1, 6-3, 11-1/11-4 and the KHK table
(rows GR-039..045), values from the catalogue rows and the 2026-10-15 note (Table 5-4 per row from its script),
same columns as the harvest test data.

## 6. Criteria (`tests/test_r04.py`), to half a unit of the last printed digit
| test | against | result |
|---|---|---|
| `a_w` from `x1 + x2` (Eq. 55) | printed `a`, 7 pairs | PASS (e.g. Transfer 1 105.011 vs 105.0) |
| `eps_beta` (Eq. 93) | 6 pairs | PASS |
| `eps_alpha` from the printed tips | H951, Transfer 1, Transfer 2, m=10 | PASS |
| C40 tips from x (Eq. 33, k = 0) | 82.64 (Fernandes), 118.54 (Martins) | PASS |
| F_r, F_a from the wheel torque at `d_w2` (+ the torque's printed half unit carried) | Martins Table 4, C40 and H501, K1, K5, K7, K9 (K6, K8 not extracted) | PASS, except H501 K7 F_a 979.47 vs 980 (0.53 N, 0.005 N past the tolerance): recorded |
| identities: Eq. (87), (81), (85)-(86), zero sliding at C, Eq. (114), Eqs (5)-(6), inv inverse | | PASS (1e-10 to 1e-14) |
**Printed values that do not follow (recorded, not judged):** C40 `eps_alpha` from its tips 1.4625, printed 1.44
(C3 item 3); H501 1.4631, printed 1.45; Fernandes C40 wheel `d_a` 115.54 is a misprint of 118.54 (Martins Table
3, and the tip from x; with 115.54 `eps_alpha` would be 1.236); the tips of H501, H951, Transfer 1-2, m=10 include a
tip alteration (not from x alone; e.g. H951 from x 78.27, printed 76.23). The two eps_alpha gaps would close with
tips about 0.16 mm (C40) and 0.07 mm (H501) smaller in diameter: a tip chamfer (active tip d_Na < d_a) is
plausible, not settled (OPEN R2-12). H501 K7 F_a: a torque printed with more digits (198.7 N.m gives 979.57)
would explain it (gear-expert). For v107: H501 needs the contact-line length along the path (Fernandes
Eqs A1-A16, R2-10); a spur pair off the single-pair zone needs a load share.

### 6.2 H_V and the SDP-SI / KHK pairs (`tests/test_r003_hv_pairs.py`), fixed 2026-11-30 before the first run
Tolerances from the plan (`refs_p1_plan/items.md` sections 3-4, decisions D3, D12); "half a unit" = half a unit of
the last printed digit of the printed value. Angles compared in degrees.
| ID | quantity | rows | tolerance | expected |
|---|---|---|---|---|
| H1 | H_V H501 (Fernandes T1 geometry and printed tips) vs T2 Ohlendorf 0.1639 | 1 | half a unit | PASS |
| H2 | H_V H951 vs 0.0739 | 1 | RECORD (D3; screen 0.073957, 0.57 unit; the split was made after the plan's screen) | - |
| H3 | H_V C40 vs 0.1959 (tips 82.64 / 118.54; also 115.54) | 1 | RECORD (R2-12) | - |
| H4 | ISO/TR 14179-2 stages A (equivalent spur gear of 8.3.1.2), B, C from the printed Table 10 eps vs 0.216, 0.124, 0.136 | 3 | RECORD (printed eps rounded; F-GR-02..05) | - |
| H5 | Fernandes Eq. (2) as printed (no u in the denominator) reproduces T2 for H501, H951 | 2 | half a unit, strict XFAIL F-GR-08 | XFAIL |
| H6 | `eps_1 + eps_2 = eps_alpha`; H_V = the share-weighted sliding integral along A..E (H501, Table 5-1 internal) | 2 pairs | rel 1e-12 | PASS |
| G1 | SDP Table 4-4 external: alpha_w, a_w, d_a (tip alteration k), d_f | 6 | half a unit | - |
| G2 | SDP Table 5-1 internal: inv alpha_w, alpha_w, a_w, d_b, d_w, d_a, d_f | 11 | half a unit | - |
| G3 | SDP Table 5-4 internal, z2 50, z1 49..42: alpha_w (to 61.06 deg, the inv_inverse bracket), a_w, eps_alpha | 24 | half a unit | - |
| G4 | SDP Table 6-1 helical normal system: alpha_t, alpha_wt, a_w, d_b, d_w, d_a (k), d_f | 11 | half a unit | - |
| G5 | SDP Table 6-3 helical radial system (converted by (6-12), rack h_a* = 1/cos(beta), h_f* = 1.25/cos(beta)): alpha_wt, a_w, d_w, d_a, d_f | 9 | half a unit | - |
| G6 | SDP 11-1 / 11-4: eps_alpha 1.2939, eps_beta 2.6525 of the Table 6-1 pair, b = 50 | 2 | half a unit | - |
| G7 | KHK p. 208 limits z2 60..200 (x = 0, 20 deg assumed); SDP 5.3 statement on Table 5-4 (no involute or trochoid interference, trimming present) | 18 + 8 | RECORD (D12) | - |
| G8 | identities: internal a_w cos(alpha_wt) = (d_b2 - d_b1)/2, T1T2 = -a_w sin(alpha_wt), g_alpha = T1E - T1A from Eq. (77); x = 0 gives alpha_wt = alpha_t, a_w = a; signed tip = magnitude formula | - | rel 1e-12 | PASS |

Result (first run, 2026-11-30): 5 MISS, each a strict xfail "MISS of <ID>" (ruling of main, 2026-11-30): H6 Table 5-1 internal (closed form assumes eps_1, eps_2 <= 1; eps_2 = 1.539 here), G2 alpha_w, G4 d_a1, G4 d_f1, G6 eps_beta; candidate causes are hypotheses, not findings.

**Detail of the first run (gaps in half units):**
| ID | PASS | MISS | RECORD | XFAIL | largest gap / note |
|---|---|---|---|---|---|
| H1 | 1 | | | | 0.163891 vs 0.1639 (0.18) |
| H2 | | | 1 | | 0.073957 vs 0.0739. H951 has eps_alpha 0.934 < 1, also outside Eq. (5)'s domain (exact single-contact value 0.06456, closed form 0.07396); Fernandes' 0.0739 follows the closed form, so this does not explain the H2 gap |
| H3 | | | 1 | | 0.198629 (tip 118.54), 0.181606 (115.54) vs 0.1959 |
| H4 | | | 3 | | A 0.2158 / B 0.1231 / C 0.1355 vs 0.216 / 0.124 / 0.136 |
| H5 | | | | 2 | F-GR-08 |
| H6 | 1 (H501) | 1 (Table 5-1) | | | internal Table 5-1: closed form 0.111844, sliding integral 0.092828: eps_2 = 1.539 > 1, the pitch point lies in the double-contact zone D..E, outside the closed form's derivation (C in B..D). The pair was chosen before the run without checking eps_1, eps_2 <= 1 |
| G1 | 6 | | | | 0.73 |
| G2 | 10 | 1 | | | alpha_w 31.093621 vs 31.0937 (1.59) while inv alpha_w passes (0.67): candidate cause, the print takes alpha_w from the rounded inv 0.060401 |
| G3 | 24 | | | | 0.97 (z1 49 alpha_w and eps, z1 46 alpha_w) |
| G4 | 9 | 2 | | | d_a1 48.153905 vs 48.153 (1.81), d_f1 34.657759 vs 34.657 (1.52): candidate causes, the table adds the rounded h_a 3.292 and h 6.748, or truncates |
| G5 | 9 | | | | 0.91 |
| G6 | 1 | 1 | | | eps_alpha 1.293911 (0.21); eps_beta 2.652582 vs 2.6525 (1.65), = 50 sin 30 / (3 pi) exactly: the print truncates |
| G7 | | | 18 + 8 | | KHK limits 18 / 18 agree; Table 5-4 statement holds for 8 / 8 |
| G8 | 1 | | | | (a test input with a ring tip inside its base circle, z2 = -24 with x = 0, was a coding bug of the test, fixed to z2 = -60) |
The 2026-10-15 note called these pairs "identical"; at half a unit four printed values (G2, G4, G6) do not follow.
MISS rows stay MISS (criteria not changed); the G2, G4, G6 causes above are hypotheses, not findings.

H6 Table 5-1: the pair is outside the domain of Michaelis Eq. (5) (pitch point outside B..D: eps_1 0.140, eps_2 1.539 > 1); not a defect of r003.
- Proposal for version 2: H6 precondition eps_1, eps_2 <= 1.
- Risk: AxisForge Q53 H_V uses the same closed form (~20 % high on such pairs).

## 7. Depends on
SciPy (`brentq`) and the standard library. Nothing from `studies/` or the libraries. No `study.py` and no
`results/` (SQ-08).

## 8. How to run
`python -m pytest studies/references/r_analytical/r000_axisforge/r003_involute`
