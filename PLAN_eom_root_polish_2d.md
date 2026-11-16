# Plan: EoM point and readout curvature of FV potentials with a flattened interior (nD root polish, one-sided slopes)

Status update (later, 2026-11-16): B (readout_slopes = "convex") was removed again: with the root polish alone the mu_I = 0
readouts satisfy their EoM exactly and move by < 0.1 %. A (root polish) and C (eom.csv) remain.

Earlier status (2026-11-16): A, B, C implemented (uncommitted), defaults unchanged; deviation from the plan: no new
invariant_kt_2D regression case, the KT path is verified on QMIsospin/LPA instead (below). Tests: eom_finding (38
cases, 4 new), invariant_kt_2D, KurganovTadmor_tests, invariant_coordinates_tests, gap_floor all pass. With "all"
the 1D polish also uses the assembler's readout field (else LocalSolution, inconsistent with the readouts by ~10 %
on a coarse grid). QMIsospin mu_I = 0, local: polar and 1D agree to 1e-7 (sigma, m_pi^2, m_sigma^2, m_q; before
7-9 %), m_pi^2 = c/sigma exactly. Condensed runs on gpu01: pending.

Original status: plan, 2026-11-16. Branch: `feature/sigma-invariants` (uncommitted gap-floor work lives there too) or a new
branch `feature/eom-polish-nd` from it. Commits only on request.

## Context

Runs of `def::GradientPotential` models on the polar map with the gap floor and closure (gap_floor.hh) flow a
condensed phase into the convex regime (2d-potentials/QMIsospin/LPA: two-flavour QM at isospin chemical potential,
gpu01 runs of 2026-11-16). There, the EoM readouts are wrong in two ways:

- At mu_I = 0.10 and 0.15 GeV the smallest eigenvalue of the static radial block at the reported EoM point is
  negative (-0.0092 and -0.025 GeV^2), i.e. the "minimum" has negative curvature.
- At mu_I = 0 the polar map and the 1D O(4) reference agree on sigma to 1 % but differ by 7-9 % in m_pi^2 and m_sigma^2,
  and neither satisfies its own EoM exactly (1D: m_pi^2 = 0.0278 against c/sigma = 0.0311).

Cause, from the code:

1. **Point.** `get_EoM_point_with_potential` (`discretization/common/eom.hh:1703`) minimizes a *smoothed* CG2
   reconstruction of Omega (gradient fit with face-jump penalty, smoothing length l = 2 h by default). Its step 4,
   `internal::polish_EoM_root` (`eom.hh:1507-1584`), moves the minimum onto the exact upward zero of the EoM field F
   with the lowest Omega -- **in 1D only**; for dim > 1 it is the identity (`eom.hh:1519`). In a flattened interior
   Omega slopes gently towards the wall (floored gaps ~ eps k^2: dOmega/drho_c = U_c - mu^2 ~ -(1 - eps) k^2), and the
   minimum is the junction plateau | wall, a kink the smoothing shifts by up to ~l into the plateau.
2. **Curvature.** The readout solution at the point (`FV/assembler/KurganovTadmor.hh:642`
   `reconstruct_readout_solution`) uses the Reconstructor's **limited** slope. With minmod, at the kink the smaller
   one-sided slope wins: the plateau side. U_ab and the radial block M then carry the plateau's flat/negative
   curvature, although the physical masses are those of the convex (wall) side.

Considered and not chosen: the existing raw-potential mass-Hessian recovery with a jump threshold
(`raw_potential_recover_mass_hessian`, `raw_potential_mass_hessian_jump_threshold`). It needs a global CG2 solve per
readout, works on the smoothed potential (fixes neither the point nor the gradient-field curvature the models read),
and models of `def::GradientPotential` build their masses from the field gradients, not from `potential.mass_hessian`.

## Design

Two independent, opt-in pieces (defaults keep every existing result unchanged); switch defaults only after the
verification below.

### A. nD root polish of the EoM point (`eom.hh`)

Generalize `polish_EoM_root` to dim > 1, keeping the 1D rule ("upward zero of F with the lowest Omega"):

- **Candidates**: the cell of the smoothed minimum and its neighbours out to two layers (as LocalSolution's patch).
  In each cell, F is evaluated from the cell's own solution (FV: cell value + the readout slope of B below, i.e. the
  same field the readout sees; CG/DG: the FE function), so the root is a root of the field the masses come from.
- **Interior roots**: damped Newton on F(x) = 0 inside the cell (Jacobian of F by central differences of F within the
  cell, `EoM_abs_tol`), accepted if the iterate stays in the closed cell.
- **Boundary roots (KKT)**: on a domain face x_d = const, hold x_d and solve the remaining components; accept if F_d
  points out of the domain (F_d >= 0 at a lower face, <= 0 at an upper one). Same for edges/corners. This is the
  uncondensed phase on s = 0 (U_c >= mu^2) and the 1D boundary rule.
- **Face roots**: where F jumps across a face (piecewise-linear FV data), the face point where the normal component
  changes sign from - to + and the tangential components vanish is a candidate (the 1D face rule).
- **Selection**: among candidates whose symmetric part of the F-Jacobian (one-sided, see B) is positive
  semidefinite, the one with the lowest Omega relative to the smoothed minimum; Omega differences by Gauss quadrature
  of F along the straight segment, cell by cell. No candidate: keep the smoothed minimum (current behaviour) and flag
  it.
- **Key**: `/discretization/EoM_root_polish` = `1d` (default: today's behaviour) | `all` | `off`.

### B. One-sided readout slopes at a kink (`KurganovTadmor.hh`, FV only)

`/discretization/readout_slopes` = `limited` (default: today's Reconstructor slope) | `convex`:

- At the readout point's cell, form for each grid direction the backward and forward differences of the cell
  averages (2^dim combinations, at most 4 in 2D; the domain boundary forces one side).
- For each combination evaluate the EoM-field Jacobian dF/dx by the same one-sided differences of F at the
  neighbouring cell centres (model EoM, so the explicit breaking is included), and take the combination whose
  symmetric part has the **largest smallest eigenvalue** (the convex, wall side of a kink; in smooth regions all
  combinations agree to O(h) and the choice does not matter). Ties / all indefinite: central differences.
- The chosen differences replace `gradients` in `ReadoutSolution`; the hessians (3-point, unlimited) are taken from the
  same side. Only for readouts and `extractor_point` evaluations, never in the flux path (as now).

### C. Diagnostics

`EoMResult` gains `smoothed_minimum`, `polish_status` (none / interior / face / boundary / fallback) and
`hessian_min_eigenvalue` (of the symmetric F-Jacobian at the point, from B's side). The assembler writes them as
`<run>_eom.csv` (t, point, shift |polished - smoothed|, status, eigenvalue) when `EoM_root_polish` or `readout_slopes`
is non-default, so a readout taken on an indefinite point is visible instead of looking like physics.

## Files

- `DiFfRG/include/DiFfRG/discretization/common/eom.hh`: `polish_EoM_root` nD branch (A), `EoMResult` fields (C); docs
  of `get_EoM_point_with_potential` step 4.
- `DiFfRG/include/DiFfRG/discretization/common/eom_config.hh` (+ its .cc if defaults live there): keys
  `EoM_root_polish`, `readout_slopes` in the table, validate().
- `DiFfRG/include/DiFfRG/discretization/FV/assembler/KurganovTadmor.hh`: `reconstruct_readout_solution` side choice
  (B); the polish needs a cell-local F with that slope (hook passed to `polish_EoM_root`).
- `DiFfRG/include/DiFfRG/discretization/common/assembler_core.hh`: pass the config, write `<run>_eom.csv` (C).
- `DiFfRG/documentation/getting_started/models.md` (EoM section), `CHANGELOG.md`.

## Tests (`DiFfRG/tests/discretization/eom_finding.cc`, `[discretization][EoM]`; build with -j2)

1. **Unchanged defaults**: all existing EoM tests pass; with `EoM_root_polish = 1d` and `readout_slopes = limited`
   the 1D/2D results are bit-identical to before.
2. **Smooth 2D quadratic** (DG0/FV source, off-grid minimum): `all` moves the point onto the analytic minimum to
   O(h^2) (better than the smoothed minimum), `convex` slopes give the analytic Hessian to O(h).
3. **Kink potential** (the case of the runs): Omega = convex hull of a plateau with slope -a and a quadratic wall,
   minimum at the junction. Polished point = junction to O(h); `convex` Hessian = wall curvature (positive), while
   `limited` (minmod) gives the plateau's (the bug, asserted as a contrast).
4. **Boundary minimum (KKT)** on an edge with F pointing outward, and a corner minimum: polished point on the edge,
   remaining component a root.
5. **Explicit breaking** J = c sqrt(2 x_1) + m x_2 on the polar map: polished point satisfies U_n = c/sigma,
   U_c = mu^2 to `EoM_abs_tol` on the analytic test potential.
6. **Fallback**: no root in the patch (F without zero) -> smoothed minimum, status `fallback`.

Regression: `tests/discretization/FV/regression/invariant_kt_2D.cc` unchanged with defaults; one new case with
`all` + `convex` on its polar O(2)xO(2) broken phase (delta = 0.1 past convexity, needs the gap floor), checking a
positive smallest radial eigenvalue at the EoM.

## Verification on the examples

1. QMIsospin/LPA (gpu01): rerun mu_I = 0, 0.10, 0.15 and the 1D reference with `all` + `convex`:
   - mu_I = 0: m_pi^2 = c/sigma to the EoM tolerance in both maps; polar vs 1D masses agree to the grid error
     (expected ~1 %, against 7-9 % now).
   - condensed: smallest radial eigenvalue >= 0, U_c - mu_pi^2 = 0 to tolerance, pi_c and sigma continuous in t (no
     jumps from the side choice).
   - Results independent of `EoM_smoothing_length` (l = h, 2h, 4h).
2. ONxOMfiniteT/LPA_floor polar delta = 0 vs 1D: unchanged or closer; delta = 0.1: minimum on the s = 0 edge found by
   the boundary rule.
3. Cost: polish + side choice only at readouts and extractor evaluations; time per residual of an LPA' run with
   extractors (ONxOMfiniteT/LPAprime) unchanged within noise.

## Out of scope

- How the gap floor and closure move the flattened interior itself (eps creep): the eps scan of QMIsospin/LPA
  (2026-11-16) answers that separately.
- A different reconstruction of Omega (no smoothing, path integration of F): only if A leaves the smoothed minimum
  in the wrong cell (outside the two-layer patch).
- Mesh adaptivity.
