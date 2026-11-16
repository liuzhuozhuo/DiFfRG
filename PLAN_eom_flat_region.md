# Plan: EoM selection when the floored interior becomes flat (DiFfRG fork, feature/sigma-invariants)

Status: revised after review, 2026-11-16. Readout change only; no change to the flow. Ground rule (user): no new
numerical add-on unless a test shows it is needed and the cause is not an existing piece.

## Observation (QMIsospin/LPA, mu_I = 0.10 GeV, T = 50 MeV, polar map, KT, floor only, root polish "all")

- With compatibility damping 20 (fork default; the project had 0), eps = 0.025 no longer blows up at the polar origin.
- At t = 3.7 (k = 16 MeV) the EoM point jumps from the condensate (pi_c = 74 MeV, sigma = 39.3 MeV) to
  (r, s) = (8.4e-4, 0.050): pi_c = 9 MeV at the same sigma, deep in the floored region, polish status fallback,
  Hessian min eigenvalue -1.5e-6, charged readout m2_pic - mu^2 = -3.7e-4: **a saddle (the disk centre), not a minimum**.
- Two causes together (review, confirmed):
  1. physics: the exact Omega is convex, so in the condensed phase it flattens on the charged disk; the margin between
     valley and disk centre is the interior slope times the rho_c span (1.0e-6 GeV^4 at t = 3.7, shrinking with k, eps);
  2. numerics: the smoothed CG2 reconstruction has a ~1e-6 error in the first s cell (at t = 0 every run has its
     smoothed minimum at s ~ 0.048 instead of s = 0, a cost of 1.3e-6); the jump lands at that same s ~ 0.05.
- Not a damping artefact: the undamped fine-grid eps = 0.05 run made the same jump at t = 3.0-3.2, to (5.5e-4, 0.045).

## Rejected: "admissible = outside the floored region" (first draft)

The true, polished, status-interior EoM cell is itself floored at cell level in healthy runs: `r0_mu015_eps0.05` t = 4
(charged gap / 2f = 0.41, last s cell), `eps07_mu010` t = 3.5-3.6 (0.86, 0.99). In the IR k^2 is much smaller than the
change of U_c across a cell, so the floor edge (U_c - mu^2 = -(1-2eps)k^2) and the root share a cell. The rule would
shift readouts by a cell and flicker with k.

## Proposed rule: accept only actual minima (the EoM definition), in eom.hh only

A candidate is accepted only if it polishes to an interior root or a boundary/KKT point of the EoM field with a
non-negative Hessian (the polish already computes status and `hessian_min_eigenvalue`). If the global smoothed minimum
fails (status fallback, or negative Hessian), polish from the next candidates: the previous EoM point's cell (already
refined in `find_potential_minimum`, currently discarded unless lowest) and then the next-lowest local minima of the
smoothed potential; among accepted candidates the lowest Omega (line integral of F) wins, so genuine first-order
switches between two minima are still decided by Omega. If none is accepted, keep the current result and mark it.

- Parameter-free, sub-cell, model-agnostic, works for 1D and unfloored models; no model hook, no GapFloor change, no
  assembler flag. Config: `/discretization/EoM_select = "lowest" (default, current) | "minimum"` (opt-in, then make
  default if validation leaves healthy runs bit-identical).
- Code: `internal::find_potential_minimum` returns a ranked candidate list (global minimum, previous-point cell, other
  local minima of the smoothed potential); `get_EoM_point_with_potential` polishes in order until one is accepted;
  `EoMResult` gains `accepted` (bool) and the candidate rank, written to eom.csv.
- Hessian tolerance: >= -abs_tol-scaled round-off only (the saddle here is -1.5e-6 vs valley +4e-4); state the scale.

## Order (prerequisites first)

0. **Decisive no-code test of the diagnosis**: rerun `damp20_eps0.05` to final_time 5 (current build). Prediction: the
   margin (4.9e-6 at t = 3, 2.0e-6 at t = 4) reaches ~1e-6 and the EoM point jumps to the disk centre near t ~ 5.
1. **Understand the polish in the valley** (was "separate"; now a prerequisite, the rule depends on it): the polished
   point lands ~1 r cell from the smoothed minimum (eps = 0.05 damped: pi_c 70.8 vs 75.0; eps = 0.1 undamped: 70.1 vs
   74.3, halving on a 2x finer grid), status fallback at t = 3.3 and face at t = 3.4-3.6 in damped eps = 0.025. Offline on
   stored frames: list the polish candidates, their cells, residuals, Hessians and line-integral values; check whether the
   winner is a root of the limited KT reconstruction at a slope kink (face) rather than the smooth valley root. Fix only a
   defect found there.
2. **Offline replay** of the acceptance rule on stored frames before any code: `damp20_eps0.025` t = 3.3-4.0 (must stay in
   the valley), `r0_mu015_eps0.05` t = 4.0 and `eps07_mu010` t = 3.5-3.6 (root in a floored cell: must be kept),
   `dr25_mu010_eps0.05` t = 3.0 (undamped jump).
3. Implement in eom.hh; unit tests in `tests/discretization/eom_finding.cc`: (a) lowest smoothed point is a saddle, a true
   minimum elsewhere -> minimum chosen; (b) the root's own cell has a kink/flagged neighbour -> root kept; (c) two true
   minima -> lower Omega; (d) only a saddle -> current result, `accepted = false`; 1D variant. Existing tests unchanged.
4. Validation runs (gpu01, polish all): mu_I = 0.10 eps 0.025/0.05/0.1, mu_I = 0.05, mu_I = 0 (polar vs 1D 81.337),
   mu_I = 0.15, ONxOM LPA_floor delta = 0.1 regression; compare polished values and radial masses, not only smoothed
   minima; healthy runs must be identical to the "lowest" runs.

## Step 1 outcome (2026-11-16, QMIsospin/LPA/diagnostics/polish_replay.py; reproduces the code's polished point exactly)

- The condensed valley is a **shoulder**: along r (fixed s) 2-3 cells between the floored interior and the wall where
  v ~ J_r to 1e-3 (slopes 0.03-5) followed by the wall (slope ~47, identical in all runs). The polished root lies
  somewhere on the shoulder: same frame, minmod vs central slopes moves it from 70.8 to 76.3 MeV (damped eps 0.05,
  t = 4). That is the whole polished spread (70-77 MeV across eps, damping, grid). The shoulder is the part of the flat
  region the floor has not yet flattened (unfloored, small gaps).
- The **edge** (the wall's own reconstruction extrapolated to F = 0) is robust: mu_I = 0.10, pi_c/sigma at k = 12 MeV:
  eps 0.025: 76.08 (k = 20) | 0.05: 76.09, damped 76.12 | 0.07: 75.81 | 0.1: 75.63, Dr/2: 75.27. Constant in k from
  48 MeV to 12 MeV to 0.1 %, damping 0.04 %, eps 0.6 % (monotone), grid 0.5 %. mu_I = 0.15: 94.43 / 22.19
  (polished 92.95 / 18.81). This is the 2D analogue of the 1D "readout at the kink".
- Consequence for the plan: the readout should be the edge of the flat region (outer end of the shoulder), not a root
  on it. The "accept only minima" rule remains useful against the disk-centre saddle, but the main change is a
  kink/edge candidate: per face between a shoulder cell and a wall cell, the root of the outer cell's reconstruction
  extrapolated inward (the polish's existing "face" type only fires when F changes sign at the face, which the
  shoulder's small positive F prevents). Design to be written and reviewed before implementation.

## Damping: decided separately (not part of this change)

Evidence so far: needed for eps = 0.025 (one run). Effect at eps = 0.05, k = 12 MeV: smoothed pi_c 75.43 -> 74.98
(0.6 %), polished 76.07 -> 70.84 (-6.9 %), lowest radial mass 4.5e-3 -> 1.15e-2 (polished point one r cell inward).
Decide after the fine-grid damped run (job 66383) and a two-value damping scan at eps = 0.05 (e.g. 5 and 20), after
step 1 (the polished shift may be the polish issue, not the field); report the damping shift as a systematic.

## Design: reading out the edge of the flat region (draft 2026-11-16, for review)

Evidence (offline replay on stored frames, mu_I = 0.10, k = 12 MeV unless noted; pi_c in MeV):

| run | polished (minmod, code) | edge: wall extrapolated to F = 0 | maxmod readout slopes | central slopes |
|---|---|---|---|---|
| eps 0.05 | 76.07 | 76.09 | 77.02 | 76.99 |
| eps 0.05 damped | 70.84 | 76.12 | 76.58 | 76.32 |
| eps 0.05 damped, Dr/2 | 73.75 | 75.48 | 75.13 | - |
| eps 0.07 | 71.58 | 75.81 | 76.55 | - |
| eps 0.1 | 70.07 | 75.63 | 76.09 | 75.46 |
| eps 0.1, Dr/2 | 72.63 | 75.27 | 75.17 | - |
| eps 0.025 damped (k = 18) | 73.85 (face) | 76.08 | 76.60 | 76.37 |
| mu_I = 0.15, eps 0.05 | 92.95 | 94.43 | 95.63 | 95.59 |

The edge readout is constant in k (48 -> 5 MeV to 0.15 %), moves 0.04 % with damping, 0.6 % with eps, 0.5-0.8 %
with Dr. A charged-pion source j pi_c in explicit_breaking_gradient (lattice-like regulator, EoM only) was tested and
rejected: the root slides continuously over the shoulder with j (70.8 -> 72.1 -> 77.5 for j = 0, 1e-5, 1e-4 GeV^3), no
plateau; it is a tolerance in disguise.

Options (all readout-only, in eom.hh / KT eom_local_field; the flow is untouched):

A. **Edge candidate in polish_EoM_root_nd** (recommended). For every face between patch cells A (lower) and B (upper)
   along d, and both orientations: solve F = 0 with the reconstruction of the cell on the steeper side extrapolated
   across the face, accept the solution if it lies within one cell of the face, on the shallow side or at the face, and
   the steep side's Jacobian is PSD. "Steeper" = larger |dF_d/dx_d| of the cell reconstruction (no ratio parameter:
   whichever is larger). Selection among all accepted candidates: lowest Omega by line integral, as now; with the
   wall slope used near the kink the edge has the lowest Omega in all replayed frames (to be verified in the replay
   with the exact rule). Precision as column 3.
B. **Maxmod readout slopes** for the polish field only (eom_local_field takes the larger one-sided slope where both
   have the same sign). One-line change, parameter-free, the edge root wins the existing Omega selection in all
   frames; 1-1.5 % less precise than A (column 4) because it also steepens the s and w slopes. Note: a readout-slope
   option ("convex") was removed earlier as unnecessary; this one would have a demonstrated need.
C. Central slopes: rejected (the shoulder root and the edge root are both present, spread 2 %, no rule).

Plus the guard from above: accept only candidates with PSD Hessian (disk-centre saddle).

Validation (offline first, then runs): replay A (and B) with the exact rule on all frames t = 2..4(5) of the runs above
and on mu_I = 0.05 (minimum on the s = 0 boundary, no shoulder: must be unchanged) and mu_I = 0 (polar vs 1D 81.337);
unit tests in eom_finding.cc: a 1D and a 2D piecewise field with a flat shoulder and a wall (edge expected), a smooth
minimum (unchanged), a boundary minimum (unchanged), two valleys (lower Omega). Then reruns on gpu01 with
EoM_select = edge and the doc numbers re-quoted from the edge readout.

## Second review outcome (2026-11-16): no code yet

- Step 0: damped eps = 0.05 shows no jump to t = 4.8; the Omega margin saturates (1.57e-6 at t = 4.8) because the
  interior slope freezes near -1e-3. The disk-centre jump needs eps <~ 0.025 at this grid.
- The shoulder is numerical smearing of the kink (one-cell resolution; F changes sign between two cell centres,
  enlarged by damping and eps), not a finite-k feature: in the exact solution root and edge differ by ~k^2/slope
  (< 0.1 % at k = 12 MeV). The edge is "the root estimated from the resolved (wall) side", not another observable.
- Edge is stable but not shown accurate: Dr/2 moves it 76.12 -> 75.48 (damped eps 0.05), 75.63 -> 75.27 (eps 0.1);
  smoothed minimum sits ~1 MeV below the edge on both grids (spans 74.3-75.4 at k = 12 MeV). Linear extrapolation
  ~74.8-74.9; quote ~1 % grid systematic.
- Option A: with the code's minmod field the existing Omega selection prefers the shoulder root (Omega(edge) -
  Omega(root) = +1.7e-7 .. +5e-7), so A would need a second change (the line-integral field) and has hidden
  parameters (reach, ties, PSD of a non-symmetric limited Jacobian); not to be implemented as written. B (maxmod) is
  consistent (field and ranking change together) but re-adds a readout-slope switch at a 1-1.5 % cost.
- Decision: no readout code now. Quote the smoothed minimum with the edge as spread; settle the value by r resolution
  near the valley with a graded grid (grid syntax supports subranges, e.g.
  "0:5e-4:3e-3,3e-3:1.25e-4:5.5e-3,5.5e-3:5e-4:1.4e-2"). The "accept only minima" guard is only needed for
  eps <~ 0.025 and is deferred.
- Next runs (damping 20): graded Dr = 1.25e-4 in the valley at eps 0.05 and 0.1 (mu_I = 0.10) and at eps 0.05 for
  mu_I = 0.15; damping 5 at eps 0.05 (two-value damping scan).

## productionV1's EoM handling (checked 2026-11-16; productionV1/model/eom.hh, docs/NUMERICS.md §6.2, §8, §12)

- Global search on cell centres (polar: Omega with U = int v dr along each ray; Cartesian: per column the -/+ sign
  change of U_c - mu^2, then the envelope along rho_n), then damped Newton on G = (U_n - c/sigma, U_c - mu^2) with v, W
  **bilinear between cell centres** (no limiter), kept if it lowers |G| and stays within two cells. EoM relaxation of
  jumps is off (a blended point is not stationary in 2D); jumps are only logged. IR plateau stop below 0.1 GeV.
- Replayed here (bilinear polish from the smoothed minimum): 70.7 (damped eps 0.05), 76.0 (eps 0.05), 70.1 (eps 0.1),
  72.3 (damped eps 0.025, k = 18), 92.8 (mu_I = 0.15) at k = 12 MeV: the same shoulder root as the fork's polish. It
  does not resolve the shoulder; the bilinear field has the same sign change between cell centres.
- Its notes state the same picture ("the EoM point is at the junction of the floored plateau and the physical wall")
  and an eps creep of the IR condensate with a 1D toy showing an upward bias, i.e. the eps spread underestimates the
  error. Nothing to take over for the readout; the IR plateau stop is a cost saving only.
