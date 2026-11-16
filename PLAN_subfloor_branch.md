# Plan: an integrable sub-floor branch of the gap floor (DiFfRG fork, feature/sigma-invariants)

Status: draft for review, 2026-11-16. Ground rule (user): no new numerical add-on unless a test shows it is needed and
that the cause is not an existing piece; mechanisms are hypotheses until a decisive run; switch-off comparisons.

## Problem

With the gap floor alone the floored interior of a condensed (or broken) phase does not become flat: QMIsospin/LPA
(mu_I = 0.10 GeV, graded grid, k = 12 MeV): charged slope U_c - mu_pi^2 = -7.6e-4 (eps 0.05) / -2.4e-3 GeV^2 (eps 0.1);
height of the disk centre above the condensate 2.3e-6 / 1.24e-5 GeV^4. ONxOM delta = 0.1: interior slope U_1 frozen at
-0.006 while k^2 -> 4.5e-5. The condensate itself is insensitive (0.3 %), but quantities integrated through the interior
(pressure, n_I, competing minima) are not.

The per-field interior closure (removed) was meant to finish the flattening but is not integrable
(d_c(source_n) != d_n(source_c) when the two Goldstone gaps differ), which put a curl into the equations and caused a
spurious EoM jump (QMIsospin/LPA/doc/condensed_floor.pdf; switch-off comparison, curl 10-15x larger with it). productionV1
needs its closure for stability (without: IDA failure at k ~ 30-35 MeV, charged interior gap/k^2 -> -1) and shows a late
jump with it (productionV1/docs/HISTORY.md §8). Both codes name the same candidate: a treatment inside F.

## Hypothesis (to test): why the interior freezes

Floor (fork, model/gap_floor.hh): h(g) = g for g >= 2f, h(g) = 4f^2/(4f - g) below, f = eps k^2. For a propagator-like
F ~ A/h the response below the floor is F'(h) h'(g) = -A/(4f^2), a constant: the floored F is linear in g, the drive on
the interior slope is bounded by ~A/f^2 per unit g, and with A, f scaling with k it decays (QMI, d = 3: ~k) so the slope
freezes at a finite value. The exact flow completes the flattening through the pole (response ~A/g^2 -> infinity as
g -> 0+). To check before building anything: (i) the measured interior slope vs time follows the predicted decay of
A/f^2; (ii) the floored interior is in the regime g << 0 where the constant response applies (gap/k^2 there: QMI ~ -7,
ONxOM ~ -130: yes).

## Candidate: a one-parameter family of floors, p >= 1

    h_p(g) = g                                   for g >= 2f
    h_p(g) = 2f (1 + u/p)^(-p),  u = (2f - g)/(2f)   for g < 2f;     p -> infinity: 2f exp(-u)

- p = 1 is exactly the current floor (4f^2/(4f - g)); default p = 1, so nothing changes unless switched on.
- For every p: continuous and C1 at 2f (h' = 1), h > 0, h increasing, h -> 0+ as g -> -infinity; exactly the identity
  above 2f (states away from the barrier unchanged; delta = 0 / mu_I = 0 references reproduced to all digits).
- Response below the floor (F ~ A/h): F'(h) h'(g) = -A/(4f^2) (1 + u/p)^(p-1): grows with the depth u for p > 1 (as
  exp(u) for p = infinity). A deeply floored interior is pushed back towards g ~ f harder, the closer to the exact flow.
- Integrable by construction: h acts on the propagator gaps inside F (scalar), and on the radial block through the same
  matrix function (eigenvalues floored, eigenvectors kept), so both evolved fields stay the gradient of one potential.
- Cost/risk: the stiffness below the floor grows with p (~1/(f h)); the hypothesis is that it is self-limiting because
  the stronger drive keeps g from going deep (h stays O(f)). If not, p large re-creates the pole problem the floor
  solved; that is the main thing the tests must show.

Fork change (small): `/discretization/gap_floor/power` (p, default 1, p >= 1, `inf` allowed) in GapFloor; h, h' and the
matrix-function divided differences use h_p; docs (models.md gap floor section), CHANGELOG. Unit tests in
tests/model/gap_floor.cc: p = 1 bit-identical to the current floor; C1 at 2f; positivity/monotonicity; p = inf limit;
matrix function with shifts; autodiff types.

## Tests (each a switch-on comparison against p = 1 at otherwise identical final settings: damping 20, polish all)

0. Offline, no runs: compute F'(h)h'(g) along the floored interior of stored frames (QMI graded eps 0.05, ONxOM delta 0.1)
   and the predicted slope relaxation rate; check (i)/(ii) of the hypothesis. If the freeze is not explained by the
   bounded response, stop and rethink.
1. QMI mu_I = 0.10, graded r grid, eps 0.05, p = 1 / 2 / 4 / inf (12-20 min each on gpu01): interior slope and disk height
   at k = 48, 20, 12 MeV; condensate (polished and smoothed); lowest radial mass; IDA steps and wall time; any jump.
2. Same with eps 0.1 at the best p: does the eps dependence of the disk height shrink?
3. ONxOM delta = 0.1 (local, 2-3 min): interior slope U_1(t), rho_0, steps; delta = 0 unchanged to all digits.
4. mu_I = 0.15 (graded r and s) at the best p.
Success: disk height / interior slope down by >= 5x at eps 0.05, condensate within its systematic (<= 0.5 %), no new
failures, wall time <= 2x. Expected side effect: a flatter interior shrinks the Omega margin between the condensate and
the disk centre (the eps = 0.025 jump mechanism); if the EoM search jumps, the readout guard of PLAN_eom_flat_region.md
(accept only minima) becomes a prerequisite, not optional.

## If it works

Default stays p = 1 until validated on both models; then QMI/ONxOM parameter files set p; message to the productionV1
agent: replace its closure by the floor with p > 1 (their failure without the closure, the sinking charged interior,
is exactly what a stronger sub-floor drive should prevent). If it does not work (stiffness or no flattening), document
the result and keep the floor-only scheme with eps as the control parameter.

## Not in scope

The closure-plus-damping test of the old closure (it would need the closure back temporarily; optional, only to close
the question for the record).

## Review outcome (2026-11-16, Fable): go with changes — these amendments take precedence

- **Mechanism, sharpened.** F'(h)h'(g) is the characteristic (wave) speed with which the profile of U_c - mu^2 is
  carried inward from the disk edge, not a local relaxation rate. The interior is a ramp (grad eps 0.05, t = 4:
  -1.8e-3 at the innermost cell to ~0 at r = 3.4e-3), not a uniform plateau. Static-mode estimate c = T k/(24 pi^2
  eps^2) per mode matches the level-set motion (1.2-1.3x) and is depth independent at p = 1; since c ~ k, the remaining
  travel from k to 0 equals c(k) (~1.3e-3 at 12 MeV vs disk radius 3.4e-3): that is the freeze. F ~ A/h holds when the
  static mode dominates (sqrt(h) << 2 pi T); for k >> T, F ~ A/(2 sqrt(h)) and the p = 1 response decays with depth as
  (1+u)^(-1/2) (neutral exponent p = 2). Quark term: rho-only source, negligible below ~20 MeV, not at 40-50 MeV.
- **Test 0 amended:** real kernel derivative (AD/FD of the summed kernel), level-set motion vs integral of c dt, meson
  and quark parts separately.
- **Implementation:** explicit p == 1 branch (bit-identical to the current floor); no p = inf; p small (2, maybe 4).
  Round-off hazard: mass() returns h - q + shift and the kernel adds q back, so h < ~1e-16 q becomes a true zero gap
  (stored states reach u = 118 / 400 at eps 0.05 / 0.1; p = inf hits this at u ~ 35, p = 4 possibly for Newton trials).
  Guard: assert/clamp h >= tiny * q, or pass gaps instead of masses (decide in implementation). Unit-test pow on
  autodiff types.
- **Stiffness:** the original failure (Newton overshoot through a pole) cannot return for finite p; the Jacobian and KT
  local speed grow by (1+u/p)^(p-1), largest in the innermost (1/r-weighted) cells. Measure per step: max u, min h/f,
  max local wave speed, IDA nonlinear/error-test failures, step size, innermost cells separately. Needed speed-up
  ~R_disk/c(k) ~ 2.6 at 12 MeV -> u ~ 3 for p = 2: plausibly self-limiting.
- **p is a second regularisation parameter** beside eps (both raise the sub-floor speed, c ~ 1/eps^2). Comparator at zero
  cost: damp20_eps0.025. Claim to test: flattening comparable to lower eps WITHOUT the eps = 0.025 disk-centre jump.
- **Success criteria replaced** (5x is above the ceiling: exact U_c - mu^2 = -k^2 = -1.4e-4 at 12 MeV, ceiling 5.4x for
  the slope, ~4.8x for the height): interior (U_c - mu^2 + k^2)/k^2 of order -eps; max u of order 1-10; eps 0.05 vs 0.1
  spread of slope/height reduced; condensate within its systematic; wall time <= 2x. Interior-integrated observables carry
  an O(k^2 R) offset in any scheme: extrapolate them in k.
- **Order:** test 0 (amended) -> ONxOM locally (k >> T regime, delta = 0 identity) -> QMI p = 2 -> eps 0.1 -> mu_I = 0.15.
  p = 4 only if p = 2 fails.
- **Readout guard decided before step 1** (the margin shrinks to ~k^2 R by construction): implement the "accept only
  minima" guard of PLAN_eom_flat_region.md first, or run with it in diagnostic form (report candidates) so a jump cannot
  confound the comparison.
- **productionV1:** do not recommend p > 1 yet. Its floor is the smooth form (g + sqrt(g^2 + 4f^2))/2 (deep asymptote
  f^2/|g|, already faster than the fork's), and it fails at gap/k^2 ~ -1 (u ~ 20) while the fork at p = 1 survives
  u = 118-400: sinking alone is not what kills it (candidates: floor as a uniform shift instead of a matrix function, the
  diffusion jump at the edge, LPA'). Send the wave-speed finding and the fork's survival at depth; p > 1 only after fork
  validation and after they isolate why sinking is fatal there.
