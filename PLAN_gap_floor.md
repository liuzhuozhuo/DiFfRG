# Plan: gap floor and interior closure for def::GradientPotential

**Status update (2026-11-16): the interior closure was removed again.** It acts on the gradient fields separately and,
with unequal Goldstone masses, gives them a curl; in the condensed phase of the isospin quark-meson model
(QMIsospin/LPA) that made the potential path-dependent and the EoM point jump to a spurious minimum. Without it the
floor alone carries every tested case into the infrared (QM at mu_I = 0.05, 0.10 with eps = 0.05 and 0.1; O(N)xO(N)
delta = 0.1 and an interior minimum), faster and with converging readouts. The original motivation, "the interior sinks
to -143 k^2", was the frozen interior divided by a shrinking k^2. The floor and its static shifts (gap_floor_shift)
remain; the closure sections below are historical. Analysis: QMIsospin/LPA/doc/condensed_floor.pdf.

Branch `feature/sigma-invariants` (uncommitted work on top of `feature/fv-invariant-coordinates`). Source of the
feature: `2d-potentials/ONxOMfiniteT/LPA_floor` (`../common/gap_floor.hh`, `model.hh`; write-up `README.md` and
`notes/floor_notes.pdf`), itself after `isospinqcd/.../2D_potential/productionV1` (docs/NUMERICS.md §6). Scope agreed
2026-11-14: port the floor and the closure into the fork as generic, opt-in features of `def::GradientPotential`,
following the existing hook / parameter / documentation conventions; reinstall locally; verify with LPA_floor; install
on lin36; test LPAprime there. Commits only on request.

## 0. What is generic

Every KT potential flow \f$\partial_t U = -\mathcal F(\rho, U_a, U_{ab})\f$ that approaches convexity drives its
interior gaps \f$g = q_* + m^2\f$ against the regulator pole; the implicit solve fails once a Newton trial state crosses
it. The masses that reach a kernel are, for every map, the Goldstone masses `state.U1[a]` and the radial block
`state.M` (already filled by all maps, `FV::fill_radial_mass`). So the floor acts on an `InvariantState`, the closure on
the rates of the \f$U_a\f$, mapped to the fields of the map by a linear map that every map can provide. Nothing is
model-specific except \f$q_*/k^2\f$ (a property of the regulator) and the scale \f$k\f$.

## 1. `include/DiFfRG/model/gap_floor.hh` (new): `DiFfRG::GapFloor`

- `struct Parameters { double eps = 0, closure_rate = 0, q_star = 1; }`; constructor from a ConfigTree under
  `/discretization/gap_floor/` (`eps`, `closure_rate`, `q_star` = \f$q_*/k^2\f$), validation (eps, rate >= 0; rate > 0
  needs eps > 0).
- `enabled()`, `closure_enabled()`.
- `gap(g, f)`: \f$h(g) = g\f$ for \f$g \geq 2f\f$, \f$4f^2/(4f - g)\f$ below (C¹, monotone, positive, exact above 2f);
  `gap_derivative(g, f)`.
- `mass(m2, k2)`: \f$h(q_* + m^2) - q_*\f$.
- `matrix(M, k2)` for \f$n = 1, 2\f$ (static_assert otherwise): eigenvalues floored, eigenvectors kept, via
  \f$a\mathbb 1 + bM\f$ (divided difference; \f$h'\f$ for degenerate eigenvalues); unchanged if all eigenvalue gaps
  \f$\geq 2f\f$.
- `state(InvariantState, k2)`: a copy with `U1` and `M` floored (`rho`, `U2` unchanged).
- `closure_rate(m2, k2)`: \f$\gamma P(f - g)\f$, \f$P\f$ the C¹ positive part of width \f$f/4\f$, exactly 0 above.
- `template <typename Regulator> static double regulator_minimum()`: \f$\min_x[x + R_B(1, x)]\f$, so a model can
  check or set `q_star` for its regulator.
- Works for `double`, `autodiff::real`, `autodiff::Real<2,double>` (branch on the primal value).

## 2. Coordinate maps: `fields_from_rho_gradient<NT>(x, U)` on every map

The linear map \f$U_a \mapsto\f$ fields (the inverse of `values()` for the \f$U_a\f$): Cartesian identity; polar
\f$v = (1-s)U_1 + sU_2\f$, \f$w = U_2 - U_1\f$ (W form: \f$W = r\,w\f$); sigma \f$u_a = \sigma_a U_a\f$ (exists for
double, made a template). Documented in the interface table of `invariant_coordinates.hh` (optional member, used by
the closure and by initial conditions from a \f$U_a\f$ of two invariants); not added to the concept, so external maps
keep compiling.

## 3. `def::GradientPotential`

- Member `GapFloor m_gap_floor` from the json; the `(Map, field_rel_tol)` constructor gets an optional `GapFloor`.
- `gap_floor()` accessor; `floored_state(state)` = `m_gap_floor.state(state, floor_k2())`: the model calls it on the
  states it hands to its kernels (and keeps the raw state for anything that is not a propagator, e.g. the LPA'
  rescaling term \f$\eta_a\rho_aU_a\f$). The floor is NOT applied behind the model's back.
- `floor_k2()`: the model hook `double gap_floor_k2() const` if present, else \f$k^2\f$ of `def::fRG` via a new public
  `def::fRG::get_k()`; a model with the floor on and neither throws at construction-time use.
- `source(s, x, sol)`: zero, plus the closure if `closure_rate > 0`: rates on the \f$U_a\f$ from `values()`, mapped by
  `fields_from_rho_gradient`, minus sign (KT residual convention). A model with its own source calls
  `GradientPotential::source` from it. Requires `fields_from_rho_gradient` (static_assert when the closure is used).
- Header docs: rows in "What it provides" (source) and "Optional model hooks" (gap_floor_k2), a "Gap floor" section,
  the parameters.

## 4. `def::fRG::get_k()` (model.hh)

Public `const double &get_k() const`, next to `get_time()`.

## 5. Tests (Catch2, `tests/model/gap_floor.cc`, label `invariants`) and map tests

- h: identity above 2f, C¹ at 2f, positive and monotone below, h(0) = f, \f$\sim 4f^2/|g|\f$.
- matrix: against an eigen-decomposition (random symmetric 2×2, degenerate and nearly degenerate), unchanged above;
  n = 1 equals `mass`.
- closure: 0 for \f$g \geq f + f/4\f$, linear below \f$f - f/4\f$, C¹.
- autodiff: derivatives of `mass` and `matrix` match finite differences on both sides of the switch.
- `regulator_minimum`: 1 for Litim and PolynomialExp.
- `fields_from_rho_gradient`: round trip with `values()` for Cartesian, polar (w, W), sigma.
- GradientPotential: source of a minimal polar model equals the mapped closure rates; zero with the closure off.
- Build only these (and `invariant_coordinates_tests`, `invariant_kt_2D`) with `-j2` (all tests at -j12 ran the
  machine out of memory).

## 6. Docs

`documentation/getting_started/models.md` (a paragraph and the keys), `CHANGELOG.md` (Added entry under 2.0).

## 7. Example and downstream

- `2d-potentials/ONxOMfiniteT/LPA_floor`, `LPAprime`: use `this->floored_state()` and the inherited source; keys move
  to `/discretization/gap_floor/{eps, closure_rate}`; `common/gap_floor.hh` removed; README, notes, cluster push
  whitelist updated. The fork's own `Examples/ONxOMfiniteT` is left as is.

## 8. Verification

1. Unit tests above pass; `invariant_kt_2D` unchanged.
2. Local reinstall (`DIFFRG_TEST=OFF`, `cmake --install build-dev`).
3. LPA_floor from t = 0, δ = 0.1 and δ = 0: identical to the validated runs `v_d01`, `v_d0` (same arithmetic; ≤ 1e-12
   relative expected).
4. lin36: build the fork on bigmem1 (Debian 12, GCC 12.2, as `setup/install_diffrg.pbs`) against the existing
   bundle `/remote/lin36/liu/apps/DiFfRG-1.10.1-cpu/bundled` (same versions as the local bundle: deal.II 9.7.1,
   Kokkos 5.1.1, TBB 2022.1, Boost 1.81) into `/remote/lin36/liu/Forked/DiFfRG_2Dpolar` (same layout as the local `~/master/Forked/DiFfRG_2Dpolar`); push, build and run LPAprime
   δ = 0.1 (floor on) and δ = 0 through `cluster_scripts` with `-C lin36`.
