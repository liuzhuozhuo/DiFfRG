#pragma once

// DiFfRG
#include <DiFfRG/common/config_tree.hh>
#include <DiFfRG/common/math.hh>
#include <DiFfRG/discretization/FV/coordinates/invariant_coordinates.hh>

// external libraries
#include <autodiff/forward/real.hpp>

// standard library
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <type_traits>

// clang-format off
/**
 * @file gap_floor.hh
 * @brief DiFfRG::GapFloor: a floor on the propagator gaps of a potential flow, which carries a KT flow of a potential
 * through the approach to convexity (def::GradientPotential).
 *
 * ### The problem
 * In a broken phase the effective potential becomes convex as \f$k \to 0\f$: the flow flattens the region inside the
 * minimum by driving the gaps \f$g = q_\ast + m^2\f$ there towards the regulator pole, \f$g \to 0^+\f$
 * (\f$q_\ast = \min_p[p^2 + R_B(k^2, p^2)]\f$). The flow of a gap contains \f$\propto \dot R/g^2\f$, an infinitely stiff
 * barrier. A discretised flow cannot follow it: once the stiffness (enhanced e.g. by the \f$1/r\f$ weight of the
 * polar origin) makes a Newton step of the implicit solver overshoot the remaining gap, the trial state lies beyond
 * the pole, the residual changes sign and grows without bound, and the step fails down to the minimal step size.
 *
 * ### Floor
 * With \f$f = \varepsilon k^2\f$ every gap that reaches a propagator is replaced by
 * \f[
 *   h(g) = \begin{cases} g, & g \geq 2f, \\ \dfrac{4f^2}{4f - g}, & g < 2f. \end{cases}
 * \f]
 * \f$h\f$ is \f$C^1\f$, monotone and positive, \f$h(0) = f\f$, \f$h \simeq 4f^2/|g|\f$ for \f$g \to -\infty\f$: no pole
 * for any trial state, a stiffness \f$\propto h^{-2} \leq f^{-2}\f$ for \f$g \geq 0\f$, a flattening drive that keeps
 * growing if an interior sinks, and **exactly the identity** for \f$g \geq 2f\f$, so states away from the barrier are
 * evaluated unchanged. The Goldstone masses are floored as \f$U_a \mapsto h(q_\ast + U_a) - q_\ast\f$, a mass matrix
 * \f$M\f$ (the radial block) as a matrix function: its eigenvalues are floored and its eigenvectors kept,
 * \f$M \mapsto a\mathbb 1 + bM\f$ with \f$b\f$ the divided difference of the floored eigenvalue between the two
 * eigenvalues (its derivative for degenerate ones) and \f$a\f$ from the trace.
 *
 * ### Static mass shifts
 * A chemical potential \f$\mu\f$ of a U(1) inside multiplet \f$a\f$ lowers the static (zero-frequency) gaps of its
 * modes: \f$(p_0 + i\mu)^2 \to -\mu^2\f$ at \f$p_0 = 0\f$, so the barrier is at \f$q_\ast + U_a - \mu^2 = 0\f$, not at
 * \f$q_\ast + U_a = 0\f$ (e.g. the charged pions at isospin chemical potential, \f$\delta = \mu_\pi^2\f$). With shifts
 * \f$\delta_a\f$ the floor acts on \f$U_a - \delta_a\f$ and on \f$M - \mathrm{diag}(\delta)\f$, and the
 * shift is added back: \f$U_a \mapsto h(q_\ast + U_a - \delta_a) - q_\ast + \delta_a\f$. All functions take the
 * shift as an optional last argument (default 0); states above the floor stay unchanged bit for bit; def::GradientPotential reads it
 * from the model hook `gap_floor_shift()`.
 *
 * The floor is an exact identity away from the barrier on purpose: an everywhere-smooth form
 * (\f$\tfrac12[g + \sqrt{g^2 + 4f^2}]\f$) leaves a tail \f$\propto f^2/g\f$ on every state.
 *
 * The floor is a function of the propagator gaps inside the flow \f$\mathcal F\f$ of the potential, so the evolved
 * gradient fields stay the gradient of one potential. Sources acting on the gradient fields separately (an earlier
 * "interior closure" relaxing each floored Goldstone gap) do not: with unequal masses they give the fields a curl, and
 * in a condensed phase that produced a spurious, path-dependent minimum. They are deliberately not provided.
 *
 * ### Parameters (`/discretization/gap_floor/`)
 * | key | default | |
 * |-----|---------|-|
 * | `eps` | 0 | \f$\varepsilon\f$ of \f$f = \varepsilon k^2\f$; 0 switches the floor off |
 * | `q_star` | 1 | \f$q_\ast/k^2\f$ of the regulator, see regulator_minimum() (1 for Litim, PolynomialExp, ...) |
 *
 * def::GradientPotential owns a GapFloor and applies it through `floored_state()`.
 */
// clang-format on

namespace DiFfRG
{
  /// The floor of gap_floor.hh.
  class GapFloor
  {
  public:
    struct Parameters {
      /// \f$\varepsilon\f$ of \f$f = \varepsilon k^2\f$ (0: off).
      double eps = 0.;
      /// \f$q_\ast/k^2\f$ of the regulator.
      double q_star = 1.;
    };

    /// Floor off.
    GapFloor() = default;

    explicit GapFloor(const Parameters &p) : prm(p) { validate(); }

    /// From `/discretization/gap_floor/` (all keys optional, see gap_floor.hh).
    explicit GapFloor(const ConfigTree &json)
    {
      const std::string root = "/discretization/gap_floor/";
      prm.eps = json.get_double(root + "eps", 0.);
      prm.q_star = json.get_double(root + "q_star", 1.);
      validate();
    }

    const Parameters &parameters() const { return prm; }
    /// Whether the floor is on.
    bool enabled() const { return prm.eps > 0.; }

    /// The value of @p x without derivatives (double or autodiff).
    template <typename NT> static double primal(const NT &x)
    {
      if constexpr (is_autodiff_real_v<NT>)
        return double(autodiff::val(x));
      else
        return double(x);
    }

    /// The floored gap \f$h(g)\f$ for the floor scale @p f.
    template <typename NT> static NT gap(const NT &g, const double f)
    {
      if (primal(g) >= 2. * f) return g;
      return 4. * f * f / (4. * f - g);
    }

    /// \f$h'(g)\f$.
    template <typename NT> static NT gap_derivative(const NT &g, const double f)
    {
      if (primal(g) >= 2. * f) return NT(1.);
      const NT d = 4. * f - g;
      return 4. * f * f / (d * d);
    }

    /**
     * @brief A Goldstone mass \f$m^2 \mapsto h(q_\ast + m^2 - \delta) - q_\ast + \delta\f$ at the scale \f$k^2\f$ =
     * @p k2, with the static shift \f$\delta\f$ = @p shift (unchanged if off).
     */
    template <typename NT> NT mass(const NT &m2, const double k2, const double shift = 0.) const
    {
      if (!enabled()) return m2;
      const double q = prm.q_star * k2, f = prm.eps * k2;
      // exactly m2 above the floor (h(q + m2) - q would differ by round-off)
      if (primal(m2) - shift + q >= 2. * f) return m2;
      return gap(NT(q + m2 - shift), f) - q + shift;
    }

    /**
     * @brief A symmetric \f$n\times n\f$ mass matrix (\f$n = 1, 2\f$) with floored eigenvalues and the same
     * eigenvectors, \f$a\mathbb 1 + bM\f$; unchanged if off or if all eigenvalue gaps are \f$\geq 2f\f$. With static
     * shifts @p shift the matrix function acts on \f$M - \mathrm{diag}(\delta)\f$ and the shifts are added back.
     */
    template <typename NT, size_t n>
    std::array<std::array<NT, n>, n> matrix(const std::array<std::array<NT, n>, n> &M, const double k2,
                                            const std::array<double, n> &shift = {}) const
    {
      static_assert(n == 1 || n == 2, "GapFloor::matrix: implemented for 1x1 and 2x2 mass matrices.");
      if (!enabled()) return M;
      if constexpr (n == 1) {
        return {{{mass(M[0][0], k2, shift[0])}}};
      } else {
        using std::sqrt;
        const double q = prm.q_star * k2, f = prm.eps * k2;
        const NT m00 = M[0][0] - shift[0], m11 = M[1][1] - shift[1]; // the shifted diagonal
        const NT c = 0.5 * (m00 + m11), h = 0.5 * (m00 - m11);
        const NT d2 = h * h + M[0][1] * M[0][1]; // eigenvalues c -+ d
        const NT g0 = q + c;                     // gap of the mean eigenvalue
        const double g0v = primal(g0), d2v = primal(d2);
        // smallest gap g0 - d >= 2f: nothing to floor
        if (g0v >= 2. * f && (g0v - 2. * f) * (g0v - 2. * f) >= d2v) return M;
        NT a, b;
        if (d2v > powr<2>(1e-6 * f)) {
          const NT d = sqrt(d2);
          const NT hp = gap(NT(g0 + d), f), hm = gap(NT(g0 - d), f);
          b = (hp - hm) / (2. * d);
          a = 0.5 * (hp + hm) - q - b * c;
        } else {
          // (nearly) degenerate eigenvalues: the divided difference is h'(g0) up to O(d^2)
          b = gap_derivative(g0, f);
          a = gap(g0, f) - q - b * c;
        }
        std::array<std::array<NT, n>, n> R;
        R[0][0] = a + b * m00 + shift[0];
        R[1][1] = a + b * m11 + shift[1];
        R[0][1] = R[1][0] = b * M[0][1];
        return R;
      }
    }

    /**
     * @brief A copy of @p state with the Goldstone masses `U1` and the mass matrix `M` floored (`rho`, `U2`
     * unchanged), with the static shifts @p shift of the invariants.
     */
    template <int dim, typename NT>
    FV::InvariantState<dim, NT> state(const FV::InvariantState<dim, NT> &state, const double k2,
                                      const std::array<double, size_t(dim)> &shift = {}) const
    {
      if (!enabled()) return state;
      auto s = state;
      for (int a = 0; a < dim; ++a)
        s.U1[a] = mass(state.U1[a], k2, shift[a]);
      if constexpr (dim == 1 || dim == 2) {
        std::array<std::array<NT, dim>, dim> M;
        for (int a = 0; a < dim; ++a)
          for (int b = 0; b < dim; ++b)
            M[a][b] = state.M[a][b];
        const auto F = matrix(M, k2, shift);
        for (int a = 0; a < dim; ++a)
          for (int b = 0; b < dim; ++b)
            s.M[a][b] = F[a][b];
      } else
        static_assert(dim <= 2, "GapFloor::state: the mass-matrix floor is implemented for up to two invariants.");
      return s;
    }

    /**
     * @brief \f$q_\ast/k^2 = \min_x[x + R_B(1, x)]\f$, \f$x = p^2/k^2\f$, of a regulator (scan of \f$x \in [0, 10]\f$ and
     * golden-section refinement). 1 for every regulator with \f$p^2 + R_B \geq k^2\f$ (Litim, PolynomialExp, ...).
     */
    template <typename Regulator> static double regulator_minimum()
    {
      const auto q = [](const double x) { return x + double(Regulator::RB(1., x)); };
      double xb = 0., qb = q(0.);
      for (int i = 1; i <= 10000; ++i) {
        const double x = 1e-3 * i, v = q(x);
        if (v < qb) qb = v, xb = x;
      }
      double a = std::max(0., xb - 1e-3), b = xb + 1e-3;
      const double gr = 0.5 * (std::sqrt(5.) - 1.);
      for (int i = 0; i < 100; ++i) {
        const double c = b - gr * (b - a), d = a + gr * (b - a);
        if (q(c) < q(d))
          b = d;
        else
          a = c;
      }
      return std::min(qb, q(0.5 * (a + b)));
    }

  private:
    Parameters prm;

    void validate() const
    {
      if (!(prm.eps >= 0.)) throw std::invalid_argument("GapFloor: /discretization/gap_floor/eps must be >= 0.");
      if (!(prm.q_star > 0.)) throw std::invalid_argument("GapFloor: q_star must be > 0.");
    }
  };
} // namespace DiFfRG
