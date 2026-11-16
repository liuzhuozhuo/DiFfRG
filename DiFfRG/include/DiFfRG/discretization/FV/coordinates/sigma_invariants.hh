#pragma once

// DiFfRG
#include <DiFfRG/common/config_tree.hh>
#include <DiFfRG/discretization/FV/coordinates/axis_widths.hh>
#include <DiFfRG/discretization/FV/coordinates/invariant_coordinates.hh>
#include <DiFfRG/discretization/mesh/configuration_mesh.hh>
#include <DiFfRG/model/fv_boundaries.hh>

// standard library
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>

namespace DiFfRG
{
  namespace FV
  {
    // clang-format off
    /**
     * @brief Field coordinates: the grid is \f$\sigma_a = \sqrt{2\rho_a}\f$, the background of multiplet \f$a\f$
     * (\f$\phi_a = (0, \dots, 0, \sigma_a)\f$), and the fields are \f$u_a = \partial_{\sigma_a} U\f$.
     *
     * The formulation of arXiv:2412.16053 (Sec. IV B) in the language of the coordinate maps. Compared to the maps in
     * the invariants, the origin is a regular point of the grid: the radial mass matrix is the field-space hessian,
     * \f[
     *   M_{ab} = U_a\delta_{ab} + 2\sqrt{\rho_a\rho_b}\,U_{ab} = \partial_{\sigma_a}\partial_{\sigma_b} U
     *          = \tfrac12(\partial_{\sigma_b} u_a + \partial_{\sigma_a} u_b)\,,
     * \f]
     * with no geometric factor that could turn grid-scale noise of \f$u\f$ into a large curvature, and a uniform
     * \f$\sigma\f$ grid resolves \f$\rho \to 0\f$ ever more finely, which is where a broken phase flattens. Terms linear
     * in the fields (explicit breaking \f$-c\,\sigma_a\f$, Yukawa masses \f$h\sigma\f$) are smooth here.
     *
     * ### Goldstone masses on the axes
     * \f$U_a = u_a/\sigma_a\f$ is 0/0 on the axis \f$\sigma_a = 0\f$, where \f$u_a\f$ is odd. Within the cell centred
     * on the axis, \f$|\sigma_a| < \sigma^{\rm reg}_a\f$ (half its width), state() blends it linearly into the limit
     * \f$\partial_{\sigma_a} u_a\f$ (l'Hôpital, Eq. (72) of the paper); faces sit at \f$|\sigma_a| \ge \sigma^{\rm reg}_a\f$
     * and use \f$u_a/\sigma_a\f$ exactly. values() has no gradients and uses \f$u_a/\sigma_a\f$ with
     * \f$|\sigma_a|\f$ clamped at \f$\sigma^{\rm reg}_a\f$; it is only evaluated at faces by the KT fluxes, and the
     * diffusion flux corrects the split anyway (def::GradientPotential evaluates \f$\mathcal F\f$ at state()).
     *
     * \f$U_{ab} = (M_{ab} - U_a\delta_{ab})/(\sigma_a\sigma_b)\f$ and third() are singular on the axes and computed
     * with \f$|\sigma_a|\f$ clamped at \f$\sigma^{\rm reg}_a\f$: build propagators from InvariantState::M.
     *
     * ### Grid and boundaries
     * Each axis must start at \f$-h/2\f$, \f$h\f$ its first cell width, so that a cell is centred on the axis (e.g.
     * `x_grid = "-0.005:0.01:2"`); the constructor checks this. The ghost cells are the parity of \f$u_a\f$ about the
     * axes, def::SigmaAxisBoundaries (\f$u_a\f$ odd in \f$\sigma_a\f$, even in the others).
     *
     * ### Damping
     * As CartesianInvariants: the curl \f$\omega_{ab} = \partial_b u_a - \partial_a u_b\f$ vanishes on gradients and is
     * damped with \f$\nu_b = c\,h_b^2\f$.
     *
     * Parameters (under `/discretization/invariant_coordinates/`): `damping` (default 20).
     *
     * @tparam dim_ number of multiplets.
     */
    // clang-format on
    template <int dim_> class SigmaInvariants
    {
    public:
      static constexpr int dim = dim_;
      /// Ghost cells: the parity of \f$u_a = \partial_{\sigma_a} U\f$ about the axes.
      template <typename Model> using Boundaries = def::SigmaAxisBoundaries<Model>;

      /// From the cell widths of every axis and the damping rate \f$c\f$; checks that each axis is centred on 0.
      SigmaInvariants(const std::array<AxisWidths, dim> &widths, const double damping)
          : widths(widths), damping(damping)
      {
        for (int a = 0; a < dim; ++a) {
          const double h = widths[a].first();
          if (std::abs(widths[a].lower() + 0.5 * h) > 1e-9 * h)
            throw std::invalid_argument("SigmaInvariants: axis " + std::to_string(a) + " must start at -h/2 = " +
                                        std::to_string(-0.5 * h) + " (h = its first cell width) so that a cell is " +
                                        "centred on sigma = 0; it starts at " + std::to_string(widths[a].lower()) +
                                        ". E.g. x_grid = \"-0.005:0.01:2\".");
          m_sigma_reg[a] = 0.5 * h;
        }
      }

      /// From the mesh in `/discretization/grid/` and `/discretization/invariant_coordinates/damping`.
      explicit SigmaInvariants(const ConfigTree &json)
          : SigmaInvariants(axis_widths(Config::ConfigurationMesh<dim>(json)),
                            json.get_double("/discretization/invariant_coordinates/damping", 20.))
      {
      }

      /// \f$\rho_a = \sigma_a^2/2\f$.
      std::array<double, dim> invariants(const Point<dim> &x) const
      {
        std::array<double, dim> rho;
        for (int a = 0; a < dim; ++a)
          rho[a] = 0.5 * x[a] * x[a];
        return rho;
      }

      /// \f$\partial_{\sigma_a} U = u_a\f$.
      std::array<double, dim> potential_gradient(const Point<dim> & /*x*/, const InvariantFields<dim, double> &u) const
      {
        return u;
      }

      /// \f$\rho_a\f$, \f$U_a = u_a/\sigma_a\f$ (\f$|\sigma_a|\f$ clamped at \f$\sigma^{\rm reg}_a\f$), \f$M = {\rm diag}(U_a)\f$.
      template <typename NT>
      InvariantState<dim, NT> values(const Point<dim> &x, const InvariantFields<dim, NT> &u) const
      {
        InvariantState<dim, NT> state;
        state.rho = invariants(x);
        for (int a = 0; a < dim; ++a)
          state.U1[a] = u[a] / clamped(x[a], a);
        for (auto &row : state.U2)
          row.fill(NT(0.));
        for (int a = 0; a < dim; ++a)
          for (int b = 0; b < dim; ++b)
            state.M[a][b] = a == b ? state.U1[a] : NT(0.);
        return state;
      }

      /**
       * @brief \f$\rho_a\f$, \f$U_a\f$ (blended into \f$\partial_{\sigma_a} u_a\f$ on the axis cell), \f$M_{ab}\f$ = the
       * symmetrised field-space gradient of \f$u\f$, and \f$U_{ab} = (M_{ab} - U_a\delta_{ab})/(\sigma_a\sigma_b)\f$.
       */
      template <typename NT>
      InvariantState<dim, NT> state(const Point<dim> &x, const InvariantFields<dim, NT> &u,
                                    const InvariantFieldGradients<dim, NT> &du) const
      {
        InvariantState<dim, NT> state;
        state.rho = invariants(x);
        for (int a = 0; a < dim; ++a) {
          const double sig = std::abs(x[a]), reg = m_sigma_reg[a];
          if (sig >= reg)
            state.U1[a] = u[a] / x[a];
          else {
            // l'Hôpital inside the axis cell: u_a / sigma_a -> d u_a / d sigma_a as sigma_a -> 0, blended with
            // w = |sigma_a| / reg; w u_a / sigma_a = sgn(sigma_a) u_a / reg needs no division by sigma_a.
            const double w = sig / reg;
            const double sgn = x[a] > 0. ? 1. : (x[a] < 0. ? -1. : 0.);
            state.U1[a] = (sgn / reg) * u[a] + (1. - w) * du[a][a];
          }
        }
        for (int a = 0; a < dim; ++a)
          for (int b = 0; b < dim; ++b)
            state.M[a][b] = 0.5 * (du[a][b] + du[b][a]);
        for (int a = 0; a < dim; ++a)
          for (int b = 0; b < dim; ++b)
            state.U2[a][b] = (state.M[a][b] - (a == b ? state.U1[a] : NT(0.))) / (clamped(x[a], a) * clamped(x[b], b));
        return state;
      }

      /**
       * @brief \f$U_{abc}\f$ from \f$U_{abc} = \partial_{\sigma_c} U_{ab} / \sigma_c\f$ by the chain rule, with
       * \f$|\sigma_a|\f$ clamped at \f$\sigma^{\rm reg}_a\f$ (singular on the axes, approximate there).
       */
      InvariantThirdDerivatives<dim> third(const Point<dim> &x, const InvariantFields<dim, double> &u,
                                           const InvariantFieldGradients<dim, double> &du,
                                           const InvariantFieldHessians<dim> &d2u) const
      {
        const auto st = state<double>(x, u, du);
        std::array<double, dim> sg;
        for (int a = 0; a < dim; ++a)
          sg[a] = clamped(x[a], a);
        // T_abc = d^3 U / dsigma_a dsigma_b dsigma_c, symmetrised
        const auto T = [&](const int a, const int b, const int c) {
          return (d2u[a][b][c] + d2u[b][c][a] + d2u[c][a][b]) / 3.;
        };
        // d U_a / d sigma_c = (M_ac - delta_ac U_a) / sigma_a
        const auto dU1 = [&](const int a, const int c) { return (st.M[a][c] - (a == c ? st.U1[a] : 0.)) / sg[a]; };
        InvariantThirdDerivatives<dim> U3;
        for (int a = 0; a < dim; ++a)
          for (int b = 0; b < dim; ++b)
            for (int c = 0; c < dim; ++c) {
              const double num = st.M[a][b] - (a == b ? st.U1[a] : 0.);
              const double dnum = T(a, b, c) - (a == b ? dU1(a, c) : 0.);
              const double ds = (a == c ? 1. / sg[a] : 0.) + (b == c ? 1. / sg[b] : 0.);
              const double dU2 = dnum / (sg[a] * sg[b]) - num / (sg[a] * sg[b]) * ds;
              U3[a][b][c] = dU2 / sg[c];
            }
        return U3;
      }

      /// Every field carries \f$\mathcal F\f$ unweighted.
      double flux_weight(const Point<dim> & /*x*/, const unsigned int /*i*/) const { return 1.; }

      /// Adds the curl damping flux, `D[a][b] -= nu_b omega_ab`, `D[b][a] += nu_a omega_ab`.
      template <typename NT>
      void damping_flux(InvariantFieldGradients<dim, NT> &D, const Point<dim> &x,
                        const InvariantFields<dim, NT> & /*u*/, const InvariantFieldGradients<dim, NT> &du) const
      {
        if (!(damping > 0.)) return;
        std::array<double, dim> nu;
        for (int a = 0; a < dim; ++a)
          nu[a] = damping * widths[a].width(x[a]) * widths[a].width(x[a]);
        for (int a = 0; a < dim; ++a)
          for (int b = a + 1; b < dim; ++b) {
            const NT omega = du[a][b] - du[b][a];
            D[a][b] -= nu[b] * omega;
            D[b][a] += nu[a] * omega;
          }
      }

      /// \f$u_a = \sigma_a f(\rho)\f$, \f$\rho = \sum_b \sigma_b^2/2\f$, for an \f$O(N)\f$-symmetric \f$U\f$ with \f$U' = f\f$.
      template <typename F> InvariantFields<dim, double> initial_fields(const Point<dim> &x, const F &f) const
      {
        double rho = 0.;
        for (int a = 0; a < dim; ++a)
          rho += 0.5 * x[a] * x[a];
        InvariantFields<dim, double> u;
        for (int a = 0; a < dim; ++a)
          u[a] = x[a] * f(rho);
        return u;
      }

      /// The fields \f$u_a = \sigma_a U_a\f$ from the gradient \f$U_a = \partial_{\rho_a} U\f$ at @p x.
      template <typename NT>
      InvariantFields<dim, NT> fields_from_rho_gradient(const Point<dim> &x, const std::array<NT, dim> &U1) const
      {
        InvariantFields<dim, NT> u;
        for (int a = 0; a < dim; ++a)
          u[a] = x[a] * U1[a];
        return u;
      }

      /// No relative tolerance.
      double tolerance_scale(const Point<dim> & /*x*/, const InvariantFields<dim, double> & /*u*/,
                             const unsigned int /*i*/) const
      {
        return 0.;
      }

      /// The cell widths along axis @p a.
      const AxisWidths &axis(const unsigned int a) const { return widths[a]; }
      /// Half the width of the cell on the axis \f$\sigma_a = 0\f$: the blend radius of \f$U_a\f$.
      double sigma_reg(const unsigned int a) const { return m_sigma_reg[a]; }

    private:
      /// \f$\sigma_a\f$ with its modulus clamped at \f$\sigma^{\rm reg}_a\f$, sign kept (+ at 0).
      double clamped(const double sigma, const int a) const
      {
        const double m = std::max(std::abs(sigma), m_sigma_reg[a]);
        return sigma < 0. ? -m : m;
      }

      static std::array<AxisWidths, dim> axis_widths(const Config::ConfigurationMesh<dim> &mesh)
      {
        std::array<AxisWidths, dim> w;
        for (int a = 0; a < dim; ++a)
          w[a] = AxisWidths(mesh, a);
        return w;
      }

      std::array<AxisWidths, dim> widths;
      double damping;
      std::array<double, dim> m_sigma_reg{};
    };
    static_assert(InvariantCoordinateMap<SigmaInvariants<2>>);
  } // namespace FV
} // namespace DiFfRG
