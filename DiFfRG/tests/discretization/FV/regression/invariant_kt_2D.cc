// Gradient-form KT for a potential of two invariants (def::GradientPotential) on the polar and Cartesian maps,
// against the same flow in one invariant.
//
// Zero-dimensional O(N1) x O(N2) LPA, rho_a = phi_a^2 / 2 for the two multiplets, regulator r = k = Lambda e^{-t}:
//   d_t U = -F,  F = r/2 [ (N1 - 1)/(r + U_1) + (N2 - 1)/(r + U_2) + tr (r + M)^{-1} ],
//   M = [[U_1 + 2 rho_1 U_11, 2 sqrt(rho_1 rho_2) U_12], [., U_2 + 2 rho_2 U_22]],
// and in one invariant rho = rho_1 + rho_2, F = r/2 [ (N - 1)/(r + U') + 1/(r + U' + 2 rho U'') ], N = N1 + N2.
// From an O(N)-symmetric start the polar fields are v(r, s) = U'(r), w = 0 exactly, and the polar flux does not
// depend on s: v must follow the 1D flow to the time-stepping tolerance.

#include "DiFfRG/discretization/FV/assembler/KurganovTadmor.hh"
#include "DiFfRG/discretization/FV/discretization.hh"
#include "DiFfRG/timestepping/timestepping.hh"
#include "kt_regression_helpers.hh"

#include <DiFfRG/common/config_tree.hh>
#include <DiFfRG/discretization/FV/coordinates/invariant_coordinates.hh>
#include <DiFfRG/discretization/FV/coordinates/polar_invariants.hh>
#include <DiFfRG/discretization/data/output_session.hh>
#include <DiFfRG/discretization/mesh/rectangular_mesh.hh>
#include <DiFfRG/model/gradient_potential.hh>
#include <DiFfRG/model/model.hh>

#include <catch2/catch_all.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
  using namespace DiFfRG;
  using namespace dealii;

  constexpr double Lambda = 10.;
  constexpr double final_time = 3.5; // r = 0.30
  constexpr double N1 = 2., N2 = 2.;
  constexpr double m2 = -0.2, lambda = 1.;
  constexpr double rho_max = 2.;

  /// \f$U'_\Lambda(\rho)\f$ and \f$U_\Lambda(\rho)\f$.
  double u_Lambda(const double rho) { return m2 + lambda * rho; }
  double U_Lambda(const double rho) { return m2 * rho + 0.5 * lambda * rho * rho; }

  /// The gradient fields, and with `passive` a passive potential value "U" (gradient_potential.hh) as last component.
  template <int n, bool passive> struct ComponentsOf;
  template <> struct ComponentsOf<1, false> {
    using type = ComponentDescriptor<FEFunctionDescriptor<Scalar<"u">>>;
  };
  template <> struct ComponentsOf<2, false> {
    using type = ComponentDescriptor<FEFunctionDescriptor<Scalar<"u1">, Scalar<"u2">>>;
  };
  template <> struct ComponentsOf<1, true> {
    using type = ComponentDescriptor<FEFunctionDescriptor<Scalar<"u">, Scalar<"U">>>;
  };
  template <> struct ComponentsOf<2, true> {
    using type = ComponentDescriptor<FEFunctionDescriptor<Scalar<"u1">, Scalar<"u2">, Scalar<"U">>>;
  };
  template <int n, bool passive> struct PassiveComponent {
  };
  template <int n> struct PassiveComponent<n, true> {
    static constexpr size_t passive_potential_component = n;
  };

  /// The 0D O(N1) x O(N2) LPA on a coordinate map. `batched`: 0 per point, 1 through potential_flux_batch, 2 also
  /// through potential_curvature_flux_batch. `passive`: with the passive potential value U.
  template <typename Map, int batched, bool passive, FixedString... fields>
  class ONxOM
      : public def::GradientPotential<ONxOM<Map, batched, passive, fields...>,
                                      typename ComponentsOf<Map::dim, passive>::type, Map, fields...>,
        public def::fRG,
        public def::FVDefaultBoundaries<ONxOM<Map, batched, passive, fields...>>,
        public def::AD<ONxOM<Map, batched, passive, fields...>>,
        public PassiveComponent<Map::dim, passive>
  {
    using Base = def::GradientPotential<ONxOM, typename ComponentsOf<Map::dim, passive>::type, Map, fields...>;

  public:
    static constexpr int dim = Map::dim;
    static constexpr bool readouts_use_potential = false;

    explicit ONxOM(const ConfigTree &json, const double symmetry_breaking = 0.)
        : Base(json), def::fRG(json), delta(symmetry_breaking)
    {
    }

    /// \f$U_\Lambda = U_{O(N)}(\rho_1 + \rho_2) + \delta\rho_2\f$.
    template <typename Vector> void initial_condition(const Point<dim> &x, Vector &values) const
    {
      this->gradient_initial_condition(x, values, u_Lambda, U_Lambda);
      if constexpr (dim == 2) {
        if constexpr (std::is_same_v<Map, FV::PolarInvariants>) {
          // v += s delta, w (or W = r w) += delta
          values[0] += x[1] * delta;
          values[1] += this->coordinates().parameters().form == FV::PolarForm::w ? delta : std::max(x[0], 0.) * delta;
        } else
          values[1] += delta;
      }
    }

    template <typename NT, typename Solution>
    NT potential_flux(const FV::InvariantState<dim, NT> &s, const Point<dim> & /*x*/, const Solution & /*sol*/) const
    {
      return F(s);
    }

    template <typename NT, typename Batch>
    void potential_flux_batch(std::vector<NT> &J, const std::vector<FV::InvariantState<dim, NT>> &states,
                              const Batch & /*batch*/) const
      requires(batched > 0)
    {
      for (size_t i = 0; i < states.size(); ++i)
        J[i] = F(states[i]);
    }

    template <typename NT, typename Batch>
    void potential_curvature_flux_batch(std::vector<NT> &D, const std::vector<FV::InvariantState<dim, NT>> &states,
                                        const Batch & /*batch*/) const
      requires(batched > 1)
    {
      for (size_t i = 0; i < states.size(); ++i) {
        auto s0 = states[i];
        FV::strip_curvature(s0);
        D[i] = F(states[i]) - F(s0);
      }
    }

  private:
    /// The flow from the radial mass matrix InvariantState::M, as models should build it (all maps provide it).
    template <typename NT> NT F(const FV::InvariantState<dim, NT> &s) const
    {
      const double r = k;
      if constexpr (dim == 1)
        return 0.5 * r * ((N1 + N2 - 1.) / (r + s.U1[0]) + 1. / (r + s.M[0][0]));
      else {
        const NT a = r + s.M[0][0];
        const NT d = r + s.M[1][1];
        const NT b = s.M[0][1];
        return 0.5 * r * ((N1 - 1.) / (r + s.U1[0]) + (N2 - 1.) / (r + s.U1[1]) + (a + d) / (a * d - b * b));
      }
    }

    double delta;
  };

  using Model1D = ONxOM<FV::CartesianInvariants<1>, 0, false, "u">;
  template <int batched, bool passive = false> using ModelPolar = ONxOM<FV::PolarInvariants, batched, passive, "u1", "u2">;
  using ModelCartesian = ONxOM<FV::CartesianInvariants<2>, 0, false, "u1", "u2">;
  using Model1DPassive = ONxOM<FV::CartesianInvariants<1>, 0, true, "u">;

  ConfigTree make_json(const std::string &x_grid, const std::string &y_grid, const std::string &polar_form = "w")
  {
    return json::value(
        {{"physical", {{"Lambda", Lambda}}},
         {"discretization",
          {{"fe_order", 0},
           {"overintegration", 0},
           {"output_subdivisions", 1},
           {"EoM_abs_tol", 1.0e-10},
           {"EoM_max_iter", 0},
           {"grid", {{"x_grid", x_grid}, {"y_grid", y_grid}, {"z_grid", "0:1:1"}, {"refine", 0}}},
           {"invariant_coordinates", {{"polar_form", polar_form}, {"damping", 20.}}}}},
         {"timestepping",
          {{"final_time", final_time},
           {"output_dt", final_time},
           {"explicit",
            {{"dt", 1.0e-4}, {"minimal_dt", 1.0e-12}, {"maximal_dt", 1.0}, {"abs_tol", 1.0e-12}, {"rel_tol", 1.0e-10}}},
           {"implicit",
            {{"dt", 1.0e-4},
             {"minimal_dt", 1.0e-14},
             {"maximal_dt", 0.1},
             {"abs_tol", 1.0e-11},
             {"rel_tol", 1.0e-9}}}}},
         {"output", {{"verbosity", 0}, {"vtk", false}, {"hdf5", false}}}});
  }

  /// The final solution, per cell centre: centre -> values of all components.
  using Profile = std::map<std::array<double, 2>, std::vector<double>>;

  template <typename Model, int dim> Profile run(const ConfigTree &json, Model model, const std::string &name)
  {
    using Components = typename Model::Components;
    using Mesh = RectangularMeshSerial<dim>;
    using Discretization = FV::Discretization<Components, Mesh, double>;
    using VectorType = typename Discretization::VectorType;
    using Reconstructor = def::TVDReconstructor<dim, def::MinModLimiter, double>;
    using Assembler = FV::KurganovTadmor::Assembler<Discretization, Model, Reconstructor>;

    kt_regression::ensure_logger();
    Mesh mesh{Config::ConfigurationMesh<dim>(json)};
    Discretization discretization(mesh, json);
    Assembler assembler(discretization, model, json);
    auto path = OutputPath::temporary(TemporaryRetention::remove_on_destruction, name, "output");
    OutputSession<Discretization> data_out(path, json);
    auto adaptor = std::make_unique<NoAdaptivity<VectorType>>();
    TimeStepperSUNDIALS_IDA<Discretization> time_stepper(json, assembler, data_out, *adaptor);

    FV::FlowingVariables<Discretization> state(discretization);
    state.interpolate(model);
    discretization.get_constraints().distribute(state.spatial_data());
    time_stepper.run(state, 0.0, final_time);

    const auto &dof_handler = discretization.get_dof_handler();
    const auto &fe = discretization.get_fe();
    const auto &solution = state.spatial_data();
    Profile profile;
    std::vector<types::global_dof_index> dofs(fe.dofs_per_cell);
    for (const auto &cell : dof_handler.active_cell_iterators()) {
      cell->get_dof_indices(dofs);
      std::array<double, 2> key{{cell->center()[0], dim == 2 ? cell->center()[dim - 1] : 0.}};
      auto &values = profile[key];
      values.resize(fe.n_components());
      for (unsigned int i = 0; i < fe.dofs_per_cell; ++i)
        values[fe.system_to_component_index(i).first] = solution[dofs[i]];
    }
    return profile;
  }

  /// Linear interpolation of the 1D profile at rho.
  double interpolate_1D(const Profile &p, const double rho)
  {
    auto hi = p.lower_bound({{rho, 0.}});
    if (hi == p.end()) --hi;
    if (hi == p.begin()) ++hi;
    auto lo = std::prev(hi);
    const double x0 = lo->first[0], x1 = hi->first[0];
    return lo->second[0] + (rho - x0) / (x1 - x0) * (hi->second[0] - lo->second[0]);
  }

  /// Bilinear interpolation of component c of a 2D profile on a uniform grid at (x, y).
  double interpolate_2D(const Profile &p, const double x, const double y, const unsigned int c, const double hx,
                        const double hy)
  {
    const auto centre = [](double z, double h) { return (std::floor(z / h - 0.5) + 0.5) * h; };
    const double x0 = centre(x, hx), y0 = centre(y, hy);
    const auto value = [&](double xi, double yi) {
      const auto it = p.find({{xi, yi}});
      if (it != p.end()) return it->second[c];
      // tolerant lookup (round-off in the cell centres)
      for (const auto &[key, v] : p)
        if (std::abs(key[0] - xi) < 1e-9 && std::abs(key[1] - yi) < 1e-9) return v[c];
      throw std::runtime_error("interpolate_2D: point outside the grid");
    };
    const double tx = (x - x0) / hx, ty = (y - y0) / hy;
    return (1. - tx) * (1. - ty) * value(x0, y0) + tx * (1. - ty) * value(x0 + hx, y0) +
           (1. - tx) * ty * value(x0, y0 + hy) + tx * ty * value(x0 + hx, y0 + hy);
  }

  const std::string r_grid = "0:0.01:2";
  const std::string s_grid = "0:0.0625:1";
  const std::string c_grid = "0:0.04:2";

  const Profile &reference_1D()
  {
    static const Profile p = [] {
      const auto json = make_json(r_grid, "0:1:1");
      return run<Model1D, 1>(json, Model1D(json), "invariant_kt_2D_1D");
    }();
    return p;
  }
} // namespace

TEST_CASE("Polar O(2)xO(2) from an O(4)-symmetric start follows the 1D O(4) flow", "[2d][FV][KT][invariants]")
{
  const auto &ref = reference_1D();
  for (const std::string form : {"w", "W"}) {
    CAPTURE(form);
    const auto json = make_json(r_grid, s_grid, form);
    const auto polar = run<ModelPolar<0>, 2>(json, ModelPolar<0>(json), "invariant_kt_2D_polar");
    double dv = 0., w = 0.;
    for (const auto &[x, values] : polar) {
      dv = std::max(dv, std::abs(values[0] - interpolate_1D(ref, x[0])));
      w = std::max(w, std::abs(values[1]));
    }
    std::clog << std::setprecision(6) << "[invariant_kt_2D] polar (" << form << ") vs 1D: max |v - u| = " << dv
              << ", max |w| = " << w << '\n';
    // both to the time-stepping tolerance (implicit rel_tol 1e-9, |v| = O(1)): w is zero only up to it
    CHECK(dv < 1e-7);
    CHECK(w < 1e-8);
  }
}

namespace
{
  /// Residual and jacobian of one polar KT assembly at a perturbed state, at RG time t = 2.
  template <int batched, bool passive = false> struct PolarAssembly {
    using Model = ModelPolar<batched, passive>;
    using Discretization = FV::Discretization<typename Model::Components, RectangularMeshSerial<2>, double>;
    using Assembler =
        FV::KurganovTadmor::Assembler<Discretization, Model, def::TVDReconstructor<2, def::MinModLimiter, double>>;
    using VectorType = typename Discretization::VectorType;

    ConfigTree json;
    Model model;
    RectangularMeshSerial<2> mesh;
    Discretization discretization;
    Assembler assembler;
    VectorType u, u_dot;
    SparseMatrix<double> J;

    PolarAssembly()
        : json(make_json("0:0.05:2", s_grid)), model(json, 0.05), mesh(Config::ConfigurationMesh<2>(json)),
          discretization(mesh, json), assembler(discretization, model, json)
    {
      kt_regression::ensure_logger();
      FV::FlowingVariables<Discretization> state(discretization);
      state.interpolate(model);
      u = state.spatial_data();
      for (size_t i = 0; i < u.size(); ++i)
        u[i] += 0.01 * std::sin(1.7 * double(i));
      u_dot.reinit(u.size());
      J.reinit(assembler.get_sparsity_pattern_jacobian());
      assembler.set_time(2.);
    }

    VectorType residual()
    {
      VectorType r(u.size());
      assembler.residual(r, u, 1., u_dot, 0.);
      return r;
    }
    const SparseMatrix<double> &jacobian()
    {
      J = 0.;
      assembler.jacobian(J, u, 1., u_dot, 0., 0.);
      return J;
    }
  };
} // namespace

TEMPLATE_TEST_CASE_SIG("Polar potential_flux_batch assembles as the per-point path", "[2d][FV][KT][invariants]",
                       ((int mode, bool passive), mode, passive), (1, false), (2, false), (1, true), (2, true))
{
  PolarAssembly<mode, passive> batched;
  PolarAssembly<0, passive> per_point;
  const auto r_b = batched.residual(), r_p = per_point.residual();
  auto dr = r_b;
  dr -= r_p;
  REQUIRE(r_p.linfty_norm() > 0.);
  CHECK(dr.linfty_norm() <= 1e-12 * r_p.linfty_norm());

  const auto &J_p = per_point.jacobian();
  const auto &J_b = batched.jacobian();
  double worst = 0., scale = 0.;
  for (auto it = J_p.begin(); it != J_p.end(); ++it) {
    worst = std::max(worst, std::abs(it->value() - J_b.el(it->row(), it->column())));
    scale = std::max(scale, std::abs(it->value()));
  }
  REQUIRE(scale > 0.);
  CHECK(worst <= 1e-12 * scale);
}

TEST_CASE("Cartesian and polar maps agree on an O(2)xO(2) flow", "[2d][FV][KT][invariants]")
{
  const auto &ref = reference_1D();
  const auto json_c = make_json(c_grid, c_grid);
  const auto json_p = make_json(r_grid, s_grid);

  // O(4)-symmetric: the Cartesian map against the 1D flow
  {
    const auto cart = run<ModelCartesian, 2>(json_c, ModelCartesian(json_c), "invariant_kt_2D_cart");
    double d = 0.;
    for (const auto &[x, values] : cart) {
      const double rho = x[0] + x[1];
      if (rho > 0.8 * rho_max) continue;
      const double u = interpolate_1D(ref, rho);
      d = std::max({d, std::abs(values[0] - u), std::abs(values[1] - u)});
    }
    std::clog << "[invariant_kt_2D] Cartesian vs 1D: max |u_a - u| = " << d << '\n';
    CHECK(d < 2e-2);
  }

  // explicitly broken, U_Lambda + delta rho_2: Cartesian against polar at the Cartesian cell centres
  {
    const double delta = 0.1;
    const auto cart = run<ModelCartesian, 2>(json_c, ModelCartesian(json_c, delta), "invariant_kt_2D_cart_b");
    const auto polar = run<ModelPolar<0>, 2>(json_p, ModelPolar<0>(json_p, delta), "invariant_kt_2D_polar_b");
    double d = 0.;
    for (const auto &[x, values] : cart) {
      const double r = x[0] + x[1], s = x[1] / r;
      if (r > 0.8 * rho_max || r < 0.05 || s < 0.04 || s > 0.96) continue;
      const double v = interpolate_2D(polar, r, s, 0, 0.01, 0.0625), w = interpolate_2D(polar, r, s, 1, 0.01, 0.0625);
      d = std::max({d, std::abs(values[0] - (v - s * w)), std::abs(values[1] - (v + (1. - s) * w))});
    }
    std::clog << "[invariant_kt_2D] broken: Cartesian vs polar: max |dU_a| = " << d << '\n';
    CHECK(d < 2e-2);
  }
}

namespace
{
  const Profile &reference_1D_passive()
  {
    static const Profile p = [] {
      const auto json = make_json(r_grid, "0:1:1");
      return run<Model1DPassive, 1>(json, Model1DPassive(json), "invariant_kt_2D_1D_passive");
    }();
    return p;
  }
} // namespace

TEST_CASE("The passive potential value is the integral of the gradient field", "[2d][FV][KT][invariants][passive]")
{
  const auto &ref = reference_1D();
  const auto &pas = reference_1D_passive();
  REQUIRE(pas.size() == ref.size());

  // switch-off: the gradient field does not see the passive value. The value carries no weight in the error test, but
  // IDA's RMS norm counts its dofs, so the steps differ: agreement to the time-stepping tolerance (rel_tol 1e-9)
  double du = 0., umax = 0.;
  for (const auto &[x, values] : pas) {
    du = std::max(du, std::abs(values[0] - ref.at(x)[0]));
    umax = std::max(umax, std::abs(values[0]));
  }
  std::clog << std::setprecision(6) << "[invariant_kt_2D] passive: max |u - u_ref| = " << du << '\n';
  CHECK(du <= 1e-7 * umax);

  // U(rho) - U(rho_0) against the trapezoidal integral of u over the cell centres, away from the outer boundary
  std::vector<double> rho, u, U;
  for (const auto &[x, values] : pas) {
    rho.push_back(x[0]);
    u.push_back(values[0]);
    U.push_back(values[1]);
  }
  double worst = 0., scale = 0., integral = 0.;
  for (size_t i = 1; i < rho.size(); ++i) {
    integral += 0.5 * (u[i] + u[i - 1]) * (rho[i] - rho[i - 1]);
    if (rho[i] > 0.8 * rho_max) break;
    worst = std::max(worst, std::abs((U[i] - U[0]) - integral));
    scale = std::max(scale, std::abs(integral));
  }
  std::clog << "[invariant_kt_2D] passive: max |U - U_0 - int u| = " << worst << " (scale " << scale << ")\n";
  REQUIRE(scale > 0.);
  CHECK(worst <= 1e-3 * scale);
}

TEST_CASE("Polar passive potential value from an O(4)-symmetric start is the 1D one", "[2d][FV][KT][invariants][passive]")
{
  const auto &pas = reference_1D_passive();
  const auto json = make_json(r_grid, s_grid);
  const auto polar = run<ModelPolar<0, true>, 2>(json, ModelPolar<0, true>(json), "invariant_kt_2D_polar_passive");
  const auto plain = run<ModelPolar<0>, 2>(json, ModelPolar<0>(json), "invariant_kt_2D_polar_plain");
  double dU = 0., dv = 0., Umax = 0.;
  for (const auto &[x, values] : polar) {
    // U of the 1D run at rho = r, linear in the cell centres
    auto hi = pas.lower_bound({{x[0], 0.}});
    if (hi == pas.end()) --hi;
    if (hi == pas.begin()) ++hi;
    const auto lo = std::prev(hi);
    const double U1 =
        lo->second[1] + (x[0] - lo->first[0]) / (hi->first[0] - lo->first[0]) * (hi->second[1] - lo->second[1]);
    dU = std::max(dU, std::abs(values[2] - U1));
    Umax = std::max(Umax, std::abs(values[2]));
    dv = std::max(dv, std::abs(values[0] - plain.at(x)[0]) + std::abs(values[1] - plain.at(x)[1]));
  }
  std::clog << std::setprecision(6) << "[invariant_kt_2D] polar passive: max |U - U_1D| = " << dU << " (max |U| "
            << Umax << "), max |dv| + |dw| vs without = " << dv << '\n';
  CHECK(dU <= 1e-7 * std::max(Umax, 1.));
  CHECK(dv <= 1e-7); // as polar vs 1D above: the time-stepping tolerance
}

// ---------------------------------------------------------------------------------------------------------------------
// The optional hook explicit_breaking: the assembler's EoM search subtracts the exact J in the smoothed potential
// ---------------------------------------------------------------------------------------------------------------------

namespace
{
  /**
   * A static potential on the polar map with the breaking J = c sigma + mu2 rho_c, sigma = sqrt(2 r (1 - s)),
   * rho_c = r s (as QMIsospin), chosen such that
   *   Omega = U - J = lam/2 r^2 - lam r0 r + kappa r (1 - s) - c sigma,   kappa = c / sigma0, sigma0^2 = 2 r0 (1 - s0):
   * zero at r = 0, with its only minimum at (r0, s0), of depth lam r0^2 / 2 + c sigma0 / 2 (the model of
   * tests/discretization/eom_finding.cc, "[breaking]"). `with_value`: with the hook explicit_breaking.
   */
  template <bool with_value>
  class BrokenPolar
      : public def::GradientPotential<BrokenPolar<with_value>, typename ComponentsOf<2, false>::type,
                                      FV::PolarInvariants, "u1", "u2">,
        public def::fRG,
        public def::FVDefaultBoundaries<BrokenPolar<with_value>>,
        public def::AD<BrokenPolar<with_value>>
  {
    using Base =
        def::GradientPotential<BrokenPolar, typename ComponentsOf<2, false>::type, FV::PolarInvariants, "u1", "u2">;

  public:
    static constexpr int dim = 2;
    static constexpr bool readouts_use_potential = false;
    static constexpr double c = 2.5e-3, mu2 = 0.03, r0 = 0.003, s0 = 0.99;

    BrokenPolar(const ConfigTree &json, const double depth)
        : Base(json), def::fRG(json), sigma0(std::sqrt(2. * r0 * (1. - s0))), kappa(c / sigma0),
          lam(2. * (depth - 0.5 * c * sigma0) / (r0 * r0))
    {
    }

    /// (v, w) = (d_r U, d_s U / r) of U = Omega + J.
    template <typename Vector> void initial_condition(const Point<dim> &x, Vector &values) const
    {
      values[0] = lam * (x[0] - r0) + kappa * (1. - x[1]) + mu2 * x[1];
      values[1] = mu2 - kappa;
    }

    template <typename NT, typename Solution>
    NT potential_flux(const FV::InvariantState<dim, NT> &s, const Point<dim> & /*x*/, const Solution & /*sol*/) const
    {
      return 0. * s.U1[0];
    }

    std::array<double, dim> explicit_breaking_gradient(const Point<dim> &x) const
    {
      const double r = std::max(x[0], 0.), s = x[1];
      const double sigma = std::sqrt(2. * r * std::max(1. - s, 0.)) + 1e-14;
      return {{c * (1. - s) / sigma + mu2 * s, -c * r / sigma + mu2 * r}};
    }

    double explicit_breaking(const Point<dim> &x) const
      requires with_value
    {
      const double r = std::max(x[0], 0.), s = x[1];
      return c * std::sqrt(2. * r * std::max(1. - s, 0.)) + mu2 * r * s;
    }

    /// Records the point of the default "primary" readout (readouts_multiple is not overridden).
    template <typename DataOut, typename Solutions>
    void readouts(DataOut & /*output*/, const Point<dim> &x, const Solutions & /*sol*/) const
    {
      readout_point = x;
    }
    mutable Point<dim> readout_point{-1., -1.};

  private:
    const double sigma0, kappa, lam;
  };

  /// The EoM point the KT assembler locates (root polish "all") and the smoothed minimum: for the extractors, or
  /// with @p readout for the default "primary" readout of attach_data_output.
  template <bool with_value> std::pair<Point<2>, Point<2>> located_EoM(const double depth, const bool readout = false)
  {
    using Model = BrokenPolar<with_value>;
    using Mesh = RectangularMeshSerial<2>;
    using Discretization = FV::Discretization<typename Model::Components, Mesh, double>;
    using VectorType = typename Discretization::VectorType;
    using Reconstructor = def::TVDReconstructor<2, def::MinModLimiter, double>;
    using Assembler = FV::KurganovTadmor::Assembler<Discretization, Model, Reconstructor>;
    struct Probe : Assembler {
      using Assembler::Assembler;
      std::pair<Point<2>, Point<2>> locate(const VectorType &solution)
      {
        std::array<double, 0> extractors{};
        const dealii::Vector<double> variables;
        this->extract(extractors, solution, variables, /*search_EoM = */ true, /*set_EoM = */ true,
                      /*postprocess = */ false);
        return {this->EoM, *this->EoM_minimum_guess};
      }
      Point<2> smoothed_minimum() const { return *this->EoM_minimum_guess; }
    };

    // the grid of the QMIsospin scans around the origin: Dr = 5e-4, s graded towards s = 1
    auto json = make_json("0:0.0005:0.014", "0:0.0625:0.75,0.75:0.015625:1");
    json().as_object()["discretization"].as_object()["EoM_max_iter"] = 200;
    json().as_object()["discretization"].as_object()["EoM_abs_tol"] = 1e-12;
    json().as_object()["discretization"].as_object()["EoM_root_polish"] = "all";

    kt_regression::ensure_logger();
    Model model(json, depth);
    Mesh mesh{Config::ConfigurationMesh<2>(json)};
    Discretization discretization(mesh, json);
    Probe assembler(discretization, model, json);
    FV::FlowingVariables<Discretization> state(discretization);
    state.interpolate(model);
    discretization.get_constraints().distribute(state.spatial_data());
    if (!readout) return assembler.locate(state.spatial_data());

    auto path = OutputPath::temporary(TemporaryRetention::remove_on_destruction, "invariant_kt_2D_breaking", "output");
    OutputSession<Discretization> data_out(path, json);
    data_out.write_frame(0., [&](auto &frame) {
      assembler.attach_data_output(frame, state.spatial_data(), VectorType());
    });
    return {model.readout_point, assembler.smoothed_minimum()};
  }
} // namespace

TEST_CASE("The KT assembler subtracts a model's explicit_breaking exactly in the smoothed EoM potential",
          "[2d][FV][KT][invariants][EoM]")
{
  using Model = BrokenPolar<true>;
  for (const double depth : {1.0e-5, 2.0e-5, 6.0e-5}) {
    const auto [fitted, fitted_minimum] = located_EoM<false>(depth);
    const auto [exact, exact_minimum] = located_EoM<true>(depth);
    std::clog << std::setprecision(6) << "[invariant_kt_2D] explicit_breaking, depth " << depth
              << ": without the value smoothed min (" << fitted_minimum[0] << ", " << fitted_minimum[1] << ") -> EoM ("
              << fitted[0] << ", " << fitted[1] << "); with it (" << exact_minimum[0] << ", " << exact_minimum[1]
              << ") -> (" << exact[0] << ", " << exact[1] << ")\n";
    CAPTURE(depth);
    // without the value, a valley shallower than the bias of the fit (~2e-5) is lost to r = 0
    if (depth <= 2.0e-5)
      CHECK(fitted[0] == Catch::Approx(0.).margin(1e-12));
    else
      CHECK(std::hypot(fitted[0] - Model::r0, fitted[1] - Model::s0) < 1e-8);
    CHECK(std::abs(exact_minimum[0] - Model::r0) < 5e-4);
    CHECK(std::abs(exact_minimum[1] - Model::s0) < 0.015625);
    CHECK(std::hypot(exact[0] - Model::r0, exact[1] - Model::s0) < 1e-8);

    // the same through the output: the default "primary" readout is at the model's EoM (def::ModelEoM)
    const auto [fitted_readout, fitted_readout_minimum] = located_EoM<false>(depth, true);
    const auto [exact_readout, exact_readout_minimum] = located_EoM<true>(depth, true);
    std::clog << "[invariant_kt_2D] explicit_breaking, depth " << depth << ", primary readout: without the value ("
              << fitted_readout_minimum[0] << ", " << fitted_readout_minimum[1] << ") -> (" << fitted_readout[0] << ", "
              << fitted_readout[1] << "); with it (" << exact_readout_minimum[0] << ", " << exact_readout_minimum[1]
              << ") -> (" << exact_readout[0] << ", " << exact_readout[1] << ")\n";
    CHECK(fitted_readout == fitted);
    CHECK(fitted_readout_minimum == fitted_minimum);
    CHECK(exact_readout_minimum == exact_minimum);
    CHECK(std::hypot(exact_readout[0] - Model::r0, exact_readout[1] - Model::s0) < 1e-8);
  }
}
