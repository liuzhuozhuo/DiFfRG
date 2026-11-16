#include <catch2/catch_all.hpp>

#include <autodiff/forward/real.hpp>

#include <DiFfRG/discretization/FV/coordinates/axis_widths.hh>
#include <DiFfRG/discretization/FV/coordinates/invariant_coordinates.hh>
#include <DiFfRG/discretization/FV/coordinates/polar_invariants.hh>
#include <DiFfRG/discretization/FV/coordinates/sigma_invariants.hh>
#include <DiFfRG/model/gap_floor.hh>
#include <DiFfRG/model/gradient_potential.hh>
#include <DiFfRG/physics/regulators.hh>

#include <array>
#include <cmath>
#include <random>
#include <tuple>
#include <vector>

using namespace DiFfRG;

namespace
{
  GapFloor floor_of(const double eps, const double q_star = 1.)
  {
    GapFloor::Parameters p;
    p.eps = eps;
    p.q_star = q_star;
    return GapFloor(p);
  }

  /// The floored matrix by eigen-decomposition, for comparison.
  std::array<std::array<double, 2>, 2> floored_by_eigen(const GapFloor &fl, const std::array<std::array<double, 2>, 2> &M,
                                                        const double k2)
  {
    const double c = 0.5 * (M[0][0] + M[1][1]), h = 0.5 * (M[0][0] - M[1][1]);
    const double d = std::sqrt(h * h + M[0][1] * M[0][1]);
    const double lp = c + d, lm = c - d;
    const double fp = fl.mass(lp, k2), fm = fl.mass(lm, k2);
    // eigenvector of lp: (M01, lp - M00), or e_1 / e_2 for a diagonal matrix
    double e0 = M[0][1], e1 = lp - M[0][0];
    double n = std::hypot(e0, e1);
    if (n < 1e-300) {
      e0 = h >= 0. ? 1. : 0.;
      e1 = h >= 0. ? 0. : 1.;
      n = 1.;
    }
    e0 /= n, e1 /= n;
    // M_eff = fp e e^T + fm (1 - e e^T)
    return {{{fm + (fp - fm) * e0 * e0, (fp - fm) * e0 * e1}, {(fp - fm) * e0 * e1, fm + (fp - fm) * e1 * e1}}};
  }

  FV::AxisWidths uniform_axis(double lower, double upper, unsigned n)
  {
    return FV::AxisWidths(std::vector<double>(n, (upper - lower) / n), lower);
  }

  using Components = ComponentDescriptor<FEFunctionDescriptor<Scalar<"v">, Scalar<"w">>>;

  /// A model with only what the floor needs: the map, the floor, and the scale.
  class FloorModel : public def::GradientPotential<FloorModel, Components, FV::PolarInvariants, "v", "w">
  {
    using Base = def::GradientPotential<FloorModel, Components, FV::PolarInvariants, "v", "w">;

  public:
    FloorModel(const FV::PolarInvariants &map, const GapFloor &fl, const double k2) : Base(map, 0., fl), k2(k2) {}
    double gap_floor_k2() const { return k2; }

  private:
    double k2;
  };

  /// FloorModel with a static shift of the second invariant (a chemical potential, mu^2).
  class ShiftedModel : public def::GradientPotential<ShiftedModel, Components, FV::PolarInvariants, "v", "w">
  {
    using Base = def::GradientPotential<ShiftedModel, Components, FV::PolarInvariants, "v", "w">;

  public:
    ShiftedModel(const FV::PolarInvariants &map, const GapFloor &fl, const double k2, const double mu2)
        : Base(map, 0., fl), k2(k2), mu2(mu2)
    {
    }
    double gap_floor_k2() const { return k2; }
    std::array<double, 2> gap_floor_shift() const { return {{0., mu2}}; }

  private:
    double k2, mu2;
  };
} // namespace

TEST_CASE("GapFloor: the floored gap", "[model][gap_floor]")
{
  const double f = 0.05;
  for (const double g : {0.1, 0.11, 0.5, 3.})
    CHECK(GapFloor::gap(g, f) == g); // exactly the identity at and above 2f
  CHECK(GapFloor::gap(0., f) == Catch::Approx(f));
  // C^1 at 2f
  const double e = 1e-7;
  CHECK(GapFloor::gap(2. * f - e, f) == Catch::Approx(2. * f).margin(1e-6));
  CHECK((GapFloor::gap(2. * f, f) - GapFloor::gap(2. * f - e, f)) / e == Catch::Approx(1.).epsilon(1e-5));
  CHECK(GapFloor::gap_derivative(2. * f - 1e-12, f) == Catch::Approx(1.));
  // positive, monotone, ~ 4 f^2 / |g|
  double last = 0.;
  for (double g = -100.; g < 0.2; g += 0.01) {
    const double h = GapFloor::gap(g, f);
    CHECK(h > 0.);
    CHECK(h >= last);
    last = h;
  }
  CHECK(GapFloor::gap(-1e4, f) * 1e4 == Catch::Approx(4. * f * f).epsilon(1e-3));
}

TEST_CASE("GapFloor: masses, the off switch and q_star", "[model][gap_floor]")
{
  const double k2 = 0.3;
  const auto fl = floor_of(0.05, 1.);
  CHECK(fl.enabled());
  CHECK(fl.mass(0.5, k2) == 0.5);                              // gap 0.8 >> 2f
  // above the floor the mass is returned bit for bit (no round-off from adding and subtracting q_*)
  for (const double m2 : {0.1234567891234, -0.2 * k2, 1e-17, 3.3e5, -0.9 * k2 + 1e-9})
    CHECK(fl.mass(m2, k2) == m2);
  CHECK(fl.mass(-k2, k2) + k2 == Catch::Approx(0.05 * k2));   // gap 0 -> f
  const auto off = floor_of(0.);
  CHECK_FALSE(off.enabled());
  CHECK(off.mass(-2., k2) == -2.);
  const auto shifted = floor_of(0.05, 0.5);                // q_* = 0.5 k^2
  CHECK(shifted.mass(-0.5 * k2, k2) + 0.5 * k2 == Catch::Approx(0.05 * k2));
  CHECK_THROWS(floor_of(-0.1));
}

TEST_CASE("GapFloor: the mass matrix is floored as a matrix function", "[model][gap_floor]")
{
  const double k2 = 0.7;
  const auto fl = floor_of(0.05);
  std::mt19937 gen(5);
  std::normal_distribution<double> nrm(0., 1.);
  for (int i = 0; i < 2000; ++i) {
    const double scale = std::array<double, 4>{1e-7, 1e-2, 0.1, 1.}[i % 4];
    const double shift = std::array<double, 3>{0., 0.5, 1.}[i % 3] * k2;
    std::array<std::array<double, 2>, 2> M{{{nrm(gen) * scale - shift, 0.}, {0., nrm(gen) * scale - shift}}};
    M[0][1] = M[1][0] = nrm(gen) * scale;
    if (i % 7 == 0) M[1][1] = M[0][0], M[0][1] = M[1][0] = (i % 14 == 0 ? 0. : 1e-12);
    const auto A = fl.matrix(M, k2);
    const auto B = floored_by_eigen(fl, M, k2);
    for (int a = 0; a < 2; ++a)
      for (int b = 0; b < 2; ++b)
        CHECK(A[a][b] == Catch::Approx(B[a][b]).margin(1e-9));
  }
  // above the barrier: unchanged, exactly
  const std::array<std::array<double, 2>, 2> big{{{0.4, 0.1}, {0.1, 0.9}}};
  CHECK(fl.matrix(big, k2) == big);
  // 1x1 is the mass
  const std::array<std::array<double, 1>, 1> one{{{-0.65}}};
  CHECK(fl.matrix(one, k2)[0][0] == fl.mass(-0.65, k2));
}

TEST_CASE("GapFloor: derivatives under autodiff", "[model][gap_floor]")
{
  const double k2 = 0.5;
  const auto fl = floor_of(0.1);
  using autodiff::real;
  for (const double m2 : {-0.6, -0.5, -0.45, -0.41, -0.39, -0.2, 0.3}) {
    real x = m2;
    x[1] = 1.;
    const real y = fl.mass(x, k2);
    const double h = 1e-7;
    const double fd = (fl.mass(m2 + h, k2) - fl.mass(m2 - h, k2)) / (2. * h);
    CHECK(y[1] == Catch::Approx(fd).epsilon(1e-5));
  }
  // matrix: derivative along M01 at a near-degenerate point below the floor
  std::array<std::array<real, 2>, 2> M{{{real(-0.48), real(0.01)}, {real(0.01), real(-0.47)}}};
  M[0][1][1] = 1.;
  M[1][0][1] = 1.;
  const auto R = fl.matrix(M, k2);
  const auto at = [&](double m01) {
    std::array<std::array<double, 2>, 2> D{{{-0.48, m01}, {m01, -0.47}}};
    return fl.matrix(D, k2);
  };
  const double h = 1e-7;
  for (int a = 0; a < 2; ++a)
    for (int b = 0; b < 2; ++b)
      CHECK(R[a][b][1] == Catch::Approx((at(0.01 + h)[a][b] - at(0.01 - h)[a][b]) / (2. * h)).epsilon(1e-4));
}

TEST_CASE("GapFloor: regulator minimum", "[model][gap_floor]")
{
  CHECK(GapFloor::regulator_minimum<LitimRegulator<>>() == Catch::Approx(1.));
  CHECK(GapFloor::regulator_minimum<PolynomialExpRegulator<>>() == Catch::Approx(1.));
}

TEST_CASE("GapFloor: floored InvariantState", "[model][gap_floor]")
{
  const double k2 = 0.4;
  const auto fl = floor_of(0.05);
  FV::InvariantState<2, double> s;
  s.rho = {{1e-3, 2e-3}};
  s.U1 = {{-0.399, 0.5}};
  s.U2[0][1] = s.U2[1][0] = 3.;
  s.M = {{{-0.39, 0.01}, {0.01, 0.6}}};
  const auto F = fl.state(s, k2);
  CHECK(F.rho == s.rho);
  CHECK(F.U2[0][1] == 3.);
  CHECK(F.U1[0] == fl.mass(-0.399, k2));
  CHECK(F.U1[1] == 0.5);
  const auto M = fl.matrix(std::array<std::array<double, 2>, 2>{{{-0.39, 0.01}, {0.01, 0.6}}}, k2);
  CHECK(F.M[0][0] == M[0][0]);
  CHECK(F.M[0][1] == M[0][1]);
}

TEST_CASE("Coordinate maps: fields_from_rho_gradient inverts the Goldstone masses", "[model][gap_floor]")
{
  const std::array<double, 2> U{{0.3, -0.7}};
  {
    const FV::CartesianInvariants<2> map({uniform_axis(0., 1., 10), uniform_axis(0., 1., 10)}, 20.);
    const Point<2> x(0.2, 0.6);
    const auto st = map.values<double>(x, map.fields_from_rho_gradient(x, U));
    CHECK(st.U1[0] == Catch::Approx(U[0]));
    CHECK(st.U1[1] == Catch::Approx(U[1]));
  }
  for (const auto form : {FV::PolarForm::w, FV::PolarForm::W}) {
    FV::PolarInvariants::Parameters p;
    p.form = form;
    const FV::PolarInvariants map(uniform_axis(0., 1., 100), uniform_axis(0., 1., 32), p);
    const Point<2> x(0.405, 0.296875);
    const auto st = map.values<double>(x, map.fields_from_rho_gradient(x, U));
    CHECK(st.U1[0] == Catch::Approx(U[0]));
    CHECK(st.U1[1] == Catch::Approx(U[1]));
  }
  {
    const FV::SigmaInvariants<2> map({uniform_axis(-0.0025, 0.2475, 50), uniform_axis(-0.0025, 0.2475, 50)}, 20.);
    const Point<2> x(0.1225, 0.0725);
    const auto st = map.values<double>(x, map.fields_from_rho_gradient(x, U));
    CHECK(st.U1[0] == Catch::Approx(U[0]));
    CHECK(st.U1[1] == Catch::Approx(U[1]));
  }
}

TEST_CASE("GradientPotential: floored_state", "[model][gap_floor]")
{
  FV::PolarInvariants::Parameters p;
  const FV::PolarInvariants map(uniform_axis(0., 1., 100), uniform_axis(0., 1., 32), p);
  const double k2 = 0.2, eps = 0.05;
  const FloorModel model(map, floor_of(eps), k2);
  // only the floor, raw state untouched when off
  FV::InvariantState<2, double> st;
  st.U1 = {{-k2, 0.4}};
  st.M = {{{-k2, 0.}, {0., 0.4}}};
  CHECK(model.floored_state(st).U1[0] == Catch::Approx(eps * k2 - k2));
  const FloorModel off(map, GapFloor(), k2);
  CHECK(off.floored_state(st).U1[0] == -k2);
}

TEST_CASE("GapFloor: static mass shifts", "[model][gap_floor]")
{
  const double k2 = 0.3, mu2 = 0.17;
  const auto fl = floor_of(0.05);
  // a shifted mass is the floored shifted mass, shifted back
  for (const double m2 : {-0.5, -0.3 + mu2, -0.29 + mu2, -0.2, 0.1, 0.4})
    CHECK(fl.mass(m2, k2, mu2) == Catch::Approx(fl.mass(m2 - mu2, k2) + mu2));
  // above the shifted floor: bit for bit unchanged; zero shift: the unshifted functions
  for (const double m2 : {0.1234567891234, -0.2 * k2 + mu2, 3.3e5})
    CHECK(fl.mass(m2, k2, mu2) == m2);
  for (const double m2 : {-0.7, -0.29, -0.2, 0.4})
    CHECK(fl.mass(m2, k2, 0.) == fl.mass(m2, k2));
  // gap q_* + m2 - mu2 = 0 -> f
  CHECK(fl.mass(mu2 - k2, k2, mu2) - mu2 + k2 == Catch::Approx(0.05 * k2));
  // matrix: the floor of M - diag(delta), shifted back
  const std::array<double, 2> shift{{0., mu2}};
  std::mt19937 gen(11);
  std::normal_distribution<double> nrm(0., 0.2);
  for (int i = 0; i < 500; ++i) {
    std::array<std::array<double, 2>, 2> M{{{nrm(gen) - 0.25, 0.}, {0., nrm(gen) - 0.25 + mu2}}};
    M[0][1] = M[1][0] = nrm(gen);
    auto Ms = M;
    Ms[1][1] -= mu2;
    const auto A = fl.matrix(M, k2, shift);
    auto B = fl.matrix(Ms, k2);
    B[1][1] += mu2;
    for (int a = 0; a < 2; ++a)
      for (int b = 0; b < 2; ++b)
        CHECK(A[a][b] == Catch::Approx(B[a][b]).margin(1e-12));
    const auto Z = fl.matrix(M, k2, std::array<double, 2>{});
    const auto U = fl.matrix(M, k2);
    for (int a = 0; a < 2; ++a)
      for (int b = 0; b < 2; ++b)
        CHECK(Z[a][b] == Catch::Approx(U[a][b]).margin(1e-15));
  }
  const std::array<std::array<double, 2>, 2> big{{{0.4, 0.1}, {0.1, 0.9 + mu2}}};
  CHECK(fl.matrix(big, k2, shift) == big);
}

TEST_CASE("GradientPotential: the gap_floor_shift hook", "[model][gap_floor]")
{
  FV::PolarInvariants::Parameters p;
  const FV::PolarInvariants map(uniform_axis(0., 1., 100), uniform_axis(0., 1., 32), p);
  const double k2 = 0.2, eps = 0.05, mu2 = 0.15;
  const ShiftedModel model(map, floor_of(eps), k2, mu2);
  CHECK(model.floor_shift() == std::array<double, 2>{{0., mu2}});
  const FloorModel plain(map, floor_of(eps), k2);
  CHECK(plain.floor_shift() == std::array<double, 2>{{0., 0.}});
  // U_2 at the shifted barrier (gap q_* + U_2 - mu2 = 0) is floored; the same U_2 is far above the unshifted one
  FV::InvariantState<2, double> st;
  st.U1 = {{0.4, mu2 - k2}};
  st.M = {{{0.4, 0.}, {0., mu2 - k2}}};
  const auto F = model.floored_state(st);
  CHECK(F.U1[0] == 0.4);
  CHECK(F.U1[1] == Catch::Approx(mu2 - k2 + eps * k2));
  CHECK(F.M[1][1] == Catch::Approx(mu2 - k2 + eps * k2));
  CHECK(plain.floored_state(st).U1[1] == mu2 - k2);
}
