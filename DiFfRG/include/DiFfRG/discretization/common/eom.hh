#pragma once

// external libraries
#include <boost/signals2/connection.hpp>

#include <Eigen/Eigenvalues>
#include <Eigen/QR>

#include <deal.II/base/point.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/distributed/tria_base.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe_dgq.h>
#include <deal.II/fe/fe_interface_values.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/grid/grid_tools_geometry.h>
#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/sparse_direct.h>
#include <deal.II/lac/sparse_matrix.h>
#include <deal.II/lac/sparsity_pattern.h>
#include <deal.II/lac/vector.h>
#include <deal.II/numerics/fe_field_function.h>

#include <DiFfRG/discretization/common/batched_scatter.hh>
#include <DiFfRG/discretization/common/cell_geometry.hh>
#include <DiFfRG/discretization/common/eom_config.hh>
#include <DiFfRG/discretization/common/serial_mirror.hh>
#include <DiFfRG/discretization/data/output_timings.hh>

// standard library
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <string>
#include <deque>
#include <limits>
#include <functional>
#include <type_traits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace DiFfRG
{
  namespace internal
  {
    /// Number and wall time of potential reconstructions on this thread, for OutputSession's timing report.
    struct PotentialSolveStats {
      std::size_t solves = 0;
      double seconds = 0.;
    };

    inline PotentialSolveStats &potential_solve_stats()
    {
      static thread_local PotentialSolveStats stats;
      return stats;
    }
  } // namespace internal

  /**
   * @brief The potential \f$V_{\rm EoM}\f$ reconstructed from the model's EoM field during the EoM search (written to
   * `<run>_eom_potential.pvd` and `/eom_potential` of the HDF5 output).
   *
   * It is a continuous, piecewise quadratic (FE_Q(2)) function on a copy of the solution mesh, normalized to zero at
   * the mesh vertex closest to the origin. Element and DoFHandler are shared, so the object stays valid on its own.
   */
  template <int dim, typename NumberType> struct ReconstructedEoMPotential {
    /// Location of the minimum of the potential (before the 1D refinement onto the EoM zero).
    dealii::Point<dim> minimum;
    /// The finite element of the potential.
    std::shared_ptr<dealii::FiniteElement<dim>> finite_element;
    /// Its dofs.
    std::shared_ptr<dealii::DoFHandler<dim>> dof_handler;
    /// The coefficients.
    dealii::Vector<NumberType> values;
  };

  /// Continuous Hessian field recovered from FV / DG0 data for the masses; see raw_potential_recover_mass_hessian.
  template <int dim, typename NumberType> struct RecoveredMassHessian {
    std::unique_ptr<dealii::FiniteElement<dim>> finite_element;
    std::unique_ptr<dealii::DoFHandler<dim>> dof_handler;
    std::array<dealii::Vector<NumberType>, dim * dim> values;
    std::vector<dealii::Point<dim>> sample_centers;
    std::vector<dealii::Tensor<2, dim, NumberType>> samples;
    std::vector<std::vector<uint>> neighbors;
    std::vector<std::vector<double>> face_weights;
    std::vector<std::vector<uint>> kink_faces_by_cell;
    std::vector<dealii::Point<dim>> kink_face_centers;
    std::vector<dealii::Tensor<1, dim>> kink_face_normals;
    std::vector<double> kink_face_widths;
    std::vector<double> kink_face_strengths;
  };

  /**
   * @brief The raw potential \f$V\f$: a scalar whose gradient fits the model's raw_potential_gradient (by default the
   * EoM field without explicit-breaking terms). Reconstructed by reconstruct_raw_potential.
   *
   * \f$V\f$ is continuous and piecewise polynomial of order `/discretization/raw_potential_order` (FE_Q), with
   * \f$V = 0\f$ at the mesh vertex closest to the origin. Differences of \f$V\f$ and all its derivatives do not
   * depend on this normalization. Evaluate it with evaluate_raw_potential.
   */
  template <int dim, typename NumberType> struct ReconstructedRawPotential {
    /// The finite element of the potential.
    std::shared_ptr<dealii::FiniteElement<dim>> finite_element;
    /// Its dofs.
    std::shared_ptr<dealii::DoFHandler<dim>> dof_handler;
    /// The coefficients.
    dealii::Vector<NumberType> values;
    /// The recovered Hessian field, if `/discretization/raw_potential_recover_mass_hessian` is set; else null.
    std::unique_ptr<RecoveredMassHessian<dim, NumberType>> recovered_mass_hessian;
  };

  /// Zero-dimensional field space: no potential.
  template <typename NumberType> struct ReconstructedRawPotential<0, NumberType> {
    dealii::Vector<NumberType> values;
  };

  /**
   * @brief The raw potential at one point. Models receive `value`, `gradient` and `mass_hessian` in the solution
   * slots "potential", "potential_gradient" and "potential_hessian" of extract() and the readouts.
   */
  template <int dim, typename NumberType> struct RawPotentialEvaluation {
    /// \f$V(x)\f$.
    NumberType value{};
    /// \f$\nabla V(x)\f$.
    dealii::Tensor<1, dim, NumberType> gradient;
    /// \f$\partial_i \partial_j V(x)\f$, the exact second derivative of the reconstruction.
    dealii::Tensor<2, dim, NumberType> potential_hessian;
    /// The Hessian used for masses: potential_hessian, or the recovered field if mass-Hessian recovery is enabled.
    dealii::Tensor<2, dim, NumberType> mass_hessian;
  };

  /**
   * @brief Placeholder passed in the potential slots of extract() when the model sets `extract_uses_potential = false`.
   *
   * It has no operations, so reading a potential slot in such a model fails to compile.
   */
  struct UnusedPotential {
  };

  /** @brief Evaluating an unread potential: the same three slots, all inert. */
  struct UnusedPotentialEvaluation {
    UnusedPotential value, gradient, mass_hessian;
  };

  /// Evaluating an UnusedPotential gives an UnusedPotentialEvaluation.
  template <int dim>
  UnusedPotentialEvaluation evaluate_raw_potential(const UnusedPotential &, const dealii::Mapping<dim> &,
                                                   const dealii::Point<dim> &)
  {
    return {};
  }

  /// Zero-dimensional field space: no potential, only the trivial minimum.
  template <typename NumberType> struct ReconstructedEoMPotential<0, NumberType> {
    dealii::Point<0> minimum;
    dealii::Vector<NumberType> values;
  };

  /**
   * @brief Optional split of the EoM field \f$F = \nabla U - \nabla J\f$ into the gradient of the flowing potential
   * \f$U\f$ and an explicit breaking \f$J(x)\f$ known in closed form, for the smoothed potential of the EoM search.
   *
   * With both members set, get_EoM_point_with_potential reconstructs \f$U\f$ alone from @p gradient and subtracts
   * the exact \f$J\f$ at the support points of the potential (\f$V_{\rm EoM} = U_h - I_h J\f$, \f$I_h\f$ the nodal
   * interpolant), instead of fitting \f$\nabla V_{\rm EoM}\f$ to \f$F\f$. This matters when \f$\nabla J\f$ is
   * singular, e.g. \f$J = c\sqrt{2 r (1 - s)}\f$ on a polar map: on an FV source the fit sees \f$F\f$ only through a
   * linear model per cell, which misses the integrable \f$r^{-1/2}\f$ of \f$\partial_r J\f$ in the first cell and
   * biases the depth of every valley relative to \f$r = 0\f$ by \f$O(c\sqrt{\Delta r})\f$. The root polish is not
   * affected: it works on the EoM field itself. Empty (the default): \f$V_{\rm EoM}\f$ is fitted to \f$F\f$.
   */
  template <int dim, typename NumberType> struct EoMExplicitBreaking {
    /// `(x, u(x)) -> \f$\nabla U\f$`: the EoM field without the breaking (the model's raw_potential_gradient).
    std::function<std::array<double, dim>(const dealii::Point<dim> &, const dealii::Vector<NumberType> &)> gradient;
    /// `x -> J(x)` (the model's explicit_breaking).
    std::function<double(const dealii::Point<dim> &)> value;

    explicit operator bool() const { return gradient && value; }
  };

  /**
   * @brief Optional field for the nD root polish: `(cell, x) -> F(x)`, the EoM field at @p x from the solution on
   * @p cell. Empty: the polish uses the cell's LocalSolution.
   */
  template <int dim>
  using EoMLocalField = std::function<std::array<double, dim>(
      const typename dealii::DoFHandler<dim>::active_cell_iterator &, const dealii::Point<dim> &)>;

  /// How the root polish (`EoM_root_polish`) placed the EoM point.
  enum class EoMPolishStatus {
    /// No polish ran (EoM_root_polish off, or "1d" in more dimensions).
    none,
    /// A zero of the EoM field inside a cell.
    interior,
    /// A face where the normal component of the field jumps from negative to non-negative (a kink).
    face,
    /// A domain boundary the field points out of, with the remaining components zero (a constrained minimum).
    boundary,
    /// No acceptable root near the smoothed minimum: the smoothed minimum is kept.
    fallback
  };

  /// Name of an EoMPolishStatus, for output.
  inline const char *to_string(const EoMPolishStatus status)
  {
    switch (status) {
    case EoMPolishStatus::interior:
      return "interior";
    case EoMPolishStatus::face:
      return "face";
    case EoMPolishStatus::boundary:
      return "boundary";
    case EoMPolishStatus::fallback:
      return "fallback";
    default:
      return "none";
    }
  }

  /// Result of get_EoM_point_with_potential.
  template <int dim, typename NumberType> struct EoMResult {
    /// The EoM point.
    dealii::Point<dim> point;
    /// The reconstructed EoM potential; empty if `EoM_max_iter` is 0.
    std::optional<ReconstructedEoMPotential<dim, NumberType>> potential;
    /// The minimum of the smoothed potential, before the root polish.
    dealii::Point<dim> smoothed_minimum;
    /// How the root polish placed the point.
    EoMPolishStatus polish = EoMPolishStatus::none;
    /**
     * Smallest eigenvalue of the symmetric part of the EoM-field Jacobian at the point (the Hessian of the potential
     * whose gradient is the EoM field), from the field the polish used; NaN when no nD polish ran. Negative: the
     * point is not a minimum of that field.
     */
    double hessian_min_eigenvalue = std::numeric_limits<double>::quiet_NaN();
    /**
     * With `EoM_select` = "minimum": whether the point is an accepted candidate of the polish (status interior or
     * boundary with a positive semidefinite Jacobian, or face: an upward kink with a positive semidefinite tangential
     * Jacobian on both sides). Always true with "lowest".
     */
    bool accepted = true;
    /**
     * With `EoM_select` = "minimum": which seed the point was polished from: 0 the global minimum of the smoothed
     * potential, n > 0 the n-th other local minimum of the smoothed potential by increasing value, 100 the previous
     * accepted root (continuation, see get_EoM_point_with_potential), 200 the `EoM_fallback` = "grid" seed (also when
     * its polish falls back), -1 none accepted (the point is then the result of seed 0).
     */
    int candidate = 0;
  };

  /// EoMResult::candidate of a point polished from the previous accepted root.
  inline constexpr int continuation_candidate = 100;
  /// EoMResult::candidate of a point from the `EoM_fallback` = "grid" seed (internal::grid_minimum_seed).
  inline constexpr int grid_candidate = 200;

  namespace internal
  {
    using namespace dealii;

    template <int dim>
    dealii::Point<dim> get_origin(const dealii::DoFHandler<dim> &dof_handler,
                                  typename dealii::DoFHandler<dim>::cell_iterator &EoM_cell)
    {
      using CellIterator = typename dealii::DoFHandler<dim>::cell_iterator;

      auto l1_norm = [](const Point<dim> &p) {
        double norm = 0.;
        for (uint d = 0; d < dim; ++d)
          norm += std::abs(p[d]);
        return norm;
      };

      std::vector<Point<dim>> candidates;

      auto iterate_cell = [&](const CellIterator &cell) {
        std::array<Point<dim>, GeometryInfo<dim>::vertices_per_cell> vertices;
        for (uint i = 0; i < GeometryInfo<dim>::vertices_per_cell; ++i)
          vertices[i] = cell->vertex(i);

        auto min_it = std::min_element(vertices.begin(), vertices.end(),
                                       [&](const auto &p1, const auto &p2) { return l1_norm(p1) < l1_norm(p2); });
        candidates.push_back(*min_it);
      };

      for (const auto &cell : dof_handler.active_cell_iterators())
        iterate_cell(cell);

      auto min_it = std::min_element(candidates.begin(), candidates.end(),
                                     [&](const auto &p1, const auto &p2) { return l1_norm(p1) < l1_norm(p2); });

      Point<dim> origin = *min_it;
      EoM_cell = GridTools::find_active_cell_around_point(dof_handler, origin);

      return origin;
    }

    /// The cell with the same (level, index) in another DoFHandler on a structurally identical mesh.
    template <int dim>
    typename dealii::DoFHandler<dim>::active_cell_iterator
    matching_dof_cell(const dealii::DoFHandler<dim> &target_dof_handler,
                      const typename dealii::DoFHandler<dim>::active_cell_iterator &source_cell)
    {
      return typename dealii::DoFHandler<dim>::active_cell_iterator(
          &target_dof_handler.get_triangulation(), source_cell->level(), source_cell->index(), &target_dof_handler);
    }

    template <int dim> double l1_distance(const dealii::Point<dim> &a, const dealii::Point<dim> &b)
    {
      double distance = 0.;
      for (uint d = 0; d < dim; ++d)
        distance += std::abs(a[d] - b[d]);
      return distance;
    }

    template <int dim>
    double resolve_potential_smoothing_length(const dealii::DoFHandler<dim> &dof_handler,
                                              const double configured_length)
    {
      if (!std::isfinite(configured_length) || configured_length < -1. ||
          (configured_length < 0. && configured_length != -1.))
        throw std::invalid_argument(
            "EoM_smoothing_length must be -1 (automatic), zero, or a positive physical length.");

      if (configured_length == -1.) return 2. * minimum_face_normal_cell_width(dof_handler);
      return configured_length;
    }

    template <int dim>
    Config::EoMConfig resolve_eom_config(const dealii::DoFHandler<dim> &dof_handler, Config::EoMConfig config)
    {
      config.validate();
      config.smoothing_length = resolve_potential_smoothing_length(dof_handler, config.smoothing_length);
      return config;
    }

    template <int dim, typename NumberType>
    dealii::types::global_dof_index
    select_gauge_dof(const dealii::AffineConstraints<NumberType> &constraints, const dealii::Point<dim> &origin,
                     const std::map<dealii::types::global_dof_index, dealii::Point<dim>> &support_points)
    {
      dealii::types::global_dof_index best_dof = numbers::invalid_dof_index;
      double best_distance = std::numeric_limits<double>::max();
      for (const auto &dof_and_point : support_points) {
        const auto dof = dof_and_point.first;
        if (constraints.is_constrained(dof)) continue;

        const double distance = l1_distance(dof_and_point.second, origin);
        if (distance < best_distance) {
          best_distance = distance;
          best_dof = dof;
        }
      }

      if (best_dof == numbers::invalid_dof_index)
        throw std::runtime_error("EoM potential reconstruction could not find an unconstrained gauge DoF.");

      return best_dof;
    }

    template <int dim> std::unique_ptr<dealii::FiniteElement<dim>> make_eom_potential_fe()
    {
      return std::make_unique<FE_Q<dim>>(2);
    }

    template <int dim> std::unique_ptr<dealii::FiniteElement<dim>> make_raw_potential_fe(const uint order = 2)
    {
      return std::make_unique<FE_Q<dim>>(order);
    }

    /** @brief Which of the two potentials a reconstruction is for; they are cached separately. */
    enum class PotentialKind : uint { eom = 0, raw = 1 };
    inline constexpr uint n_potential_kinds = 2;

    template <int dim>
    std::unique_ptr<dealii::FiniteElement<dim>> make_potential_fe(const PotentialKind kind, const uint raw_order)
    {
      return kind == PotentialKind::eom ? make_eom_potential_fe<dim>() : make_raw_potential_fe<dim>(raw_order);
    }

    template <int dim, typename NumberType> struct PotentialAssemblyData;

    /**
     * @brief The mesh-dependent part of solve_potential (dofs, matrix and its factorization), kept across calls.
     *
     * The matrix depends only on the mesh, the element and the smoothing length, so a reconstruction on an unchanged
     * mesh costs one right-hand side assembly and a back-substitution. Owned by an assembler; not thread-safe.
     */
    template <int dim, typename NumberType> class PotentialSystemCache
    {
      static constexpr int face_dim = dim > 0 ? dim - 1 : 0;

    public:
      struct Entry {
        std::shared_ptr<dealii::FiniteElement<dim>> finite_element;
        std::shared_ptr<dealii::DoFHandler<dim>> dof_handler;
        dealii::AffineConstraints<NumberType> constraints;
        dealii::SparsityPattern sparsity_pattern;
        dealii::SparseMatrix<NumberType> matrix;
        dealii::SparseDirectUMFPACK factorization;
        dealii::Quadrature<dim> quadrature;
        dealii::Quadrature<face_dim> face_quadrature;
        /// Where each potential DoF sits; needed by the gauge choice and by every minimum search.
        std::map<dealii::types::global_dof_index, dealii::Point<dim>> support_points;
        /// The DoF pinned to zero (the unconstrained one closest to the origin).
        dealii::types::global_dof_index gauge_dof = dealii::numbers::invalid_dof_index;
        /// What the right-hand side assembly reuses: its cells, faces and per-thread FE scratch.
        std::unique_ptr<PotentialAssemblyData<dim, NumberType>> assembly;

        /**
         * @brief Whether this entry still describes the system that would be built now.
         *
         * `stale` is set from the triangulation's change signal, which also covers the refinement that
         * leaves the cell count untouched; the counters catch a mesh that was swapped wholesale. A
         * disconnected signal means the triangulation this entry was built for is gone -- destroying one
         * disconnects its slots -- so the address may now belong to a different mesh entirely.
         */
        bool describes(const dealii::Triangulation<dim> &tria, const dealii::DoFHandler<dim> &solution_dof_handler,
                       const double smoothing, const uint potential_fe_degree) const
        {
          return !stale && connection.connected() && triangulation == &tria && solution_dofs == &solution_dof_handler &&
                 n_active_cells == tria.n_active_cells() && n_levels == tria.n_levels() &&
                 n_vertices == tria.n_vertices() && solution_fe_degree == solution_dof_handler.get_fe().degree &&
                 smoothing_length == smoothing && finite_element != nullptr &&
                 finite_element->degree == potential_fe_degree;
        }

        void note_built_for(const dealii::Triangulation<dim> &tria, const dealii::DoFHandler<dim> &solution_dof_handler,
                            const double smoothing)
        {
          triangulation = &tria;
          solution_dofs = &solution_dof_handler;
          n_active_cells = tria.n_active_cells();
          n_levels = tria.n_levels();
          n_vertices = tria.n_vertices();
          solution_fe_degree = solution_dof_handler.get_fe().degree;
          smoothing_length = smoothing;
          connection = tria.signals.any_change.connect([this]() { stale = true; });
          stale = false;
        }

      private:
        const void *triangulation = nullptr;
        const void *solution_dofs = nullptr;
        std::size_t n_active_cells = 0;
        uint n_levels = 0;
        std::size_t n_vertices = 0;
        uint solution_fe_degree = 0;
        double smoothing_length = 0.;
        boost::signals2::scoped_connection connection;
        bool stale = true;
      };

      /**
       * @brief The entry for one kind of potential, created empty on first use.
       *
       * Held indirectly because a SparseMatrix points at its own SparsityPattern: the entries must not move
       * once a matrix has been attached to one.
       */
      Entry &entry(const PotentialKind kind)
      {
        auto &slot = entries[static_cast<uint>(kind)];
        if (!slot) slot = std::make_unique<Entry>();
        return *slot;
      }

    private:
      std::array<std::unique_ptr<Entry>, n_potential_kinds> entries;
    };

    template <int dim, typename EoMValue> dealii::Tensor<1, dim> eom_to_tensor(const EoMValue &eom)
    {
      dealii::Tensor<1, dim> out;
      for (uint d = 0; d < dim; ++d)
        out[d] = eom[d];
      return out;
    }

    template <int dim, typename NumberType> struct DG0GradientModel {
      dealii::Point<dim> center;
      dealii::Tensor<1, dim, NumberType> value;
      dealii::Tensor<2, dim, NumberType> jacobian;
    };

    template <int dim, typename VectorType, typename GradientFUN>
    std::vector<DG0GradientModel<dim, typename VectorType::value_type>>
    recover_dg0_gradient_models(const VectorType &sol, const dealii::DoFHandler<dim> &solution_dof_handler,
                                const dealii::Mapping<dim> &mapping, const GradientFUN &get_gradient)
    {
      using NumberType = typename VectorType::value_type;
      using Iterator = typename dealii::DoFHandler<dim>::active_cell_iterator;

      const uint n_cells = solution_dof_handler.get_triangulation().n_active_cells();
      std::vector<Iterator> cells(n_cells);
      std::vector<DG0GradientModel<dim, NumberType>> models(n_cells);

      dealii::QMidpoint<dim> midpoint;
      dealii::FEValues<dim> values(mapping, solution_dof_handler.get_fe(), midpoint,
                                   dealii::update_values | dealii::update_quadrature_points);
      std::vector<dealii::Vector<NumberType>> solution_values(
          1, dealii::Vector<NumberType>(solution_dof_handler.get_fe().n_components()));
      for (const auto &cell : solution_dof_handler.active_cell_iterators()) {
        const uint index = cell->active_cell_index();
        cells[index] = cell;
        values.reinit(cell);
        values.get_function_values(sol, solution_values);
        models[index].center = values.quadrature_point(0);
        models[index].value = eom_to_tensor<dim>(get_gradient(models[index].center, solution_values[0]));
      }

      const uint target_patch_size = std::min<uint>(n_cells, 2 * (dim + 1));
      for (uint cell_index = 0; cell_index < n_cells; ++cell_index) {
        std::vector<uint> patch{cell_index};
        std::vector<uint> frontier{cell_index};
        std::vector<bool> seen(n_cells, false);
        seen[cell_index] = true;

        while (patch.size() < target_patch_size && !frontier.empty()) {
          std::vector<uint> next_frontier;
          for (const uint index : frontier) {
            std::vector<Iterator> neighbors;
            dealii::GridTools::get_active_neighbors<dealii::DoFHandler<dim>>(cells[index], neighbors);
            for (const auto &neighbor : neighbors) {
              const uint neighbor_index = neighbor->active_cell_index();
              if (seen[neighbor_index]) continue;
              seen[neighbor_index] = true;
              patch.push_back(neighbor_index);
              next_frontier.push_back(neighbor_index);
            }
          }
          frontier = std::move(next_frontier);
        }

        if (patch.size() < dim + 1) continue;
        const double scale = std::max(cells[cell_index]->diameter(), std::numeric_limits<double>::epsilon());
        Eigen::MatrixXd design(patch.size(), dim + 1);
        for (uint row = 0; row < patch.size(); ++row) {
          design(row, 0) = 1.;
          for (uint d = 0; d < dim; ++d)
            design(row, d + 1) = (models[patch[row]].center[d] - models[cell_index].center[d]) / scale;
        }

        Eigen::ColPivHouseholderQR<Eigen::MatrixXd> qr(design);
        if (qr.rank() < dim + 1) continue;
        for (uint component = 0; component < dim; ++component) {
          Eigen::VectorXd samples(patch.size());
          for (uint row = 0; row < patch.size(); ++row)
            samples[row] = models[patch[row]].value[component];
          const Eigen::VectorXd coefficients = qr.solve(samples);
          for (uint d = 0; d < dim; ++d)
            models[cell_index].jacobian[component][d] = coefficients[d + 1] / scale;
        }
      }

      return models;
    }

    template <int dim, typename NumberType>
    dealii::Tensor<1, dim, NumberType> evaluate_dg0_gradient_model(const DG0GradientModel<dim, NumberType> &model,
                                                                   const dealii::Point<dim> &point)
    {
      auto value = model.value;
      for (uint component = 0; component < dim; ++component)
        for (uint d = 0; d < dim; ++d)
          value[component] += model.jacobian[component][d] * (point[d] - model.center[d]);
      return value;
    }

    template <int dim, typename NumberType>
    dealii::Tensor<2, dim, NumberType> symmetric_jacobian(const DG0GradientModel<dim, NumberType> &model)
    {
      dealii::Tensor<2, dim, NumberType> hessian;
      for (uint d = 0; d < dim; ++d)
        for (uint e = 0; e < dim; ++e)
          hessian[d][e] = 0.5 * (model.jacobian[d][e] + model.jacobian[e][d]);
      return hessian;
    }

    template <int dim> struct HessianJumpCompatibility {
      double relative_jump = 0.;
      double rank_one_confidence = 0.;
      bool is_rank_one = false;
      dealii::Tensor<1, dim> normal;
    };

    inline constexpr double minimum_rank_one_confidence = 0.5;

    /** Measure whether a Hessian jump is compatible with a C1 scalar potential across a smooth interface. */
    template <int dim, typename NumberType>
    HessianJumpCompatibility<dim> hessian_jump_compatibility(const dealii::Tensor<2, dim, NumberType> &left,
                                                             const dealii::Tensor<2, dim, NumberType> &right,
                                                             const dealii::Tensor<1, dim> &coordinate_scale)
    {
      Eigen::Matrix<double, dim, dim> jump;
      Eigen::Matrix<double, dim, dim> average;
      for (uint d = 0; d < dim; ++d)
        for (uint e = 0; e < dim; ++e) {
          jump(d, e) = coordinate_scale[d] * static_cast<double>(right[d][e] - left[d][e]) * coordinate_scale[e];
          average(d, e) =
              0.5 * coordinate_scale[d] * static_cast<double>(right[d][e] + left[d][e]) * coordinate_scale[e];
        }

      Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, dim, dim>> eigensolver(jump);
      if (eigensolver.info() != Eigen::Success) return {};

      uint leading = 0;
      double leading_value = 0.;
      double remainder_square = 0.;
      for (uint i = 0; i < dim; ++i) {
        const double value = std::abs(eigensolver.eigenvalues()[i]);
        if (value > leading_value) {
          remainder_square += leading_value * leading_value;
          leading_value = value;
          leading = i;
        } else {
          remainder_square += value * value;
        }
      }

      HessianJumpCompatibility<dim> result;
      const double epsilon = std::numeric_limits<double>::epsilon();
      result.relative_jump = jump.norm() / std::max(average.norm(), epsilon);
      result.rank_one_confidence =
          std::clamp(1. - std::sqrt(remainder_square) / std::max(leading_value, epsilon), 0., 1.);
      result.is_rank_one = leading_value > epsilon && result.rank_one_confidence >= minimum_rank_one_confidence;
      for (uint d = 0; d < dim; ++d)
        result.normal[d] = eigensolver.eigenvectors()(d, leading) / std::max(coordinate_scale[d], epsilon);
      const double normal_norm = result.normal.norm();
      if (normal_norm > 0.) result.normal /= normal_norm;
      return result;
    }

    template <int dim, typename NumberType>
    void prepare_eom_side_hessian_recovery(ReconstructedRawPotential<dim, NumberType> &potential,
                                           const std::vector<DG0GradientModel<dim, NumberType>> &models,
                                           const dealii::DoFHandler<dim> &solution_dof_handler,
                                           const double jump_threshold)
    {
      using Iterator = typename dealii::DoFHandler<dim>::active_cell_iterator;
      const uint n_cells = models.size();
      std::vector<Iterator> cells(n_cells);
      std::vector<dealii::Tensor<1, dim>> coordinate_scales(n_cells);
      auto &recovery = *potential.recovered_mass_hessian;

      recovery.sample_centers.resize(n_cells);
      recovery.samples.resize(n_cells);
      recovery.neighbors.resize(n_cells);
      recovery.face_weights.resize(n_cells);
      recovery.kink_faces_by_cell.resize(n_cells);

      for (const auto &cell : solution_dof_handler.active_cell_iterators()) {
        const uint index = cell->active_cell_index();
        cells[index] = cell;
        recovery.sample_centers[index] = models[index].center;
        recovery.samples[index] = symmetric_jacobian(models[index]);
        for (uint d = 0; d < dim; ++d) {
          double lower = std::numeric_limits<double>::max();
          double upper = -std::numeric_limits<double>::max();
          for (uint vertex = 0; vertex < cell->n_vertices(); ++vertex) {
            lower = std::min(lower, cell->vertex(vertex)[d]);
            upper = std::max(upper, cell->vertex(vertex)[d]);
          }
          coordinate_scales[index][d] = std::max(upper - lower, std::numeric_limits<double>::epsilon());
        }
      }

      for (uint index = 0; index < n_cells; ++index) {
        std::vector<Iterator> neighbors;
        dealii::GridTools::get_active_neighbors<dealii::DoFHandler<dim>>(cells[index], neighbors);
        for (const auto &neighbor : neighbors) {
          const uint neighbor_index = neighbor->active_cell_index();
          dealii::Tensor<1, dim> scale;
          for (uint d = 0; d < dim; ++d)
            scale[d] = 0.5 * (coordinate_scales[index][d] + coordinate_scales[neighbor_index][d]);
          const auto compatibility =
              hessian_jump_compatibility(recovery.samples[index], recovery.samples[neighbor_index], scale);
          const double strength =
              compatibility.is_rank_one ? compatibility.relative_jump * compatibility.rank_one_confidence : 0.;
          const double ratio = strength / std::max(jump_threshold, std::numeric_limits<double>::epsilon());
          const double face_weight = jump_threshold <= 0. ? (strength > 0. ? 0. : 1.) : 1. / (1. + std::pow(ratio, 6.));
          recovery.neighbors[index].push_back(neighbor_index);
          recovery.face_weights[index].push_back(face_weight);
          if (index < neighbor_index && face_weight < 1. - 1e-8) {
            const auto separation = recovery.sample_centers[neighbor_index] - recovery.sample_centers[index];
            const double width = separation.norm();
            if (width > 0.) {
              const uint face_index = recovery.kink_face_centers.size();
              recovery.kink_face_centers.push_back(
                  0.5 * (recovery.sample_centers[index] + recovery.sample_centers[neighbor_index]));
              recovery.kink_face_normals.push_back(compatibility.normal);
              recovery.kink_face_widths.push_back(width);
              recovery.kink_face_strengths.push_back(1. - face_weight);
              recovery.kink_faces_by_cell[index].push_back(face_index);
              recovery.kink_faces_by_cell[neighbor_index].push_back(face_index);
            }
          }
        }
      }
    }

    template <int dim> struct EoMSideHessianBlend {
      double weight = 0.;
      dealii::Tensor<1, dim> normal;
    };

    /** Smoothly localize the one-sided recovery to the detected non-analytic faces. */
    template <int dim, typename NumberType>
    EoMSideHessianBlend<dim> eom_side_hessian_blend(const ReconstructedRawPotential<dim, NumberType> &potential,
                                                    const uint root_cell, const dealii::Point<dim> &point)
    {
      EoMSideHessianBlend<dim> result;
      if (!potential.recovered_mass_hessian) return result;
      const auto &recovery = *potential.recovered_mass_hessian;
      if (root_cell >= recovery.kink_faces_by_cell.size()) return result;
      for (const uint face : recovery.kink_faces_by_cell[root_cell]) {
        const double width = recovery.kink_face_widths[face];
        const double distance = point.distance(recovery.kink_face_centers[face]);
        const double radius = 1.5 * width;
        const double weight =
            recovery.kink_face_strengths[face] * std::exp(-0.5 * distance * distance / (radius * radius));
        if (weight > result.weight) {
          result.weight = weight;
          result.normal = recovery.kink_face_normals[face];
        }
      }
      result.weight = std::clamp(result.weight, 0., 1.);
      return result;
    }

    /**
     * Recover the cellwise FV Hessians into a continuous Q1 tensor field.
     *
     * Each vertex receives the unbiased mean of all incident-cell Hessians. This removes
     * cell-face resets without introducing a preferred coordinate direction.
     */
    template <int dim, typename NumberType>
    void recover_continuous_hessian_field(ReconstructedRawPotential<dim, NumberType> &potential,
                                          const std::vector<DG0GradientModel<dim, NumberType>> &models,
                                          const dealii::DoFHandler<dim> &solution_dof_handler)
    {
      potential.recovered_mass_hessian = std::make_unique<RecoveredMassHessian<dim, NumberType>>();
      auto &recovery = *potential.recovered_mass_hessian;
      recovery.finite_element = std::make_unique<dealii::FE_Q<dim>>(1);
      recovery.dof_handler = std::make_unique<dealii::DoFHandler<dim>>(solution_dof_handler.get_triangulation());
      recovery.dof_handler->distribute_dofs(*recovery.finite_element);

      const auto n_dofs = recovery.dof_handler->n_dofs();
      std::vector<std::vector<uint>> incident_cells(n_dofs);
      std::vector<dealii::types::global_dof_index> local_dof_indices(recovery.finite_element->n_dofs_per_cell());
      for (const auto &cell : recovery.dof_handler->active_cell_iterators()) {
        cell->get_dof_indices(local_dof_indices);
        for (const auto dof : local_dof_indices)
          incident_cells[dof].push_back(cell->active_cell_index());
      }

      for (auto &values : recovery.values)
        values.reinit(n_dofs);

      for (dealii::types::global_dof_index dof = 0; dof < n_dofs; ++dof) {
        const auto &cells = incident_cells[dof];
        if (cells.empty()) continue;

        for (uint derivative_direction = 0; derivative_direction < dim; ++derivative_direction) {
          dealii::Tensor<1, dim, NumberType> mean_trace;

          for (const auto cell_index : cells) {
            const auto hessian = symmetric_jacobian(models[cell_index]);
            dealii::Tensor<1, dim, NumberType> trace;
            for (uint component = 0; component < dim; ++component)
              trace[component] = hessian[component][derivative_direction];
            mean_trace += trace;
          }
          mean_trace /= static_cast<double>(cells.size());
          for (uint component = 0; component < dim; ++component)
            recovery.values[component * dim + derivative_direction][dof] = mean_trace[component];
        }
      }

      dealii::AffineConstraints<NumberType> constraints;
      dealii::DoFTools::make_hanging_node_constraints(*recovery.dof_handler, constraints);
      constraints.close();
      for (auto &values : recovery.values)
        constraints.distribute(values);
    }

    /** Average a symmetric Hessian over the face-connected smooth component containing the evaluation point. */
    template <int dim, typename NumberType>
    std::optional<dealii::Tensor<2, dim, NumberType>>
    evaluate_eom_side_hessian(const ReconstructedRawPotential<dim, NumberType> &potential, const uint root_cell,
                              const dealii::Point<dim> &point)
    {
      if (!potential.recovered_mass_hessian) return std::nullopt;
      const auto &recovery = *potential.recovered_mass_hessian;
      if (root_cell >= recovery.neighbors.size()) return std::nullopt;

      struct ConnectedCell {
        uint index;
        uint depth;
        double connectivity;
      };
      std::vector<ConnectedCell> connected_cells{{root_cell, 0, 1.}};
      std::deque<uint> frontier{0};
      constexpr uint max_depth = 3;
      while (!frontier.empty()) {
        const uint connected_index = frontier.front();
        frontier.pop_front();
        const auto current = connected_cells[connected_index];
        if (current.depth == max_depth) continue;
        for (uint edge = 0; edge < recovery.neighbors[current.index].size(); ++edge) {
          const uint neighbor = recovery.neighbors[current.index][edge];
          const double candidate = current.connectivity * recovery.face_weights[current.index][edge];
          const auto existing = std::find_if(connected_cells.begin(), connected_cells.end(),
                                             [neighbor](const auto &cell) { return cell.index == neighbor; });
          if (existing != connected_cells.end()) {
            if (candidate <= existing->connectivity + 1e-12) continue;
            existing->depth = current.depth + 1;
            existing->connectivity = candidate;
            frontier.push_back(std::distance(connected_cells.begin(), existing));
          } else if (candidate >= 1e-6) {
            connected_cells.push_back({neighbor, current.depth + 1, candidate});
            frontier.push_back(connected_cells.size() - 1);
          }
        }
      }

      double nearest_distance = std::numeric_limits<double>::max();
      for (const uint neighbor : recovery.neighbors[root_cell])
        nearest_distance =
            std::min(nearest_distance, recovery.sample_centers[root_cell].distance(recovery.sample_centers[neighbor]));
      if (!std::isfinite(nearest_distance)) return std::nullopt;
      const double fit_radius = 1.5 * nearest_distance;
      dealii::Tensor<2, dim, NumberType> hessian;
      double weight_sum = 0.;
      for (const auto &cell : connected_cells) {
        const double distance = point.distance(recovery.sample_centers[cell.index]);
        const double spatial_weight = std::exp(-0.5 * distance * distance / (fit_radius * fit_radius));
        const double weight = cell.connectivity * spatial_weight;
        if (weight < 1e-8) continue;
        hessian += weight * recovery.samples[cell.index];
        weight_sum += weight;
      }
      if (!(weight_sum > 0.)) return std::nullopt;
      hessian /= weight_sum;
      return hessian;
    }

    template <int dim, typename NumberType> struct PotentialAssemblyScratch {
      PotentialAssemblyScratch(const dealii::Mapping<dim> &mapping, const dealii::FiniteElement<dim> &solution_fe,
                               const dealii::FiniteElement<dim> &potential_fe,
                               const dealii::Quadrature<dim> &quadrature,
                               const dealii::Quadrature<dim - 1> &face_quadrature)
          : solution_fe_values(mapping, solution_fe, quadrature, update_values | update_quadrature_points),
            potential_fe_values(mapping, potential_fe, quadrature,
                                update_gradients | update_JxW_values | update_quadrature_points),
            solution_fe_interface_values(mapping, solution_fe, face_quadrature,
                                         update_values | update_quadrature_points),
            potential_fe_interface_values(mapping, potential_fe, face_quadrature,
                                          update_values | update_gradients | update_JxW_values |
                                              update_quadrature_points | update_normal_vectors)
      {
        solution_values.resize(quadrature.size(), Vector<NumberType>(solution_fe.n_components()));
        solution_interface_values[0].resize(face_quadrature.size(), Vector<NumberType>(solution_fe.n_components()));
        solution_interface_values[1].resize(face_quadrature.size(), Vector<NumberType>(solution_fe.n_components()));
      }

      PotentialAssemblyScratch(const PotentialAssemblyScratch &scratch)
          : solution_fe_values(scratch.solution_fe_values.get_mapping(), scratch.solution_fe_values.get_fe(),
                               scratch.solution_fe_values.get_quadrature(),
                               scratch.solution_fe_values.get_update_flags()),
            potential_fe_values(scratch.potential_fe_values.get_mapping(), scratch.potential_fe_values.get_fe(),
                                scratch.potential_fe_values.get_quadrature(),
                                scratch.potential_fe_values.get_update_flags()),
            solution_fe_interface_values(scratch.solution_fe_interface_values.get_mapping(),
                                         scratch.solution_fe_interface_values.get_fe(),
                                         scratch.solution_fe_interface_values.get_quadrature(),
                                         scratch.solution_fe_interface_values.get_update_flags()),
            potential_fe_interface_values(scratch.potential_fe_interface_values.get_mapping(),
                                          scratch.potential_fe_interface_values.get_fe(),
                                          scratch.potential_fe_interface_values.get_quadrature(),
                                          scratch.potential_fe_interface_values.get_update_flags())
      {
        const uint n_components = scratch.solution_fe_values.get_fe().n_components();
        solution_values.resize(scratch.solution_fe_values.get_quadrature().size(), Vector<NumberType>(n_components));
        solution_interface_values[0].resize(scratch.solution_fe_interface_values.get_quadrature().size(),
                                            Vector<NumberType>(n_components));
        solution_interface_values[1].resize(scratch.solution_fe_interface_values.get_quadrature().size(),
                                            Vector<NumberType>(n_components));
      }

      FEValues<dim> solution_fe_values;
      FEValues<dim> potential_fe_values;
      FEInterfaceValues<dim> solution_fe_interface_values;
      FEInterfaceValues<dim> potential_fe_interface_values;
      std::vector<Vector<NumberType>> solution_values;
      std::array<std::vector<Vector<NumberType>>, 2> solution_interface_values;
    };

    /// The local system of one cell or one interior face of the potential reconstruction.
    template <typename NumberType> struct PotentialLocalSystem {
      void reinit(const uint n_dofs)
      {
        matrix.reinit(n_dofs, n_dofs);
        rhs.reinit(n_dofs);
        dof_indices.resize(n_dofs);
      }

      FullMatrix<NumberType> matrix;
      Vector<NumberType> rhs;
      std::vector<types::global_dof_index> dof_indices;
    };

    /**
     * @brief The mesh-dependent part of assemble_potential_system, kept with the cached system: the cells and
     * interior faces it visits, their local systems, and every thread's FE scratch, whose construction costs more
     * than assembling a small system.
     */
    template <int dim, typename NumberType> struct PotentialAssemblyData {
      PotentialAssemblyData(const dealii::DoFHandler<dim> &potential_dof_handler,
                            const dealii::AffineConstraints<NumberType> &constraints,
                            const dealii::Mapping<dim> &mapping, const dealii::FiniteElement<dim> &solution_fe,
                            const dealii::FiniteElement<dim> &potential_fe, const dealii::Quadrature<dim> &quadrature,
                            const dealii::Quadrature<dim - 1> &face_quadrature)
          : scratches(PotentialAssemblyScratch<dim, NumberType>(mapping, solution_fe, potential_fe, quadrature,
                                                                face_quadrature))
      {
        cells.reinit(potential_dof_handler, constraints);
        topology.reinit(cells);
        cell_systems.resize(cells.size());
        face_systems.resize(topology.faces.size());
      }

      /// The cells; their coloring goes unused, FaceTopology is built from them.
      ColoredCells<dim> cells;
      FaceTopology<dim> topology;
      tbb::enumerable_thread_specific<PotentialAssemblyScratch<dim, NumberType>> scratches;
      std::vector<PotentialLocalSystem<NumberType>> cell_systems, face_systems;
    };

    template <int dim, typename VectorType, typename EoMFUN>
    void assemble_potential_system(const VectorType &sol, const dealii::DoFHandler<dim> &solution_dof_handler,
                                   const dealii::FiniteElement<dim> &potential_fe, const dealii::Mapping<dim> &mapping,
                                   const EoMFUN &get_EoM,
                                   const dealii::AffineConstraints<typename VectorType::value_type> &constraints,
                                   PotentialAssemblyData<dim, typename VectorType::value_type> &data,
                                   dealii::SparseMatrix<typename VectorType::value_type> &matrix,
                                   dealii::Vector<typename VectorType::value_type> &rhs, const double smoothing_length,
                                   const bool assemble_matrix)
    {
      using NumberType = typename VectorType::value_type;
      using Iterator = typename dealii::DoFHandler<dim>::active_cell_iterator;
      using Scratch = PotentialAssemblyScratch<dim, NumberType>;
      using LocalSystem = PotentialLocalSystem<NumberType>;

      const bool recover_dg0_gradient = solution_dof_handler.get_fe().degree == 0;
      const auto dg0_gradient_models = recover_dg0_gradient
                                           ? recover_dg0_gradient_models(sol, solution_dof_handler, mapping, get_EoM)
                                           : std::vector<DG0GradientModel<dim, NumberType>>{};

      const auto evaluate_gradient = [&](const Iterator &cell, const dealii::Point<dim> &point,
                                         const dealii::Vector<NumberType> &values) {
        if (recover_dg0_gradient)
          return evaluate_dg0_gradient_model(dg0_gradient_models[cell->active_cell_index()], point);
        return eom_to_tensor<dim>(get_EoM(point, values));
      };

      const auto assemble_cell = [&](const Iterator &potential_cell, Scratch &scratch, LocalSystem &local) {
        const auto solution_cell = matching_dof_cell(solution_dof_handler, potential_cell);
        const uint dofs_per_cell = potential_fe.n_dofs_per_cell();

        scratch.solution_fe_values.reinit(solution_cell);
        scratch.potential_fe_values.reinit(potential_cell);
        scratch.solution_fe_values.get_function_values(sol, scratch.solution_values);

        local.reinit(dofs_per_cell);
        potential_cell->get_dof_indices(local.dof_indices);

        for (const auto q : scratch.potential_fe_values.quadrature_point_indices()) {
          const auto eom = evaluate_gradient(solution_cell, scratch.potential_fe_values.quadrature_point(q),
                                             scratch.solution_values[q]);

          for (uint i = 0; i < dofs_per_cell; ++i) {
            const auto grad_i = scratch.potential_fe_values.shape_grad(i, q);
            local.rhs(i) += scratch.potential_fe_values.JxW(q) * scalar_product(eom, grad_i);

            if (!assemble_matrix) continue;
            for (uint j = 0; j < dofs_per_cell; ++j)
              local.matrix(i, j) += scratch.potential_fe_values.JxW(q) *
                                    scalar_product(scratch.potential_fe_values.shape_grad(j, q), grad_i);
          }
        }
      };
      // Every constraint on the potential is homogeneous -- hanging nodes, plus the gauge DoF pinned to
      // zero -- so distributing the right-hand side alone needs no local matrix to carry an inhomogeneity.
      const auto insert = [&](const FullMatrix<NumberType> &local_matrix, const Vector<NumberType> &local_rhs,
                              const std::vector<types::global_dof_index> &dofs) {
        if (assemble_matrix)
          constraints.distribute_local_to_global(local_matrix, local_rhs, dofs, matrix, rhs);
        else
          constraints.distribute_local_to_global(local_rhs, dofs, rhs);
      };
      const auto assemble_face = [&](const Iterator &potential_cell, const uint face_no, const uint subface_no,
                                     const Iterator &potential_neighbor, const uint neighbor_face_no,
                                     const uint neighbor_subface_no, Scratch &scratch, LocalSystem &local) {
        const auto solution_cell = matching_dof_cell(solution_dof_handler, potential_cell);
        const auto solution_neighbor = matching_dof_cell(solution_dof_handler, potential_neighbor);

        scratch.solution_fe_interface_values.reinit(solution_cell, face_no, subface_no, solution_neighbor,
                                                    neighbor_face_no, neighbor_subface_no);
        scratch.potential_fe_interface_values.reinit(potential_cell, face_no, subface_no, potential_neighbor,
                                                     neighbor_face_no, neighbor_subface_no);

        const auto &solution_fe_interface_values = scratch.solution_fe_interface_values;
        const auto &potential_fe_interface_values = scratch.potential_fe_interface_values;

        // The potential is scalar, so the plain shape functions serve; FEValues views (operator[]) are built lazily
        // through a deal.II task the caller waits for, which deadlocks when every TBB worker does it at once.
        const uint n_interface_dofs = potential_fe_interface_values.n_current_interface_dofs();
        local.reinit(n_interface_dofs);
        local.dof_indices = potential_fe_interface_values.get_interface_dof_indices();
        const auto &solution_fe_values_s = solution_fe_interface_values.get_fe_face_values(0);
        const auto &solution_fe_values_n = solution_fe_interface_values.get_fe_face_values(1);
        const auto &q_points = potential_fe_interface_values.get_quadrature_points();

        auto &solution_values_s = scratch.solution_interface_values[0];
        auto &solution_values_n = scratch.solution_interface_values[1];
        solution_fe_values_s.get_function_values(sol, solution_values_s);
        solution_fe_values_n.get_function_values(sol, solution_values_n);

        const double h_face = std::min(solution_cell->diameter(), solution_neighbor->diameter());
        const double h_normal = std::min(face_normal_cell_width(solution_cell, face_no),
                                         face_normal_cell_width(solution_neighbor, neighbor_face_no));
        const uint degree = potential_fe.degree;
        const double tau = 10. * (degree + 1.) * (degree + 1.) / h_face;
        const double gradient_jump_weight = smoothing_length * smoothing_length / h_normal;

        for (const auto q : potential_fe_interface_values.quadrature_point_indices()) {
          const auto normal = potential_fe_interface_values.normal_vector(q);
          const auto eom_s = evaluate_gradient(solution_cell, q_points[q], solution_values_s[q]);
          const auto eom_n = evaluate_gradient(solution_neighbor, q_points[q], solution_values_n[q]);
          const auto average_eom = 0.5 * (eom_s + eom_n);
          const double rhs_flux = scalar_product(average_eom, normal);

          for (uint i = 0; i < n_interface_dofs; ++i) {
            const double jump_i = potential_fe_interface_values.jump_in_shape_values(i, q);
            const Tensor<1, dim> average_grad_i = potential_fe_interface_values.average_of_shape_gradients(i, q);
            const double normal_gradient_jump_i =
                scalar_product(potential_fe_interface_values.jump_in_shape_gradients(i, q), normal);

            local.rhs(i) += -potential_fe_interface_values.JxW(q) * rhs_flux * jump_i;

            if (!assemble_matrix) continue;
            for (uint j = 0; j < n_interface_dofs; ++j) {
              const double jump_j = potential_fe_interface_values.jump_in_shape_values(j, q);
              const Tensor<1, dim> average_grad_j = potential_fe_interface_values.average_of_shape_gradients(j, q);
              const double normal_gradient_jump_j =
                  scalar_product(potential_fe_interface_values.jump_in_shape_gradients(j, q), normal);

              local.matrix(i, j) +=
                  potential_fe_interface_values.JxW(q) *
                  (-scalar_product(average_grad_j, normal) * jump_i - scalar_product(average_grad_i, normal) * jump_j +
                   tau * jump_j * jump_i + gradient_jump_weight * normal_gradient_jump_i * normal_gradient_jump_j);
            }
          }
        }
      };

      // Driven by the POTENTIAL DoFHandler, not the solution one: solve_potential gives the potential its own
      // serial copy of the mesh, so every rank visits every cell and every face, and the traversal is the same on
      // every rank and in the serial case. The cells and the interior faces (each once, as FaceTopology lists them)
      // are assembled in parallel into their own local systems, then inserted in a fixed order.
      const auto &cells = data.cells;
      const auto &topology = data.topology;
      auto &scratches = data.scratches;
      auto &cell_systems = data.cell_systems;
      auto &face_systems = data.face_systems;
      tbb::parallel_for(tbb::blocked_range<size_t>(0, cells.size()), [&](const auto &r) {
        for (size_t k = r.begin(); k != r.end(); ++k)
          assemble_cell(cells[k], scratches.local(), cell_systems[k]);
      });
      tbb::parallel_for(tbb::blocked_range<size_t>(0, topology.faces.size()), [&](const auto &r) {
        for (size_t f = r.begin(); f != r.end(); ++f) {
          const auto &face = topology.faces[f];
          assemble_face(Iterator(face.cell[0]), face.face_no[0], face.subface_no[0], Iterator(face.cell[1]),
                        face.face_no[1], face.subface_no[1], scratches.local(), face_systems[f]);
        }
      });
      for (const auto &local : cell_systems)
        insert(local.matrix, local.rhs, local.dof_indices);
      for (const auto &local : face_systems)
        insert(local.matrix, local.rhs, local.dof_indices);
    }

    template <int dim, typename NumberType> struct PotentialMinimum {
      dealii::Point<dim> point;
      double value = std::numeric_limits<double>::max();
    };

    template <int dim> struct LocalPotentialEvaluation {
      double value = 0.;
      dealii::Tensor<1, dim> gradient;
      dealii::Tensor<2, dim> hessian;
    };

    template <int dim>
    LocalPotentialEvaluation<dim> evaluate_local_potential(const dealii::FiniteElement<dim> &potential_fe,
                                                           const std::vector<double> &local_values,
                                                           const dealii::Point<dim> &point)
    {
      LocalPotentialEvaluation<dim> evaluation;
      for (uint i = 0; i < potential_fe.n_dofs_per_cell(); ++i) {
        evaluation.value += local_values[i] * potential_fe.shape_value(i, point);
        evaluation.gradient += local_values[i] * potential_fe.shape_grad(i, point);
        evaluation.hessian += local_values[i] * potential_fe.shape_grad_grad(i, point);
      }
      return evaluation;
    }

    template <int dim>
    bool projected_newton_direction(const dealii::Tensor<2, dim> &hessian,
                                    const dealii::Tensor<1, dim> &projected_gradient,
                                    const std::array<bool, dim> &fixed, dealii::Tensor<1, dim> &direction)
    {
      std::array<uint, dim> free_indices{};
      uint n_free = 0;
      for (uint d = 0; d < dim; ++d)
        if (!fixed[d]) free_indices[n_free++] = d;

      if (n_free == 0) return false;

      Eigen::MatrixXd reduced_hessian(n_free, n_free);
      Eigen::VectorXd reduced_gradient(n_free);
      double hessian_norm = 0.;
      for (uint i = 0; i < n_free; ++i) {
        reduced_gradient[i] = projected_gradient[free_indices[i]];
        for (uint j = 0; j < n_free; ++j) {
          reduced_hessian(i, j) = hessian[free_indices[i]][free_indices[j]];
          hessian_norm = std::max(hessian_norm, std::abs(reduced_hessian(i, j)));
        }
      }
      if (!reduced_hessian.allFinite() || !reduced_gradient.allFinite()) return false;

      const double positivity_threshold = 100. * std::numeric_limits<double>::epsilon() * std::max(1., hessian_norm);
      Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(reduced_hessian);
      if (solver.info() != Eigen::Success || !solver.eigenvalues().allFinite() ||
          !(solver.eigenvalues().minCoeff() > positivity_threshold))
        return false;

      const Eigen::VectorXd reduced_direction =
          -solver.eigenvectors() *
          (solver.eigenvectors().transpose() * reduced_gradient).cwiseQuotient(solver.eigenvalues());
      if (!reduced_direction.allFinite()) return false;

      direction = {};
      for (uint i = 0; i < n_free; ++i)
        direction[free_indices[i]] = reduced_direction[i];
      return true;
    }

    template <int dim, typename NumberType>
    PotentialMinimum<dim, NumberType>
    refine_cell_minimum(const typename dealii::DoFHandler<dim>::active_cell_iterator &cell,
                        const dealii::FiniteElement<dim> &potential_fe, const dealii::Mapping<dim> &mapping,
                        const dealii::Vector<NumberType> &potential, const dealii::Quadrature<dim> &quadrature,
                        const Config::EoMConfig &config,
                        const std::optional<dealii::Point<dim>> &initial_unit_point = std::nullopt)
    {
      std::vector<dealii::types::global_dof_index> local_dof_indices(potential_fe.n_dofs_per_cell());
      cell->get_dof_indices(local_dof_indices);

      std::vector<double> local_values(potential_fe.n_dofs_per_cell());
      for (uint i = 0; i < potential_fe.n_dofs_per_cell(); ++i)
        local_values[i] = (double)potential[local_dof_indices[i]];

      dealii::Point<dim> sampled_point = quadrature.point(0);
      auto sampled_evaluation = evaluate_local_potential(potential_fe, local_values, sampled_point);
      const auto consider_seed = [&](const dealii::Point<dim> &candidate) {
        const auto candidate_evaluation = evaluate_local_potential(potential_fe, local_values, candidate);
        if (candidate_evaluation.value < sampled_evaluation.value) {
          sampled_point = candidate;
          sampled_evaluation = candidate_evaluation;
        }
      };

      for (const auto &support_point : potential_fe.get_unit_support_points())
        consider_seed(support_point);
      for (const auto &quadrature_point : quadrature.get_points())
        consider_seed(quadrature_point);

      const double gradient_tolerance = std::max(config.abs_tol, 100. * std::numeric_limits<double>::epsilon());

      const auto refine_from_seed = [&](dealii::Point<dim> point) {
        auto evaluation = evaluate_local_potential(potential_fe, local_values, point);
        for (uint iteration = 0; iteration < config.max_iter; ++iteration) {
          std::array<bool, dim> fixed{};
          dealii::Tensor<1, dim> projected_gradient;
          double projected_gradient_norm = 0.;
          for (uint d = 0; d < dim; ++d) {
            const bool fixed_at_lower = point[d] <= config.bound_tolerance && evaluation.gradient[d] > 0.;
            const bool fixed_at_upper = point[d] >= 1. - config.bound_tolerance && evaluation.gradient[d] < 0.;
            fixed[d] = fixed_at_lower || fixed_at_upper;
            projected_gradient[d] = fixed[d] ? 0. : evaluation.gradient[d];
            const double extent = std::max(cell->extent_in_direction(d), std::numeric_limits<double>::epsilon());
            projected_gradient_norm = std::max(projected_gradient_norm, std::abs(projected_gradient[d]) / extent);
          }
          if (projected_gradient_norm <= gradient_tolerance) break;

          dealii::Tensor<1, dim> direction;
          bool used_newton = projected_newton_direction<dim>(evaluation.hessian, projected_gradient, fixed, direction);
          double directional_derivative = dealii::scalar_product(evaluation.gradient, direction);
          if (!used_newton || !(directional_derivative < 0.) || !std::isfinite(directional_derivative)) {
            direction = -projected_gradient;
            directional_derivative = dealii::scalar_product(evaluation.gradient, direction);
            used_newton = false;
          }
          if (!(directional_derivative < 0.) || !std::isfinite(directional_derivative)) break;

          const auto try_step = [&](const dealii::Tensor<1, dim> &search_direction, const double search_derivative,
                                    dealii::Point<dim> &accepted_point,
                                    LocalPotentialEvaluation<dim> &accepted_evaluation) {
            double alpha = 1.;
            for (uint d = 0; d < dim; ++d) {
              if (search_direction[d] > 0.)
                alpha = std::min(alpha, (1. - point[d]) / search_direction[d]);
              else if (search_direction[d] < 0.)
                alpha = std::min(alpha, -point[d] / search_direction[d]);
            }
            if (!(alpha > 0.) || !std::isfinite(alpha)) return false;

            for (uint backtrack = 0; backtrack < config.max_backtracks; ++backtrack) {
              auto candidate = point;
              for (uint d = 0; d < dim; ++d)
                candidate[d] = std::clamp(point[d] + alpha * search_direction[d], 0., 1.);
              const auto candidate_evaluation = evaluate_local_potential(potential_fe, local_values, candidate);
              if (candidate_evaluation.value <=
                  evaluation.value + config.armijo_coefficient * alpha * search_derivative) {
                accepted_point = candidate;
                accepted_evaluation = candidate_evaluation;
                return true;
              }
              alpha *= 0.5;
            }
            return false;
          };

          dealii::Point<dim> next_point;
          LocalPotentialEvaluation<dim> next_evaluation;
          bool accepted = try_step(direction, directional_derivative, next_point, next_evaluation);
          if (!accepted && used_newton) {
            direction = -projected_gradient;
            directional_derivative = dealii::scalar_product(evaluation.gradient, direction);
            if (directional_derivative < 0.)
              accepted = try_step(direction, directional_derivative, next_point, next_evaluation);
          }
          if (!accepted || !(next_evaluation.value < evaluation.value)) break;

          point = next_point;
          evaluation = next_evaluation;
        }
        return std::pair{point, evaluation};
      };

      auto [point, evaluation] = refine_from_seed(sampled_point);
      if (initial_unit_point) {
        auto warm_start = *initial_unit_point;
        bool valid = true;
        for (uint d = 0; d < dim; ++d) {
          valid = valid && std::isfinite(warm_start[d]) && warm_start[d] >= -config.bound_tolerance &&
                  warm_start[d] <= 1. + config.bound_tolerance;
          warm_start[d] = std::clamp(warm_start[d], 0., 1.);
        }
        if (valid) {
          auto [warm_point, warm_evaluation] = refine_from_seed(warm_start);
          if (warm_evaluation.value < evaluation.value) {
            point = warm_point;
            evaluation = warm_evaluation;
          }
        }
      }

      return {.point = mapping.transform_unit_to_real_cell(cell, point), .value = evaluation.value};
    }

    template <int dim, typename NumberType>
    PotentialMinimum<dim, NumberType> find_potential_minimum(
        const dealii::DoFHandler<dim> &potential_dof_handler, const dealii::FiniteElement<dim> &potential_fe,
        const dealii::Mapping<dim> &mapping, const dealii::Vector<NumberType> &potential,
        const dealii::Quadrature<dim> &quadrature, const Config::EoMConfig &config,
        const std::optional<dealii::Point<dim>> &initial_guess = std::nullopt,
        const std::map<dealii::types::global_dof_index, dealii::Point<dim>> *cached_support_points = nullptr)
    {
      PotentialMinimum<dim, NumberType> minimum;

      const auto own_support_points = cached_support_points != nullptr
                                          ? std::map<dealii::types::global_dof_index, dealii::Point<dim>>{}
                                          : DoFTools::map_dofs_to_support_points(mapping, potential_dof_handler);
      const auto &support_points = cached_support_points != nullptr ? *cached_support_points : own_support_points;
      for (const auto &dof_and_point : support_points) {
        const auto dof = dof_and_point.first;
        if ((double)potential[dof] < minimum.value) {
          minimum.value = (double)potential[dof];
          minimum.point = dof_and_point.second;
        }
      }

      FEValues<dim> potential_fe_values(mapping, potential_fe, quadrature, update_values | update_quadrature_points);
      std::vector<NumberType> potential_values(quadrature.size());
      for (const auto &cell : potential_dof_handler.active_cell_iterators()) {
        potential_fe_values.reinit(cell);
        potential_fe_values.get_function_values(potential, potential_values);

        for (const auto q : potential_fe_values.quadrature_point_indices()) {
          if ((double)potential_values[q] < minimum.value) {
            minimum.value = (double)potential_values[q];
            minimum.point = potential_fe_values.quadrature_point(q);
          }
        }
      }

      const auto minimum_cell =
          GridTools::find_active_cell_around_point(mapping, potential_dof_handler, minimum.point).first;
      using CellIterator = typename dealii::DoFHandler<dim>::active_cell_iterator;
      struct CandidateCell {
        CellIterator cell;
        std::optional<dealii::Point<dim>> initial_unit_point;
      };
      std::vector<CandidateCell> candidate_cells;
      const auto add_candidate = [&](const CellIterator &cell,
                                     const std::optional<dealii::Point<dim>> &initial_unit_point = std::nullopt) {
        const auto candidate = std::find_if(candidate_cells.begin(), candidate_cells.end(),
                                            [&](const auto &entry) { return entry.cell == cell; });
        if (candidate == candidate_cells.end())
          candidate_cells.push_back({cell, initial_unit_point});
        else if (initial_unit_point)
          candidate->initial_unit_point = initial_unit_point;
      };
      const auto add_cell_and_neighbors = [&](const CellIterator &cell) {
        add_candidate(cell);
        std::vector<CellIterator> active_neighbors;
        GridTools::get_active_neighbors<dealii::DoFHandler<dim>>(cell, active_neighbors);
        for (const auto &neighbor : active_neighbors)
          add_candidate(neighbor);
      };

      add_cell_and_neighbors(minimum_cell);
      if (initial_guess) {
        bool finite = true;
        for (uint d = 0; d < dim; ++d)
          finite = finite && std::isfinite((*initial_guess)[d]);
        const auto bounding_box = GridTools::compute_bounding_box(potential_dof_handler.get_triangulation());
        if (finite && bounding_box.point_inside(*initial_guess)) {
          try {
            const auto initial_cell =
                GridTools::find_active_cell_around_point(mapping, potential_dof_handler, *initial_guess).first;
            if (initial_cell != potential_dof_handler.end()) {
              add_cell_and_neighbors(initial_cell);
              add_candidate(initial_cell, mapping.transform_real_to_unit_cell(initial_cell, *initial_guess));
            }
          } catch (const dealii::ExceptionBase &) {
          }
        }
      }

      for (const auto &candidate : candidate_cells) {
        const auto &cell = candidate.cell;
        const auto refined = refine_cell_minimum<dim, NumberType>(cell, potential_fe, mapping, potential, quadrature,
                                                                  config, candidate.initial_unit_point);
        if (refined.value < minimum.value) minimum = refined;
      }

      return minimum;
    }

    template <int dim, typename VectorType, typename GradientFUN>
    ReconstructedRawPotential<dim, typename VectorType::value_type>
    solve_potential(const VectorType &sol, const dealii::DoFHandler<dim> &solution_dof_handler,
                    const dealii::Mapping<dim> &mapping, const GradientFUN &get_gradient,
                    const Config::EoMConfig &config, const PotentialKind kind,
                    PotentialSystemCache<dim, typename VectorType::value_type> *cache,
                    const std::function<double(const dealii::Point<dim> &)> *subtract = nullptr)
    {
      using NumberType = typename VectorType::value_type;

      auto &solve_stats = potential_solve_stats();
      ++solve_stats.solves;
      ScopedTimer solve_timer(solve_stats.seconds);

      auto origin_cell = solution_dof_handler.begin_active();
      const auto origin = get_origin(solution_dof_handler, origin_cell);
      const double smoothing_length = resolve_potential_smoothing_length(solution_dof_handler, config.smoothing_length);

      // The potential gets its own SERIAL mesh whenever the solution lives on a partitioned one.
      //
      // Two things force this, and either alone is fatal:
      //  * distribute_dofs() on a parallel triangulation is collective (MPI_Allgather inside
      //    ParallelShared::distribute_dofs), while this call chain may run on rank 0 alone: the
      //    readouts reconstruct the raw potential only where it is written
      //    (OutputFrame::writes_raw_potential). Rank 0 would enter a collective nobody else
      //    reaches, and the run hangs with no diagnostic.
      //  * even if it did not hang, the assembly over a partitioned mesh visits only the calling
      //    rank's (owned) cells, so the potential system would be assembled with entire rows left
      //    at zero -- a singular matrix handed to UMFPACK, or silently wrong readouts.
      //
      // The mesh is replicated at this rung and the solution is a full replica, so a serial copy is
      // complete and every rank would compute the identical potential from it.
      const auto &potential_triangulation = serial_mirror(solution_dof_handler.get_triangulation());

      // Callers that pass no cache get one that lives for this call only, which is the behaviour this
      // function had throughout: build everything, factorize, solve, throw it all away.
      PotentialSystemCache<dim, NumberType> uncached;
      auto &system = (cache != nullptr ? *cache : uncached).entry(kind);

      // The eom potential is always quadratic; the raw potential's order is a config choice, so a
      // change of /discretization/raw_potential_order must invalidate the cached system.
      const uint potential_order = kind == PotentialKind::eom ? 2 : config.raw_potential_order;
      const bool rebuild =
          !system.describes(potential_triangulation, solution_dof_handler, smoothing_length, potential_order);
      if (rebuild) {
        // The old assembly data refers to the FE and DoF handler replaced below.
        system.assembly.reset();
        system.finite_element = make_potential_fe<dim>(kind, potential_order);
        system.dof_handler = std::make_shared<DoFHandler<dim>>(potential_triangulation);
        system.dof_handler->distribute_dofs(*system.finite_element);

        system.support_points = DoFTools::map_dofs_to_support_points(mapping, *system.dof_handler);

        system.constraints.clear();
        DoFTools::make_hanging_node_constraints(*system.dof_handler, system.constraints);
        system.gauge_dof = select_gauge_dof(system.constraints, origin, system.support_points);
        system.constraints.add_line(system.gauge_dof);
        system.constraints.set_inhomogeneity(system.gauge_dof, 0.);
        system.constraints.close();

        DynamicSparsityPattern dsp(system.dof_handler->n_dofs());
        DoFTools::make_flux_sparsity_pattern(*system.dof_handler, dsp, system.constraints,
                                             /*keep_constrained_dofs = */ true);
        system.matrix.clear();
        system.sparsity_pattern.copy_from(dsp);
        system.matrix.reinit(system.sparsity_pattern);

        const uint quadrature_order =
            std::max<uint>(std::max<uint>(solution_dof_handler.get_fe().degree, system.finite_element->degree) + 2, 2);
        system.quadrature = QGauss<dim>(quadrature_order);
        system.face_quadrature = QGauss<dim - 1>(quadrature_order);
        system.assembly = std::make_unique<PotentialAssemblyData<dim, NumberType>>(
            *system.dof_handler, system.constraints, mapping, solution_dof_handler.get_fe(), *system.finite_element,
            system.quadrature, system.face_quadrature);
      }

      Vector<NumberType> rhs(system.dof_handler->n_dofs());
      assemble_potential_system(sol, solution_dof_handler, *system.finite_element, mapping, get_gradient,
                                system.constraints, *system.assembly, system.matrix, rhs, smoothing_length,
                                /*assemble_matrix = */ rebuild);

      if (rebuild) {
        system.factorization.initialize(system.matrix);
        system.note_built_for(potential_triangulation, solution_dof_handler, smoothing_length);
      }

      Vector<NumberType> potential(system.dof_handler->n_dofs());
      system.factorization.vmult(potential, rhs);
      system.constraints.distribute(potential);

      if (subtract != nullptr && *subtract) {
        // V = U_h - I_h J: the exact J at every support point, keeping V = 0 at the gauge DoF. Distributing again
        // makes hanging nodes follow their parents, so V stays continuous.
        const double gauge_value = (*subtract)(system.support_points.at(system.gauge_dof));
        for (const auto &[dof, point] : system.support_points)
          potential[dof] -= (*subtract)(point) - gauge_value;
        system.constraints.distribute(potential);
      }

      return {
          .finite_element = system.finite_element, .dof_handler = system.dof_handler, .values = std::move(potential)};
    }

    template <int dim, typename VectorType, typename EoMFUN>
    ReconstructedEoMPotential<dim, typename VectorType::value_type>
    reconstruct_potential(typename dealii::DoFHandler<dim>::cell_iterator &EoM_cell, const VectorType &sol,
                          const dealii::DoFHandler<dim> &solution_dof_handler, const dealii::Mapping<dim> &mapping,
                          const EoMFUN &get_EoM, const Config::EoMConfig &config,
                          const std::optional<dealii::Point<dim>> &initial_guess = std::nullopt,
                          PotentialSystemCache<dim, typename VectorType::value_type> *cache = nullptr,
                          const EoMExplicitBreaking<dim, typename VectorType::value_type> &breaking = {})
    {
      // With an explicit breaking J given in closed form: U alone from its gradient, minus the exact J at the support
      // points. The minimum search, the seeds of EoM_select = "minimum" and the output all read these nodal values.
      auto potential =
          breaking ? solve_potential(sol, solution_dof_handler, mapping, breaking.gradient, config, PotentialKind::eom,
                                     cache, &breaking.value)
                   : solve_potential(sol, solution_dof_handler, mapping, get_EoM, config, PotentialKind::eom, cache);

      // The minimum search wants the same quadrature the system was assembled with, and the same support
      // points the gauge choice used. Both come from the cache when there is one: deal.II builds Gauss
      // points by Newton iteration in long double, and the support point map is one node per DoF.
      const uint quadrature_order =
          std::max<uint>(std::max<uint>(solution_dof_handler.get_fe().degree, potential.finite_element->degree) + 2, 2);
      const std::optional<QGauss<dim>> own_quadrature =
          cache != nullptr ? std::nullopt : std::optional<QGauss<dim>>(quadrature_order);
      const auto *system = cache != nullptr ? &cache->entry(PotentialKind::eom) : nullptr;

      const auto minimum =
          find_potential_minimum(*potential.dof_handler, *potential.finite_element, mapping, potential.values,
                                 system != nullptr ? system->quadrature : *own_quadrature, config, initial_guess,
                                 system != nullptr ? &system->support_points : nullptr);
      EoM_cell = GridTools::find_active_cell_around_point(solution_dof_handler, minimum.point);
      return {.minimum = minimum.point,
              .finite_element = std::move(potential.finite_element),
              .dof_handler = std::move(potential.dof_handler),
              .values = std::move(potential.values)};
    }

    /**
     * @brief The solution on one cell, as a function of the point: the FE solution itself, or for a DG0 source its
     * least-squares linear reconstruction from the centres of the cell and its neighbours, out to at most two layers
     * and until there are 2 (dim + 1) of them (the patch of recover_dg0_gradient_models on a regular mesh).
     */
    template <int dim, typename VectorType> class LocalSolution
    {
    public:
      using NumberType = typename VectorType::value_type;
      using Iterator = typename dealii::DoFHandler<dim>::active_cell_iterator;

      LocalSolution(const VectorType &sol, const dealii::DoFHandler<dim> &dof_handler,
                    const dealii::Mapping<dim> &mapping, const Iterator &cell)
          : n_components(dof_handler.get_fe().n_components()), centre_values(n_components),
            slopes(n_components), fe_function(dof_handler, sol, mapping)
      {
        if (dof_handler.get_fe().degree != 0) {
          fe_function.set_active_cell(cell);
          dg0 = false;
          return;
        }
        dg0 = true;

        std::vector<Iterator> patch{cell};
        for (uint layer = 0; layer < 2 && patch.size() < 2 * (dim + 1); ++layer) {
          const std::vector<Iterator> frontier = patch;
          for (const auto &member : frontier) {
            std::vector<Iterator> neighbors;
            dealii::GridTools::get_active_neighbors<dealii::DoFHandler<dim>>(member, neighbors);
            for (const auto &neighbor : neighbors)
              if (std::find(patch.begin(), patch.end(), neighbor) == patch.end()) patch.push_back(neighbor);
          }
        }

        dealii::QMidpoint<dim> midpoint;
        dealii::FEValues<dim> fe_values(mapping, dof_handler.get_fe(), midpoint,
                                        dealii::update_values | dealii::update_quadrature_points);
        std::vector<dealii::Vector<NumberType>> point_values(1, dealii::Vector<NumberType>(n_components));
        std::vector<dealii::Point<dim>> centres;
        std::vector<dealii::Vector<NumberType>> values;
        for (const auto &member : patch) {
          fe_values.reinit(member);
          fe_values.get_function_values(sol, point_values);
          centres.push_back(fe_values.quadrature_point(0));
          values.push_back(point_values[0]);
        }
        centre = centres[0];
        centre_values = values[0];
        if (patch.size() < dim + 1) return;

        const double scale = std::max(cell->diameter(), std::numeric_limits<double>::epsilon());
        Eigen::MatrixXd design(patch.size(), dim + 1);
        for (uint row = 0; row < patch.size(); ++row) {
          design(row, 0) = 1.;
          for (uint d = 0; d < dim; ++d)
            design(row, d + 1) = (centres[row][d] - centre[d]) / scale;
        }
        Eigen::ColPivHouseholderQR<Eigen::MatrixXd> qr(design);
        if (qr.rank() < dim + 1) return;
        for (uint c = 0; c < n_components; ++c) {
          Eigen::VectorXd samples(patch.size());
          for (uint row = 0; row < patch.size(); ++row)
            samples[row] = (double)values[row][c];
          const Eigen::VectorXd coefficients = qr.solve(samples);
          // The fit's own intercept, not the centre value: a least-squares line through the patch.
          centre_values[c] = coefficients[0];
          for (uint d = 0; d < dim; ++d)
            slopes[c][d] = coefficients[d + 1] / scale;
        }
      }

      dealii::Vector<NumberType> operator()(const dealii::Point<dim> &point) const
      {
        dealii::Vector<NumberType> out(n_components);
        if (!dg0) {
          fe_function.vector_value(point, out);
          return out;
        }
        for (uint c = 0; c < n_components; ++c) {
          out[c] = centre_values[c];
          for (uint d = 0; d < dim; ++d)
            out[c] += slopes[c][d] * (point[d] - centre[d]);
        }
        return out;
      }

    private:
      uint n_components;
      bool dg0 = false;
      dealii::Point<dim> centre;
      dealii::Vector<NumberType> centre_values;
      std::vector<dealii::Tensor<1, dim>> slopes;
      mutable dealii::Functions::FEFieldFunction<dim, VectorType> fe_function;
    };

    /**
     * @brief In one field dimension, move @p guess onto the zero of the EoM field F with the lowest potential.
     *
     * F is evaluated directly on the cell holding @p guess and its neighbours. Candidates are the upward zeros of F
     * (by bisection inside a cell, or at a face where F changes sign) and domain boundaries F points away from. The
     * candidate with the lowest \f$\int_{\rm guess}^x F\f$ is returned; @p guess if there is none. Identity for
     * dim > 1.
     */
    template <int dim, typename VectorType, typename EoMFUN>
    dealii::Point<dim> polish_EoM_root(const dealii::Point<dim> &guess, const VectorType &sol,
                                       const dealii::DoFHandler<dim> &dof_handler, const dealii::Mapping<dim> &mapping,
                                       const EoMFUN &get_EoM)
    {
      if constexpr (dim != 1)
        return guess;
      else {
        using Iterator = typename dealii::DoFHandler<dim>::active_cell_iterator;
        const Iterator cell = dealii::GridTools::find_active_cell_around_point(mapping, dof_handler, guess).first;
        if (cell == dof_handler.end()) return guess;

        std::vector<Iterator> cells;
        dealii::GridTools::get_active_neighbors<dealii::DoFHandler<dim>>(cell, cells); // clears its output
        cells.push_back(cell);
        std::sort(cells.begin(), cells.end(),
                  [](const Iterator &a, const Iterator &b) { return a->center()[0] < b->center()[0]; });

        // Per cell: its interval and the solution on it.
        std::vector<std::pair<double, double>> intervals;
        std::deque<LocalSolution<dim, VectorType>> solutions; // constructed in place, LocalSolution does not move
        for (const auto &c : cells) {
          intervals.emplace_back(std::min(c->vertex(0)[0], c->vertex(1)[0]), std::max(c->vertex(0)[0], c->vertex(1)[0]));
          solutions.emplace_back(sol, dof_handler, mapping, c);
        }
        const auto F = [&](const size_t i, const double x) {
          const dealii::Point<dim> p(x);
          return (double)get_EoM(p, solutions[i](p))[0];
        };
        // V(x) - V(guess) = int_guess^x F, by Gauss quadrature on each cell.
        const dealii::QGauss<1> gauss(8);
        const auto potential_difference = [&](const double x) {
          const double lo = std::min(x, guess[0]), hi = std::max(x, guess[0]);
          double integral = 0.;
          for (size_t i = 0; i < cells.size(); ++i) {
            const double a = std::max(lo, intervals[i].first), b = std::min(hi, intervals[i].second);
            if (b <= a) continue;
            for (uint q = 0; q < gauss.size(); ++q)
              integral += gauss.weight(q) * (b - a) * F(i, a + (b - a) * gauss.point(q)[0]);
          }
          return x >= guess[0] ? integral : -integral;
        };

        std::optional<double> best;
        double best_V = std::numeric_limits<double>::infinity();
        const auto consider = [&](const double x) {
          const double V = potential_difference(x);
          if (!best || V < best_V) best = x, best_V = V;
        };

        for (size_t i = 0; i < cells.size(); ++i) {
          auto [a, b] = intervals[i];
          const double Fa = F(i, a), Fb = F(i, b);
          if (i == 0 && cells[i]->at_boundary(0) && Fa >= 0.) consider(a);
          if (i + 1 == cells.size() && cells[i]->at_boundary(1) && Fb <= 0.) consider(b);
          if (i > 0 && intervals[i - 1].second == a && F(i - 1, a) < 0. && Fa >= 0.) consider(a);
          if (Fa < 0. && Fb >= 0.) {
            for (uint it = 0; it < 200 && b - a > 4. * std::numeric_limits<double>::epsilon() * std::abs(b); ++it) {
              const double m = 0.5 * (a + b);
              const double Fm = F(i, m);
              if (!std::isfinite(Fm)) break;
              (Fm < 0. ? a : b) = m;
            }
            consider(0.5 * (a + b));
          }
        }
        return best ? dealii::Point<dim>(*best) : guess;
      }
    }

    /// Result of polish_EoM_root_nd.
    template <int dim> struct PolishResult {
      dealii::Point<dim> point;
      EoMPolishStatus status = EoMPolishStatus::fallback;
      double hessian_min_eigenvalue = std::numeric_limits<double>::quiet_NaN();
      /// The potential at the point relative to the guess (line integral of F); 0 for a fallback.
      double V = 0.;
      /// The cell whose reconstruction the point belongs to: its own cell for interior and boundary roots, the upper
      /// cell (F_d >= 0) for a face root, invalid (default) for a fallback. A face root lies on two cells, and a
      /// point lookup picks either; the readouts and extractors must see the side where F_d >= 0, since the lower side
      /// has F_d < 0 by construction (e.g. a negative Goldstone curvature U_c - mu^2 at a condensed minimum).
      typename dealii::DoFHandler<dim>::active_cell_iterator cell{};
    };

    /**
     * @brief In any field dimension, move @p guess (the minimum of the smoothed potential) onto an exact root of the
     * EoM field F, with the lowest potential among the candidates; see get_EoM_point_with_potential, step 4.
     *
     * @p field `(cell, x) -> std::array<double, dim>` is F at @p x evaluated from the solution on @p cell (the cell's
     * own reconstruction: F may jump across faces). The candidates lie in the cell of @p guess and its neighbours
     * out to two layers:
     * - interior: F = 0 inside a cell, by a damped Newton iteration with a finite-difference Jacobian;
     * - boundary: on a domain face x_d = const of a cell (or an edge/corner), the remaining components zero and
     *   F_d pointing out of the domain (F_d >= 0 at a lower, <= 0 at an upper face): a constrained minimum;
     * - face: on an interior face with normal d between two patch cells, F_d jumping from < 0 (lower cell) to >= 0
     *   (upper cell), the tangential components of the mean of both sides zero, or held at a domain-boundary face both
     *   cells share and pointing out of the domain on both sides: the minimum at a kink (also where it ends on the
     *   boundary).
     * Interior and boundary candidates must have a positive semidefinite symmetric Jacobian of their free components, face
     * candidates on both sides in the tangential components (up to -1e-8 times the largest entry of the matrix).
     * The potential of a candidate relative to @p guess is the line integral of F along the segment from @p guess.
     * With no candidate, @p guess is returned with status `fallback`.
     */
    template <int dim, typename LocalField>
    PolishResult<dim> polish_EoM_root_nd(const dealii::Point<dim> &guess, const dealii::DoFHandler<dim> &dof_handler,
                                         const dealii::Mapping<dim> &mapping, const LocalField &field,
                                         const double abs_tol)
    {
      using Iterator = typename dealii::DoFHandler<dim>::active_cell_iterator;
      using Vec = std::array<double, dim>;
      PolishResult<dim> result{guess, EoMPolishStatus::fallback, std::numeric_limits<double>::quiet_NaN()};

      const auto found = dealii::GridTools::find_active_cell_around_point(mapping, dof_handler, guess);
      const Iterator start = found.first;
      if (start == dof_handler.end()) return result;

      // The patch: the cell of the guess and its neighbours, two layers.
      std::vector<Iterator> patch{start};
      for (uint layer = 0; layer < 2; ++layer) {
        const std::vector<Iterator> frontier = patch;
        for (const auto &member : frontier) {
          std::vector<Iterator> neighbors;
          dealii::GridTools::get_active_neighbors<dealii::DoFHandler<dim>>(member, neighbors);
          for (const auto &n : neighbors)
            if (std::find(patch.begin(), patch.end(), n) == patch.end()) patch.push_back(n);
        }
      }

      struct Box {
        Vec lo, hi;
      };
      std::vector<Box> boxes;
      for (const auto &c : patch) {
        Box b;
        for (int d = 0; d < dim; ++d) {
          b.lo[d] = std::numeric_limits<double>::infinity();
          b.hi[d] = -std::numeric_limits<double>::infinity();
        }
        for (const auto v : c->vertex_indices())
          for (int d = 0; d < dim; ++d) {
            b.lo[d] = std::min(b.lo[d], c->vertex(v)[d]);
            b.hi[d] = std::max(b.hi[d], c->vertex(v)[d]);
          }
        boxes.push_back(b);
      }
      const auto to_point = [](const Vec &v) {
        dealii::Point<dim> p;
        for (int d = 0; d < dim; ++d)
          p[d] = v[d];
        return p;
      };
      const auto F = [&](const size_t i, const Vec &x) { return field(patch[i], to_point(x)); };

      // The scale of F on the patch, for relative tolerances.
      double F_scale = 0.;
      for (size_t i = 0; i < patch.size(); ++i) {
        Vec c;
        for (int d = 0; d < dim; ++d)
          c[d] = 0.5 * (boxes[i].lo[d] + boxes[i].hi[d]);
        for (const double f : F(i, c))
          if (std::isfinite(f)) F_scale = std::max(F_scale, std::abs(f));
      }
      const double tol = std::max(abs_tol, 1e-10 * F_scale);

      // DIFFRG_EOM_DEBUG set: when no candidate is accepted, print why each one was rejected (stderr).
      static const bool debug = std::getenv("DIFFRG_EOM_DEBUG") != nullptr;
      std::ostringstream log;
      const auto vec_str = [](const Vec &v) {
        std::ostringstream o;
        o << "(";
        for (int d = 0; d < dim; ++d)
          o << (d ? ", " : "") << v[d];
        o << ")";
        return o.str();
      };
      double last_residual = 0.;

      // The field a candidate solve uses: one cell, or the mean of two (a face).
      struct Source {
        size_t a, b;
      };
      const auto F_of = [&](const Source &src, const Vec &x) {
        auto f = F(src.a, x);
        if (src.b != src.a) {
          const auto g = F(src.b, x);
          for (int d = 0; d < dim; ++d)
            f[d] = 0.5 * (f[d] + g[d]);
        }
        return f;
      };

      // Finite-difference Jacobian dF_i/dx_j, one-sided into the box.
      const auto jacobian = [&](const Source &src, const Vec &x, const Box &box) {
        Eigen::Matrix<double, dim, dim> J;
        const auto f0 = F_of(src, x);
        for (int j = 0; j < dim; ++j) {
          const double width = box.hi[j] - box.lo[j];
          double h = 1e-6 * (width > 0. ? width : 1.);
          if (x[j] + h > box.hi[j]) h = -h;
          Vec xp = x;
          xp[j] += h;
          const auto f1 = F_of(src, xp);
          for (int i = 0; i < dim; ++i)
            J(i, j) = (f1[i] - f0[i]) / h;
        }
        return J;
      };

      // Newton on the free components of F = 0 inside @p box, coordinates with fixed[d] held at x[d].
      const auto solve = [&](const Source &src, const Box &box, const std::array<bool, dim> &fixed, Vec x,
                             Vec &out) -> bool {
        std::vector<int> freeidx;
        for (int d = 0; d < dim; ++d)
          if (!fixed[d]) freeidx.push_back(d);
        const auto residual_norm = [&](const Vec &y) {
          const auto f = F_of(src, y);
          double r = 0.;
          for (const int d : freeidx)
            r = std::max(r, std::abs(f[d]));
          return std::isfinite(r) ? r : std::numeric_limits<double>::infinity();
        };
        double r = residual_norm(x);
        for (uint it = 0; it < 60 && r > tol; ++it) {
          if (freeidx.empty()) break;
          const auto J = jacobian(src, x, box);
          const auto f = F_of(src, x);
          const int n = freeidx.size();
          Eigen::MatrixXd A(n, n);
          Eigen::VectorXd rhs(n);
          for (int i = 0; i < n; ++i) {
            rhs[i] = -f[freeidx[i]];
            for (int j = 0; j < n; ++j)
              A(i, j) = J(freeidx[i], freeidx[j]);
          }
          const Eigen::VectorXd step = A.colPivHouseholderQr().solve(rhs);
          if (!step.allFinite()) return false;
          double alpha = 1.;
          bool improved = false;
          for (uint bt = 0; bt < 30; ++bt, alpha *= 0.5) {
            Vec y = x;
            for (int i = 0; i < n; ++i) {
              const int d = freeidx[i];
              y[d] = std::clamp(x[d] + alpha * step[i], box.lo[d], box.hi[d]);
            }
            const double ry = residual_norm(y);
            if (ry < r) {
              x = y, r = ry, improved = true;
              break;
            }
          }
          if (!improved) {
            last_residual = r, out = x;
            return false;
          }
        }
        last_residual = r, out = x;
        if (!(r <= tol)) return false;
        return true;
      };

      // Smallest eigenvalue of the symmetric part of the Jacobian (all components, and the free ones), and the scale of
      // the semidefiniteness test: the largest entry of the free block, plus a floor for the finite-difference noise.
      constexpr double eig_tol_ref = 1e-8;
      struct Eigenvalues {
        double all, sub, scale;
      };
      const auto min_eigenvalues = [&](const Source &src, const Vec &x, const Box &box,
                                       const std::array<bool, dim> &fixed) {
        const auto J = jacobian(src, x, box);
        const Eigen::Matrix<double, dim, dim> S = 0.5 * (J + J.transpose());
        const double scale_all = S.cwiseAbs().maxCoeff();
        const double all = Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, dim, dim>>(S).eigenvalues().minCoeff();
        std::vector<int> freeidx;
        for (int d = 0; d < dim; ++d)
          if (!fixed[d]) freeidx.push_back(d);
        double sub = std::numeric_limits<double>::infinity(), scale = 0.;
        if (!freeidx.empty()) {
          Eigen::MatrixXd Sf(freeidx.size(), freeidx.size());
          for (size_t i = 0; i < freeidx.size(); ++i)
            for (size_t j = 0; j < freeidx.size(); ++j)
              Sf(i, j) = S(freeidx[i], freeidx[j]);
          sub = Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>(Sf).eigenvalues().minCoeff();
          scale = Sf.cwiseAbs().maxCoeff();
        }
        (void)scale_all;
        // the finite-difference noise of J: ~1e-16 |F| / h with h = 1e-6 of the cell width
        double width = std::numeric_limits<double>::infinity();
        for (int d = 0; d < dim; ++d)
          if (!fixed[d] && box.hi[d] > box.lo[d]) width = std::min(width, box.hi[d] - box.lo[d]);
        const double noise = std::isfinite(width) ? 1e-9 * F_scale / width : 0.;
        return Eigenvalues{all, sub, scale + noise / eig_tol_ref};
      };
      // Positive semidefinite up to round-off: eigenvalue >= -eig_tol * scale; +inf (no free component) passes, NaN not.
      const double eig_tol = eig_tol_ref;
      const auto psd = [&](const double eig, const double scale) {
        if (std::isnan(eig)) return false;
        return eig >= -eig_tol * std::max(scale, 1e-300);
      };

      // Potential relative to the guess: the line integral of F from the guess, 8 x 4 Gauss points.
      const auto cell_of = [&](const Vec &x) -> long {
        for (size_t i = 0; i < patch.size(); ++i) {
          bool inside = true;
          for (int d = 0; d < dim; ++d)
            inside = inside && x[d] >= boxes[i].lo[d] && x[d] <= boxes[i].hi[d];
          if (inside) return i;
        }
        return -1;
      };
      Vec g;
      for (int d = 0; d < dim; ++d)
        g[d] = guess[d];
      const auto potential = [&](const Vec &x) {
        const dealii::QGauss<1> gauss(4);
        constexpr uint pieces = 8;
        double V = 0.;
        for (uint piece = 0; piece < pieces; ++piece)
          for (uint q = 0; q < gauss.size(); ++q) {
            const double tau = (piece + gauss.point(q)[0]) / pieces;
            Vec y;
            for (int d = 0; d < dim; ++d)
              y[d] = g[d] + tau * (x[d] - g[d]);
            const long i = cell_of(y);
            if (i < 0) return std::numeric_limits<double>::infinity(); // left the patch: not comparable
            const auto f = F(i, y);
            double dot = 0.;
            for (int d = 0; d < dim; ++d)
              dot += f[d] * (x[d] - g[d]);
            V += gauss.weight(q) / pieces * dot;
          }
        return V;
      };

      struct Candidate {
        Vec x;
        EoMPolishStatus status;
        double V, eig;
        size_t cell; // index into patch
      };
      std::vector<Candidate> candidates;
      const auto start_point = [&](const Box &box) {
        Vec x;
        for (int d = 0; d < dim; ++d)
          x[d] = std::clamp(g[d], box.lo[d], box.hi[d]);
        return x;
      };
      for (size_t i = 0; i < patch.size(); ++i) {
        const auto &cell = patch[i];
        const Box &box = boxes[i];
        const Source src{i, i};
        // Every combination of coordinates held at a domain-boundary face of this cell: 3^dim choices
        // (free, lower, upper), the all-free one being the interior candidate.
        uint combos = 1;
        for (int d = 0; d < dim; ++d)
          combos *= 3;
        for (uint code = 0; code < combos; ++code) {
          std::array<bool, dim> fixed{};
          std::array<int, dim> side{}; // -1 lower, +1 upper
          Vec x = start_point(box);
          bool valid = true;
          uint c = code;
          for (int d = 0; d < dim; ++d, c /= 3) {
            const uint choice = c % 3;
            if (choice == 0) continue;
            const unsigned int face = 2 * d + (choice == 2 ? 1 : 0);
            if (!cell->at_boundary(face)) {
              valid = false;
              break;
            }
            fixed[d] = true;
            side[d] = choice == 2 ? 1 : -1;
            x[d] = choice == 2 ? box.hi[d] : box.lo[d];
          }
          if (!valid) continue;
          Vec root{};
          if (!solve(src, box, fixed, x, root)) {
            if (debug)
              log << "  cell " << i << " lo " << vec_str(box.lo) << " code " << code << ": no root, |F_free| "
                  << last_residual << " > tol " << tol << " at " << vec_str(root) << " F " << vec_str(F_of(src, root))
                  << "\n";
            continue;
          }
          const auto f = F_of(src, root);
          bool kkt = true;
          for (int d = 0; d < dim; ++d)
            if (fixed[d]) kkt = kkt && (side[d] < 0 ? f[d] >= -tol : f[d] <= tol);
          if (!kkt) {
            if (debug)
              log << "  cell " << i << " lo " << vec_str(box.lo) << " code " << code << ": root " << vec_str(root)
                  << " fails KKT, F " << vec_str(f) << "\n";
            continue;
          }
          const auto eig = min_eigenvalues(src, root, box, fixed);
          if (!psd(eig.sub, eig.scale)) {
            if (debug)
              log << "  cell " << i << " lo " << vec_str(box.lo) << " code " << code << ": root " << vec_str(root)
                  << " not PSD, eig " << eig.sub << " scale " << eig.scale << "\n";
            continue;
          }
          candidates.push_back({root, code == 0 ? EoMPolishStatus::interior : EoMPolishStatus::boundary, potential(root),
                                eig.all, i});
        }
        // Face candidates: the upper face in each direction, shared with a patch cell.
        for (int d = 0; d < dim; ++d) {
          const unsigned int face = 2 * d + 1;
          if (cell->at_boundary(face) || !cell->neighbor(face)->is_active()) continue;
          const Iterator upper(cell->neighbor(face));
          const auto it = std::find(patch.begin(), patch.end(), upper);
          if (it == patch.end()) continue;
          const size_t j = it - patch.begin();
          // the face: cell box with x_d at the upper bound, intersected with the neighbour's
          Box fbox = box;
          for (int e = 0; e < dim; ++e) {
            fbox.lo[e] = std::max(box.lo[e], boxes[j].lo[e]);
            fbox.hi[e] = std::min(box.hi[e], boxes[j].hi[e]);
          }
          fbox.lo[d] = fbox.hi[d] = box.hi[d];
          // The tangential directions free, or held at a domain-boundary face both cells share (a kink that ends on
          // the domain boundary, e.g. a radial face root at rho_c = 0): 3^(dim-1) choices, as for the cell candidates.
          uint combos = 1;
          for (int e = 0; e < dim; ++e)
            if (e != d) combos *= 3;
          for (uint code = 0; code < combos; ++code) {
            std::array<bool, dim> fixed{};
            std::array<int, dim> side{};
            fixed[d] = true;
            Vec x = start_point(fbox);
            x[d] = box.hi[d];
            bool valid = true;
            uint c = code;
            for (int e = 0; e < dim; ++e) {
              if (e == d) continue;
              const uint choice = c % 3;
              c /= 3;
              if (choice == 0) continue;
              const unsigned int bface = 2 * e + (choice == 2 ? 1 : 0);
              if (!cell->at_boundary(bface) || !upper->at_boundary(bface)) {
                valid = false;
                break;
              }
              fixed[e] = true;
              side[e] = choice == 2 ? 1 : -1;
              x[e] = choice == 2 ? fbox.hi[e] : fbox.lo[e];
            }
            if (!valid) continue;
            Vec root{};
            if (!solve(Source{i, j}, fbox, fixed, x, root)) {
              if (debug)
                log << "  face " << i << "|" << j << " dir " << d << " at " << box.hi[d] << " code " << code
                    << ": no root, |F_free| " << last_residual << " at " << vec_str(root) << " F "
                    << vec_str(F_of(Source{i, j}, root)) << "\n";
              continue;
            }
            const double below = F(i, root)[d], above = F(j, root)[d];
            if (!(below < 0. && above >= 0.)) {
              if (debug)
                log << "  face " << i << "|" << j << " dir " << d << " at " << box.hi[d] << " code " << code
                    << ": root " << vec_str(root) << " no upward jump, F_d below " << below << " above " << above
                    << "\n";
              continue;
            }
            // the held boundary components must point out of the domain on both sides (a constrained minimum)
            const auto fl = F(i, root), fu = F(j, root);
            bool kkt = true;
            for (int e = 0; e < dim; ++e)
              if (e != d && fixed[e])
                kkt = kkt && (side[e] < 0 ? (fl[e] >= -tol && fu[e] >= -tol) : (fl[e] <= tol && fu[e] <= tol));
            if (!kkt) {
              if (debug)
                log << "  face " << i << "|" << j << " dir " << d << " code " << code << ": root " << vec_str(root)
                    << " fails KKT, F below " << vec_str(fl) << " above " << vec_str(fu) << "\n";
              continue;
            }
            // a minimum at the kink needs a positive semidefinite Hessian of the free tangential components on both
            // sides (the normal direction is the upward jump checked above): rejects saddles along the face
            const auto lower = min_eigenvalues(Source{i, i}, root, box, fixed);
            const auto upper_eig = min_eigenvalues(Source{j, j}, root, boxes[j], fixed);
            if (!psd(lower.sub, lower.scale) || !psd(upper_eig.sub, upper_eig.scale)) {
              if (debug)
                log << "  face " << i << "|" << j << " dir " << d << " code " << code << ": root " << vec_str(root)
                    << " not PSD, eig below " << lower.sub << " above " << upper_eig.sub << "\n";
              continue;
            }
            candidates.push_back({root, EoMPolishStatus::face, potential(root), upper_eig.all, j});
          }
        }
      }

      const Candidate *best = nullptr;
      for (const auto &cand : candidates)
        if (std::isfinite(cand.V) && (!best || cand.V < best->V)) best = &cand;
      if (best == nullptr) {
        if (debug)
          std::fprintf(stderr, "[EoM debug] polish fallback: guess %s, %zu patch cells, tol %g\n%s",
                       vec_str(g).c_str(), patch.size(), tol, log.str().c_str());
        const long i = cell_of(g);
        if (i >= 0) result.hessian_min_eigenvalue = min_eigenvalues(Source{size_t(i), size_t(i)}, g, boxes[i],
                                                                    std::array<bool, dim>{})
                                                        .all;
        return result;
      }
      result.point = to_point(best->x);
      result.status = best->status;
      result.hessian_min_eigenvalue = best->eig;
      result.V = best->V;
      result.cell = patch[best->cell];
      return result;
    }

    /**
     * @brief The `EoM_fallback` = "grid" seed (the EoM search of the 2D_potential productionV1 model): the cell centre
     * with the lowest potential, the potential integrated from the EoM field @p field (its gradient) along the grid
     * lines: along the face \f$x_0 = x_{0,\min}\f$ from its lowest \f$x_1\f$ (field component 1 at the face points
     * \f$(x_{0,\min}, x_{1,j})\f$), then along each line \f$x_1 = x_{1,j}\f$ (component 0 at the cell centres, constant
     * from the face to the first centre, trapezoid between centres). On FV::PolarInvariants (\f$x = (r, s)\f$) the face
     * is the origin, where the field's \f$s\f$ component vanishes, so this is \f$\Omega(r, s) = \int_0^r
     * \partial_r\Omega\,dr'\f$ along each ray, as productionV1. Unlike the smoothed potential it carries no smoothing
     * error and no global fit of the discrete curl. Two dimensions on a tensor-product mesh of locally owned cells
     * only; otherwise, or for a non-finite field value, nullopt.
     */
    template <int dim, typename Field>
    std::optional<dealii::Point<dim>> grid_minimum_seed(const dealii::DoFHandler<dim> &dof_handler, const Field &field)
    {
      if constexpr (dim != 2) {
        return std::nullopt;
      } else {
        using Iterator = typename dealii::DoFHandler<dim>::active_cell_iterator;
        std::vector<std::pair<dealii::Point<dim>, Iterator>> cells;
        double x0min = std::numeric_limits<double>::infinity();
        for (const auto &cell : dof_handler.active_cell_iterators()) {
          if (!cell->is_locally_owned()) return std::nullopt;
          cells.emplace_back(cell->center(), cell);
          for (const auto v : cell->vertex_indices())
            x0min = std::min(x0min, cell->vertex(v)[0]);
        }
        std::array<std::vector<double>, 2> g;
        for (int d = 0; d < 2; ++d) {
          for (const auto &c : cells)
            g[d].push_back(c.first[d]);
          std::sort(g[d].begin(), g[d].end());
          g[d].erase(std::unique(g[d].begin(), g[d].end(),
                                 [](double a, double b) { return std::abs(a - b) <= 1e-12 * std::max(1., std::abs(a)); }),
                     g[d].end());
        }
        const size_t nx = g[0].size(), ny = g[1].size();
        if (nx < 2 || ny < 1 || nx * ny != cells.size()) return std::nullopt;
        const auto index = [](const std::vector<double> &v, double x) {
          return size_t(std::lower_bound(v.begin(), v.end(), x - 1e-12 * std::max(1., std::abs(x))) - v.begin());
        };
        std::vector<Iterator> at(nx * ny);
        for (const auto &c : cells) {
          const size_t i = index(g[0], c.first[0]), j = index(g[1], c.first[1]);
          if (i >= nx || j >= ny) return std::nullopt;
          at[i * ny + j] = c.second;
        }
        double face = 0., face_prev_F1 = 0., best = std::numeric_limits<double>::infinity();
        size_t ib = 0, jb = 0;
        for (size_t j = 0; j < ny; ++j) {
          const auto F1 = field(at[j], dealii::Point<dim>(x0min, g[1][j]))[1];
          if (!std::isfinite(F1)) return std::nullopt;
          if (j > 0) face += 0.5 * (face_prev_F1 + F1) * (g[1][j] - g[1][j - 1]);
          face_prev_F1 = F1;
          double V = face, prev = 0.;
          for (size_t i = 0; i < nx; ++i) {
            const auto F0 = field(at[i * ny + j], dealii::Point<dim>(g[0][i], g[1][j]))[0];
            if (!std::isfinite(F0)) return std::nullopt;
            V += i == 0 ? F0 * (g[0][0] - x0min) : 0.5 * (prev + F0) * (g[0][i] - g[0][i - 1]);
            prev = F0;
            if (V < best) {
              best = V;
              ib = i;
              jb = j;
            }
          }
        }
        return dealii::Point<dim>(g[0][ib], g[1][jb]);
      }
    }

    /**
     * @brief Seeds for `EoM_select` = "minimum": the refined minima of the cells of the smoothed potential that are
     * local minima (their sampled minimum is not above that of any neighbour), except the cell of @p exclude, sorted
     * by increasing value, at most @p max_seeds. Each entry: the point and the value of the smoothed potential there.
     */
    template <int dim, typename NumberType>
    std::vector<std::pair<dealii::Point<dim>, double>>
    local_minimum_seeds(const ReconstructedEoMPotential<dim, NumberType> &potential, const dealii::Mapping<dim> &mapping,
                        const Config::EoMConfig &config, const dealii::Point<dim> &exclude, const uint max_seeds)
    {
      using Iterator = typename dealii::DoFHandler<dim>::active_cell_iterator;
      const auto &dof_handler = *potential.dof_handler;
      const auto &fe = *potential.finite_element;
      const QGauss<dim> quadrature(fe.degree + 2);
      FEValues<dim> fe_values(mapping, fe, quadrature, update_values);
      std::vector<NumberType> values(quadrature.size());
      std::vector<double> cell_min(dof_handler.get_triangulation().n_active_cells(),
                                   std::numeric_limits<double>::infinity());
      for (const auto &cell : dof_handler.active_cell_iterators()) {
        fe_values.reinit(cell);
        fe_values.get_function_values(potential.values, values);
        for (const auto &v : values)
          cell_min[cell->active_cell_index()] = std::min(cell_min[cell->active_cell_index()], (double)v);
      }
      const auto excluded = GridTools::find_active_cell_around_point(mapping, dof_handler, exclude).first;
      std::vector<std::pair<dealii::Point<dim>, double>> seeds;
      for (const auto &cell : dof_handler.active_cell_iterators()) {
        if (cell == excluded) continue;
        std::vector<Iterator> neighbors;
        GridTools::get_active_neighbors<dealii::DoFHandler<dim>>(cell, neighbors);
        bool local = true;
        for (const auto &n : neighbors)
          local = local && cell_min[cell->active_cell_index()] <= cell_min[n->active_cell_index()];
        if (!local) continue;
        const auto refined =
            refine_cell_minimum<dim, NumberType>(cell, fe, mapping, potential.values, quadrature, config);
        seeds.emplace_back(refined.point, refined.value);
      }
      std::sort(seeds.begin(), seeds.end(), [](const auto &a, const auto &b) { return a.second < b.second; });
      if (seeds.size() > max_seeds) seeds.resize(max_seeds);
      return seeds;
    }

  } // namespace internal

  /**
   * @brief Reconstruct the raw potential \f$V\f$ with \f$\nabla V \approx\f$ @p get_gradient.
   *
   * \f$V\f$ is the least-squares fit of \f$\nabla V\f$ to the given field on a continuous FE_Q space of order
   * `config.raw_potential_order`, with jumps of the normal derivative across faces penalized with a weight
   * \f$\propto \ell^2\f$, \f$\ell\f$ = `EoM_smoothing_length`. For a DG0/FV solution and
   * `config.raw_potential_recover_mass_hessian`, a continuous Hessian field for masses is recovered as well.
   *
   * @param sol The solution, with every global dof readable.
   * @param dof_handler, mapping Its dofs and mapping.
   * @param get_gradient Callable `(Point<dim> x, Vector u(x)) -> array<double, dim>`: the gradient of the potential
   * (the model's raw_potential_gradient). It should not contain terms that must not appear in the potential, such as
   * explicit symmetry breaking.
   * @param config The EoM/potential parameters, see Config::EoMConfig.
   * @param cache Optional cache of the mesh-dependent system; nullptr builds it for this call only.
   */
  template <int dim, typename VectorType, typename GradientFUN>
  ReconstructedRawPotential<dim, typename VectorType::value_type>
  reconstruct_raw_potential(const VectorType &sol, const dealii::DoFHandler<dim> &dof_handler,
                            const dealii::Mapping<dim> &mapping, const GradientFUN &get_gradient,
                            const Config::EoMConfig &config,
                            internal::PotentialSystemCache<dim, typename VectorType::value_type> *cache = nullptr)
  {
    static_assert(dim > 0, "A raw spatial potential cannot be reconstructed in zero dimensions.");
    config.validate();
    auto potential =
        internal::solve_potential(sol, dof_handler, mapping, get_gradient, config, internal::PotentialKind::raw, cache);
    if (config.raw_potential_recover_mass_hessian && dof_handler.get_fe().degree == 0) {
      const auto models = internal::recover_dg0_gradient_models(sol, dof_handler, mapping, get_gradient);
      internal::recover_continuous_hessian_field(potential, models, dof_handler);
      if (config.raw_potential_mass_hessian_jump_threshold >= 0.)
        internal::prepare_eom_side_hessian_recovery(potential, models, dof_handler,
                                                    config.raw_potential_mass_hessian_jump_threshold);
    }
    return potential;
  }

  /**
   * @brief Value, gradient and Hessians of a raw potential at the point @p point; see RawPotentialEvaluation.
   */
  template <int dim, typename NumberType>
  RawPotentialEvaluation<dim, NumberType>
  evaluate_raw_potential(const ReconstructedRawPotential<dim, NumberType> &potential,
                         const dealii::Mapping<dim> &mapping, const dealii::Point<dim> &point)
  {
    const auto cell = dealii::GridTools::find_active_cell_around_point(mapping, *potential.dof_handler, point).first;
    const auto unit_point = mapping.transform_real_to_unit_cell(cell, point);
    dealii::FEValues<dim> fe_values(mapping, *potential.finite_element, unit_point,
                                    dealii::update_values | dealii::update_gradients | dealii::update_hessians);
    fe_values.reinit(cell);

    std::vector<NumberType> values(1);
    std::vector<dealii::Tensor<1, dim, NumberType>> gradients(1);
    std::vector<dealii::Tensor<2, dim, NumberType>> potential_hessians(1);
    fe_values.get_function_values(potential.values, values);
    fe_values.get_function_gradients(potential.values, gradients);
    fe_values.get_function_hessians(potential.values, potential_hessians);
    auto mass_hessian = potential_hessians[0];
    if (potential.recovered_mass_hessian) {
      const auto &recovery = *potential.recovered_mass_hessian;
      const auto hessian_cell = internal::matching_dof_cell(*recovery.dof_handler, cell);
      dealii::FEValues<dim> hessian_fe_values(mapping, *recovery.finite_element, unit_point, dealii::update_values);
      hessian_fe_values.reinit(hessian_cell);
      for (uint d = 0; d < dim; ++d)
        for (uint e = 0; e < dim; ++e) {
          std::vector<NumberType> component_values(1);
          hessian_fe_values.get_function_values(recovery.values[d * dim + e], component_values);
          mass_hessian[d][e] = component_values[0];
        }
      mass_hessian = 0.5 * (mass_hessian + transpose(mass_hessian));
      if (const auto eom_side_hessian =
              internal::evaluate_eom_side_hessian(potential, cell->active_cell_index(), point)) {
        const auto blend = internal::eom_side_hessian_blend(potential, cell->active_cell_index(), point);
        const auto correction = *eom_side_hessian - mass_hessian;
        const double normal_correction = blend.normal * correction * blend.normal;
        mass_hessian += blend.weight * normal_correction * outer_product(blend.normal, blend.normal);
      }
    }
    return {.value = values[0],
            .gradient = gradients[0],
            .potential_hessian = potential_hessians[0],
            .mass_hessian = mass_hessian};
  }

  /**
   * @brief Find the EoM point: the minimum of the potential whose gradient is the model's EoM field.
   *
   * Let \f$F(x) = \f$ `get_EoM(x, u(x))` be the EoM field (Model::EoM), a vector in field space. Then:
   * 1. If `config.max_iter` (`EoM_max_iter`) is 0, return the mesh vertex with the smallest \f$\ell^1\f$ norm
   *    \f$\sum_d |x_d|\f$, without search, potential or postprocessing.
   * 2. Reconstruct \f$V_{\rm EoM}\f$ with \f$\nabla V_{\rm EoM} \approx F\f$: least-squares fit on a continuous
   *    piecewise quadratic (FE_Q(2)) space, with jumps of the normal derivative across faces penalized with a weight
   *    \f$\propto \ell^2\f$, \f$\ell\f$ = `EoM_smoothing_length`, and \f$V_{\rm EoM} = 0\f$ at the vertex of step 1.
   *    With @p explicit_breaking (\f$F = \nabla U - \nabla J\f$ with \f$J\f$ in closed form; the assemblers pass it
   *    for a model that defines `explicit_breaking`): the fit is to \f$\nabla U\f$ alone and the exact \f$J\f$ is
   *    subtracted at the support points, \f$V_{\rm EoM} = U_h - I_h J\f$; see EoMExplicitBreaking. Steps 3 and 4
   *    (minimum search, seeds and their values for `EoM_select`) use this \f$V_{\rm EoM}\f$; the polish uses \f$F\f$.
   * 3. Find its minimum: sample \f$V_{\rm EoM}\f$ at all support and quadrature points, then refine by a projected
   *    Newton iteration with Armijo backtracking (at most `EoM_max_iter` steps, `EoM_max_backtracks` halvings,
   *    sufficient-decrease coefficient `EoM_armijo_coefficient`) in the cell of the best sample and its neighbours,
   *    and in the cell of @p initial_guess and its neighbours. A step stops when the gradient falls below
   *    `EoM_abs_tol` (at least \f$100\,\epsilon_{\rm machine}\f$); a coordinate within `EoM_bound_tolerance` of a
   *    cell face (in unit-cell coordinates) whose gradient points outward is held fixed.
   * 4. Root polish (`EoM_root_polish`; default "1d": only in one dimension). Move the minimum onto an exact root of
   *    \f$F\f$, which corrects the smoothing error of step 2 near steep fields and kinks. In one dimension the
   *    candidates are the upward zeros of \f$F\f$ in the minimum's cell and its neighbours, and domain boundaries
   *    \f$F\f$ points away from. In more dimensions ("all", internal::polish_EoM_root_nd) they are zeros inside cells
   *    with a positive semidefinite Jacobian, constrained minima on domain boundaries, and faces where the normal
   *    component jumps upward (kinks), out to two cell layers, evaluated on @p local_field (else the cell's
   *    LocalSolution). The candidate with the lowest \f$V\f$ (integrating \f$F\f$) wins; none: the smoothed minimum
   *    is kept (status `fallback`). The result records the smoothed minimum, the status and the smallest Hessian
   *    eigenvalue at the point.
   *    With `EoM_select` = "minimum" (opt-in; needs `EoM_root_polish` = "all") a fallback is not kept directly: the
   *    other local minima of the smoothed potential (cells whose sampled minimum is not above any neighbour's, at most
   *    8 by increasing value) are polished in turn, and among the accepted roots (a polish candidate: interior or
   *    boundary with a positive semidefinite Jacobian, or an upward jump of the normal component across a face, whose
   *    tangential curvature is not checked) the one with the lowest potential wins. That potential is the smoothed
   *    value at the seed plus the line integral of F from the seed, so when two candidates differ by less than the
   *    smoothing error their order is decided by it. If none is accepted, the fallback is kept and marked
   *    (EoMResult::accepted). With @p previous_root (the assemblers pass the last accepted root of the model's EoM at
   *    the previous time step or readout) the polish also starts from it. If both it and the global minimum polish to
   *    accepted, different roots, the lower one by the line integral of F between them wins (no smoothing error); if
   *    the global minimum falls back, the continuation root competes in the seed loop above with its smoothed value
   *    plus the line integral. This keeps a minimum whose smoothed value drifted (flat, floored interiors) while a
   *    lower minimum still wins. Without @p previous_root a result whose global minimum polishes to an accepted root is
   *    identical to "lowest".
   *    With `EoM_fallback` = "grid" a point that would still be a fallback (with either `EoM_select`) is replaced by
   *    the polish from internal::grid_minimum_seed, the cell centre of lowest potential integrated from the field
   *    along the grid lines; if that polish falls back too, the point is that cell centre. The readout then depends on the history (not on the solution alone); a run resumed
   *    from a snapshot starts without a previous root.
   * 5. Return `EoM_postprocess(x, u(x))` of the result.
   *
   * The parameters are described in Config::EoMConfig.
   *
   * @param EoM_cell Output: the cell containing the returned point.
   * @param sol The solution, with every global dof readable.
   * @param dof_handler, mapping Its dofs and mapping.
   * @param get_EoM Callable `(Point<dim> x, Vector u(x)) -> array<double, dim>`, the EoM field.
   * @param EoM_postprocess Callable `(Point<dim> x, Vector u(x)) -> Point<dim>` applied to the result.
   * @param config The parameters.
   * @param initial_guess Optional extra seed of the minimum search (typically the previous EoM point).
   * @param cache Optional cache of the mesh-dependent system; nullptr builds it for this call only.
   * @param local_field Optional field of the nD root polish, see EoMLocalField.
   * @param explicit_breaking Optional split of @p get_EoM for step 2, see EoMExplicitBreaking. Empty: no change.
   * @param previous_root Optional last accepted root, polished as well with `EoM_select` = "minimum" (step 4).
   */
  template <int dim, typename VectorType, typename EoMFUN, typename EoMPFUN>
  EoMResult<dim, typename VectorType::value_type>
  get_EoM_point_with_potential(typename dealii::DoFHandler<dim>::cell_iterator &EoM_cell, const VectorType &sol,
                               const dealii::DoFHandler<dim> &dof_handler, const dealii::Mapping<dim> &mapping,
                               const EoMFUN &get_EoM, const EoMPFUN &EoM_postprocess, const Config::EoMConfig &config,
                               const std::optional<dealii::Point<dim>> &initial_guess = std::nullopt,
                               internal::PotentialSystemCache<dim, typename VectorType::value_type> *cache = nullptr,
                               const std::type_identity_t<EoMLocalField<dim>> &local_field = {},
                               const std::type_identity_t<EoMExplicitBreaking<dim, typename VectorType::value_type>>
                                   &explicit_breaking = {},
                               const std::optional<dealii::Point<dim>> &previous_root = std::nullopt)
  {
    config.validate();
    if (config.max_iter == 0) return {.point = internal::get_origin(dof_handler, EoM_cell), .potential = std::nullopt};

    auto potential =
        internal::reconstruct_potential(EoM_cell, sol, dof_handler, mapping, get_EoM, config, initial_guess, cache,
                                        explicit_breaking);
    const dealii::Point<dim> smoothed_minimum = potential.minimum;
    auto EoM = smoothed_minimum;
    EoMPolishStatus polish = EoMPolishStatus::none;
    double hessian_min_eigenvalue = std::numeric_limits<double>::quiet_NaN();
    bool accepted = true;
    int candidate = 0;
    typename dealii::DoFHandler<dim>::active_cell_iterator root_cell{};
    if (config.polishes(dim)) {
      // "1d" keeps the original one-dimensional polish on LocalSolution; "all" uses the general polish, on the
      // caller's field when there is one (the FV readout reconstruction: the point is then a root of the field
      // the readouts see).
      const bool general = dim > 1 || (config.root_polish == Config::EoMConfig::RootPolish::all && local_field);
      if (!general) {
        EoM = internal::polish_EoM_root(smoothed_minimum, sol, dof_handler, mapping, get_EoM);
        polish = EoMPolishStatus::interior;
      } else {
        // The field the polish sees: the caller's (e.g. the FV readout reconstruction), else LocalSolution.
        using Iterator = typename dealii::DoFHandler<dim>::active_cell_iterator;
        std::map<Iterator, std::unique_ptr<internal::LocalSolution<dim, VectorType>>> local_solutions;
        const auto field = [&](const Iterator &cell, const dealii::Point<dim> &x) -> std::array<double, dim> {
          if (local_field) return local_field(cell, x);
          auto &ls = local_solutions[cell];
          if (!ls) ls = std::make_unique<internal::LocalSolution<dim, VectorType>>(sol, dof_handler, mapping, cell);
          const auto F = get_EoM(x, (*ls)(x));
          std::array<double, dim> out;
          for (int d = 0; d < dim; ++d)
            out[d] = (double)F[d];
          return out;
        };
        auto polished = internal::polish_EoM_root_nd(smoothed_minimum, dof_handler, mapping, field, config.abs_tol);
        // Continuation (EoM_select = "minimum" with a previous accepted root): polish from the previous root as well.
        internal::PolishResult<dim> cont{};
        const bool select_minimum = config.select == Config::EoMConfig::Select::minimum;
        if (select_minimum && previous_root)
          cont = internal::polish_EoM_root_nd(*previous_root, dof_handler, mapping, field, config.abs_tol);
        const bool cont_ok = select_minimum && previous_root && cont.status != EoMPolishStatus::fallback;
        if (cont_ok && polished.status != EoMPolishStatus::fallback &&
            cont.point.distance(polished.point) > 1e-12 * (1. + polished.point.norm())) {
          // Both accepted and different: the potential difference V(global) - V(cont) as the line integral of F from
          // the continuation root to the global one (no smoothing error); the continuation wins if it is lower.
          const dealii::QGauss<1> gauss(4);
          constexpr uint pieces = 16;
          double dV = 0.;
          bool finite = true;
          for (uint piece = 0; piece < pieces && finite; ++piece)
            for (uint q = 0; q < gauss.size(); ++q) {
              const double tau = (piece + gauss.point(q)[0]) / pieces;
              const dealii::Point<dim> y = cont.point + tau * (polished.point - cont.point);
              const auto found = dealii::GridTools::find_active_cell_around_point(mapping, dof_handler, y);
              if (found.first == dof_handler.end()) {
                finite = false;
                break;
              }
              const auto f = field(found.first, y);
              double dot = 0.;
              for (int d = 0; d < dim; ++d)
                dot += f[d] * (polished.point[d] - cont.point[d]);
              dV += gauss.weight(q) / pieces * dot;
            }
          if (finite && dV > 0.) {
            polished = cont;
            candidate = continuation_candidate;
          }
        }
        if (select_minimum && polished.status == EoMPolishStatus::fallback) {
          // The global smoothed minimum has no acceptable root nearby (e.g. a saddle of the field): polish the other
          // local minima of the smoothed potential and keep the accepted root with the lowest potential (smoothed
          // value at the seed plus the line integral of F from the seed); the continuation root competes with its
          // own smoothed value. None accepted: keep seed 0's result.
          accepted = false;
          candidate = -1;
          dealii::Functions::FEFieldFunction<dim, dealii::Vector<typename VectorType::value_type>> smoothed(
              *potential.dof_handler, potential.values, mapping);
          double best = std::numeric_limits<double>::infinity();
          if (cont_ok) {
            double V = std::numeric_limits<double>::infinity();
            try {
              V = smoothed.value(*previous_root) + cont.V;
            } catch (const dealii::ExceptionBase &) {
            }
            if (V < best) {
              best = V;
              polished = cont;
              accepted = true;
              candidate = continuation_candidate;
            }
          }
          const auto seeds = internal::local_minimum_seeds(potential, mapping, config, smoothed_minimum, 8);
          for (size_t n = 0; n < seeds.size(); ++n) {
            const auto p = internal::polish_EoM_root_nd(seeds[n].first, dof_handler, mapping, field, config.abs_tol);
            if (p.status == EoMPolishStatus::fallback) continue;
            const double V = seeds[n].second + p.V;
            if (V < best) {
              best = V;
              polished = p;
              accepted = true;
              candidate = int(n) + 1;
            }
          }
        }
        if (config.fallback == Config::EoMConfig::Fallback::grid && polished.status == EoMPolishStatus::fallback) {
          // No accepted root: polish from the cell centre of lowest grid-integrated potential; if that falls back
          // too, its result is that cell centre (status fallback).
          if (const auto seed = internal::grid_minimum_seed(dof_handler, field)) {
            polished = internal::polish_EoM_root_nd(*seed, dof_handler, mapping, field, config.abs_tol);
            candidate = grid_candidate;
            if (polished.status != EoMPolishStatus::fallback) accepted = true;
          }
        }
        EoM = polished.point;
        polish = polished.status;
        hessian_min_eigenvalue = polished.hessian_min_eigenvalue;
        root_cell = polished.cell;
      }
    }
    // A face root lies on two cells: keep the polish's choice (the side with F_d >= 0) instead of a point lookup.
    const bool face_cell =
        polish == EoMPolishStatus::face && root_cell != typename dealii::DoFHandler<dim>::active_cell_iterator{};
    EoM_cell =
        face_cell ? root_cell : dealii::GridTools::find_active_cell_around_point(mapping, dof_handler, EoM).first;

    dealii::Vector<typename VectorType::value_type> values(dof_handler.get_fe().n_components());
    dealii::Functions::FEFieldFunction<dim, VectorType> fe_function(dof_handler, sol, mapping);
    fe_function.set_active_cell(EoM_cell);
    fe_function.vector_value(EoM, values);

    const dealii::Point<dim> polished_point = EoM;
    EoM = EoM_postprocess(EoM, values);
    if (!(face_cell && EoM == polished_point))
      EoM_cell = dealii::GridTools::find_active_cell_around_point(dof_handler, EoM);

    return {.point = EoM,
            .potential = std::move(potential),
            .smoothed_minimum = smoothed_minimum,
            .polish = polish,
            .hessian_min_eigenvalue = hessian_min_eigenvalue,
            .accepted = accepted,
            .candidate = candidate};
  }

  /// As above, with the three most common parameters given directly and the others at their defaults.
  template <int dim, typename VectorType, typename EoMFUN, typename EoMPFUN>
  EoMResult<dim, typename VectorType::value_type> get_EoM_point_with_potential(
      typename dealii::DoFHandler<dim>::cell_iterator &EoM_cell, const VectorType &sol,
      const dealii::DoFHandler<dim> &dof_handler, const dealii::Mapping<dim> &mapping, const EoMFUN &get_EoM,
      const EoMPFUN &EoM_postprocess = [](const auto &p, [[maybe_unused]] const auto &values) { return p; },
      const double EoM_abs_tol = Config::EoMConfig::default_abs_tol,
      const uint max_iter = Config::EoMConfig::default_max_iter,
      const double EoM_smoothing_length = Config::EoMConfig::default_smoothing_length,
      const std::optional<dealii::Point<dim>> &initial_guess = std::nullopt,
      internal::PotentialSystemCache<dim, typename VectorType::value_type> *cache = nullptr)
  {
    return get_EoM_point_with_potential(EoM_cell, sol, dof_handler, mapping, get_EoM, EoM_postprocess,
                                        Config::EoMConfig(EoM_abs_tol, max_iter, EoM_smoothing_length), initial_guess,
                                        cache);
  }

  /// get_EoM_point_with_potential without the potential: only the EoM point.
  template <int dim, typename VectorType, typename EoMFUN, typename EoMPFUN>
  dealii::Point<dim>
  get_EoM_point(typename dealii::DoFHandler<dim>::cell_iterator &EoM_cell, const VectorType &sol,
                const dealii::DoFHandler<dim> &dof_handler, const dealii::Mapping<dim> &mapping, const EoMFUN &get_EoM,
                const EoMPFUN &EoM_postprocess, const Config::EoMConfig &config,
                const std::optional<dealii::Point<dim>> &initial_guess = std::nullopt,
                internal::PotentialSystemCache<dim, typename VectorType::value_type> *cache = nullptr)
  {
    return get_EoM_point_with_potential(EoM_cell, sol, dof_handler, mapping, get_EoM, EoM_postprocess, config,
                                        initial_guess, cache)
        .point;
  }

  /// As above, with the three most common parameters given directly and the others at their defaults.
  template <int dim, typename VectorType, typename EoMFUN, typename EoMPFUN>
  dealii::Point<dim> get_EoM_point(
      typename dealii::DoFHandler<dim>::cell_iterator &EoM_cell, const VectorType &sol,
      const dealii::DoFHandler<dim> &dof_handler, const dealii::Mapping<dim> &mapping, const EoMFUN &get_EoM,
      const EoMPFUN &EoM_postprocess = [](const auto &p, [[maybe_unused]] const auto &values) { return p; },
      const double EoM_abs_tol = Config::EoMConfig::default_abs_tol,
      const uint max_iter = Config::EoMConfig::default_max_iter,
      const double EoM_smoothing_length = Config::EoMConfig::default_smoothing_length,
      const std::optional<dealii::Point<dim>> &initial_guess = std::nullopt)
  {
    return get_EoM_point(EoM_cell, sol, dof_handler, mapping, get_EoM, EoM_postprocess,
                         Config::EoMConfig(EoM_abs_tol, max_iter, EoM_smoothing_length), initial_guess);
  }
} // namespace DiFfRG
