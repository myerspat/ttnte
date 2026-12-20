#pragma once

#include "ttnte/sweep/extruded_solver.hpp"
#include "ttnte/sweep/iterative_solver.hpp"
#include "ttnte/sweep/kronecker_solver.hpp"
#include "ttnte/sweep/patch_discretization.hpp"
#include "ttnte/sweep/sweep_config.hpp"
#include <array>
#include <cstdint>
#include <vector>

namespace ttnte::sweep {

/// @brief Maximum number of faces of a sweep unit (a 3-D hexahedral patch).
inline constexpr size_t MAX_FACES = 6;

/// @brief Where the incoming angular flux of one face comes from, for the
/// directions of one sweep task.
struct FaceInflow {
  enum class Kind : uint8_t {
    /// No incoming flux (vacuum, degenerate, or no flow for these
    /// directions).
    NONE,
    /// Upwind trace of a neighboring unit.
    NEIGHBOR,
    /// Specular reflection of this unit's own outgoing trace.
    REFLECTIVE,
  };
  Kind kind = Kind::NONE;
  /// (N_Omega, G, source_face_dofs) contiguous trace buffer to read.
  const double* trace = nullptr;
  /// Number of dofs on the source face (the neighbor's face for NEIGHBOR).
  int64_t source_face_dofs = 0;
  /// NEIGHBOR: (Nf) source-face index of each of this face's dofs.
  const int64_t* trace_map = nullptr;
  /// NEIGHBOR across a non-conforming interface (used instead of
  /// trace_map): pairs of (quadrature point of this face, this face's dof,
  /// source-face dof) with value R_a(q) R^src_b(q).
  int64_t num_coupling_pairs = 0;
  const int64_t* coupling_q = nullptr;
  const int64_t* coupling_a = nullptr;
  const int64_t* coupling_b = nullptr;
  const double* coupling_val = nullptr;
  /// REFLECTIVE: (N_Omega) reflected direction of each direction.
  const int64_t* reflected = nullptr;
  /// REFLECTIVE: specular albedo.
  double albedo = 1.0;
};

/// @brief Raw views of everything one unit's sweep reads and writes.
struct UnitSweep {
  const PatchDiscretization* disc = nullptr;
  /// Kronecker-sum solver of the unit (affine patches with SYLVESTER), or
  /// nullptr for the LU path.
  const KroneckerSolver* kronecker = nullptr;
  /// Partially separable solver of an extruded patch (SYLVESTER), or
  /// nullptr.
  const ExtrudedSolver* extruded = nullptr;
  /// Matrix-free iterative solver (ITERATIVE on a curved patch), or nullptr.
  const IterativeSolver* iterative = nullptr;
  /// (G) total cross section.
  const double* sigma_t = nullptr;
  /// (num_moments, G, N) scattering + external source moments.
  const double* source_moments = nullptr;
  /// Incoming flux per face (indexed 2 * dim + is_upper).
  std::array<FaceInflow, MAX_FACES> inflow {};
  /// Per face (N_Omega, G, Nf) outgoing trace buffers, or nullptr.
  std::array<double*, MAX_FACES> trace_out {};
  /// (N_Omega, G, N) angular flux, or nullptr if not stored.
  double* psi = nullptr;
  /// Compact angular flux of the swept fibers, or nullptr: the solution of
  /// (block direction bd, block group bg) is written to
  /// fibers + (fiber_slot[bd] + bg) * fiber_stride.
  double* fibers = nullptr;
  const int64_t* fiber_slot = nullptr;
  int64_t fiber_stride = 0;
  /// (num_moments, num_block_groups, N) moments ACCUMULATED by the sweep
  /// (the caller zeroes and reduces it), or nullptr.
  double* moments = nullptr;
  /// Optional factorization cache: (N_Omega, G, matrix size) factors and
  /// (N_Omega, G, N) pivots, matrix size being N * ldab (banded) or N * N
  /// (dense). nullptr disables caching.
  double* factors = nullptr;
  int64_t* factor_pivots = nullptr;
  /// With `factors`: (N_Omega, G) flags, whether the cache holds that
  /// pair's factors; set here when a pair is factored into the cache.
  /// Concurrent sweeps of one unit cover distinct pairs, so flags and slots
  /// are never shared.
  uint8_t* factor_ready = nullptr;
};

/// @brief The directions, groups and angular data of one sweep task.
struct SweepBlock {
  /// Directions and groups swept by the task.
  const int64_t* directions = nullptr;
  int64_t num_block_directions = 0;
  const int64_t* groups = nullptr;
  int64_t num_block_groups = 0;
  /// Totals (buffer strides).
  int64_t num_directions = 0;
  int64_t num_groups = 0;
  int64_t num_moments = 0;
  /// (N_Omega, ndim) streaming directions.
  const double* omega = nullptr;
  /// (N_Omega, num_moments) harmonics, and the same times the weights.
  const double* harmonics = nullptr;
  const double* weighted_harmonics = nullptr;
  /// Local solver.
  LocalSolverType solver = LocalSolverType::SYLVESTER;
};

/// @brief Scratch memory reused across units and tasks (one per worker).
struct SweepWorkspace {
  KroneckerSolver::Workspace kronecker;
  ExtrudedSolver::Workspace extruded;
  IterativeSolver::Workspace iterative;
  std::vector<double> saved;
  std::vector<double> values;
  std::vector<double> matrix;
  std::vector<double> rhs;
  std::vector<double> permuted;
  std::vector<double> inflow;
  std::vector<int64_t> pivots;
};

/// @brief Sweep one unit for every (direction, group) of a task: assemble
/// L_{d,g} = sigma_{t,g} M - Omega_d . G + sum_f B_f^+(d) from the unit's
/// pair lists, add the upwind face inflow to the scattering + external
/// source, factor and solve with the configured local solver, and write
/// the outgoing face traces, the angular flux (if requested) and the moment
/// contributions.
///
/// Plain loops over raw arrays: the per-unit work of an FDG element is a
/// few microseconds of arithmetic, far below the fixed cost of a tensor
/// framework call. Thread-safe as long as concurrent calls write disjoint
/// directions/groups of the shared buffers and use their own workspace and
/// moment buffers.
/// @throws std::runtime_error If a local system is singular.
void sweep_unit(
  const UnitSweep& unit, const SweepBlock& block, SweepWorkspace& workspace);

/// @brief The inflow of one face for (direction d, group g) read from its
/// FaceInflow's buffer, as sweep_unit() adds it to the right-hand side:
///   b_v += sum_q c_q R_v(q) R^src_u(q) trace_u
/// (lagged neighbor traces, reflected traces). Only the face's dofs of b
/// change.
/// @param unit The unit.
/// @param block The block (omega, num_groups).
/// @param d Direction.
/// @param g Group (global).
/// @param f Face.
/// @param c (max face points) scratch.
/// @param b (N) the unit's right-hand side, accumulated.
/// @return Whether the face has inflow for d (nothing added otherwise).
bool buffered_inflow(const UnitSweep& unit, const SweepBlock& block, int64_t d,
  int64_t g, size_t f, double* c, double* b);

/// @brief Transport residual of one unit for one direction:
///   r_g = sum_m Y_m(d) s_{m,g} + inflow_g - L_{d,g} x_g
/// for every group of the block, with L, the source and the inflow
/// assembled exactly as sweep_unit() assembles them (the same helpers), so
/// a swept fiber has a residual at rounding level whatever the local
/// solver. The inflow of a face comes from `upstream` where given (the
/// candidate flux of the upwind unit, for faces whose upwind unit is swept
/// before this one), else from the FaceInflow's buffer (lagged and
/// reflected traces). Thread-safe like sweep_unit().
/// @param unit The unit (psi, fibers, moments, traces out and factors are
/// ignored).
/// @param block Exactly one direction, and the groups.
/// @param x (num_block_groups, stride) candidate flux: group bg's dofs at
/// x + bg * stride.
/// @param stride Distance between the groups of x and of r.
/// @param upstream Per face: (num_block_groups, source face dofs) upwind
/// values, or nullptr to read the FaceInflow's buffer.
/// @param r (num_block_groups, stride) output, overwritten at the unit's N
/// dofs of each group.
/// @param workspace Scratch.
/// @throws std::runtime_error If the block has more than one direction.
void unit_residual(const UnitSweep& unit, const SweepBlock& block,
  const double* x, int64_t stride,
  const std::array<const double*, MAX_FACES>& upstream, double* r,
  SweepWorkspace& workspace);

/// @brief Accumulate a group-to-group transfer source of one unit, in raw
/// loops:
///   out_{m,g} += scale * M sum_{g' in src} T_{l(m), g <- g'} phi_{m,g'}
/// for g in `dest_groups`. With T the scattering matrices this is the
/// scattering source (weak form (sigma_s phi, R_v); phi shares the unit's
/// basis, so the mass matrix applies it); with T = chi (x) nu_sigma_f and
/// one order it is the fission source. Restricting the source groups splits
/// within- and across-group-set coupling.
/// @param view The unit's discretization.
/// @param transfer (L, G, G) matrices, rows the destination group.
/// @param num_orders L (moments with l >= L get nothing).
/// @param moment_order (num_moments) Legendre order of each moment.
/// @param num_moments Number of moments.
/// @param num_groups G.
/// @param moments (num_moments, G, N) flux moments.
/// @param scale Factor applied to the transfer (e.g. 1 / k).
/// @param dest_groups Destination groups.
/// @param num_dest Number of destination groups.
/// @param source_mask (G) nonzero for source groups to include, or nullptr
/// for all.
/// @param out (num_moments, G, N) accumulated output.
/// @param scratch Reused scratch (resized as needed).
/// @param factor Lower band (N, kd + 1) Cholesky factor L of the mass
/// matrix (M = L L^T), or nullptr. With it the moments are the weighted
/// ones of the sweep solver, z_g = L^T phi_g / sqrt(du_g), and the load
/// M t = L (L^T t) is formed from them as L sum_g' T_{g,g'} sqrt(du_g') z_g'
/// (group_scale = sqrt(du), nullptr for 1); without it, M t from phi.
void transfer_source(const KernelView& view, const double* transfer,
  int64_t num_orders, const int64_t* moment_order, int64_t num_moments,
  int64_t num_groups, const double* moments, double scale,
  const int64_t* dest_groups, int64_t num_dest, const uint8_t* source_mask,
  double* out, std::vector<double>& scratch, const double* factor = nullptr,
  int64_t kd = 0, const double* group_scale = nullptr);

/// @return Total production sum_{g,v} (T phi_0)_{g,v} of an order-0
/// transfer (the fission production of one unit; k for a unit-normalized
/// fission source).
/// @param source_mask Optional (G): count only the source groups set in it.
/// @param group_scale Optional (G) factor of each group's integral: with
/// weighted moments z_g and basis_integral = L^{-1} b (b the basis
/// integrals), b^T phi_g = sqrt(du_g) (L^{-1} b)^T z_g, so sqrt(du).
double transfer_total(const KernelView& view, const double* transfer,
  int64_t num_groups, const double* scalar_flux, const double* basis_integral,
  const uint8_t* source_mask = nullptr, const double* group_scale = nullptr);

} // namespace ttnte::sweep
