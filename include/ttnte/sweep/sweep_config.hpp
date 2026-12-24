#pragma once

#include "ttnte/cross/cross_config.hpp"
#include "ttnte/galerkin/galerkin_config.hpp"

#include <cstdint>

namespace ttnte::sweep {

/// @brief Local solver used for each patch's per-direction, per-group system.
enum class LocalSolverType : uint8_t {
  /// Banded LU with partial pivoting -- the natural choice for patch
  /// discontinuous (PDG) patches, whose tensor-product ordering gives a
  /// bandwidth of roughly p * N_x (2-D).
  BANDED_LU,
  /// Batched dense LU -- the natural choice for single-element (FDG) patches
  /// with (p + 1)^d unknowns.
  DENSE_LU,
  /// Kronecker-sum solver (see KroneckerSolver) on axis-aligned affine
  /// patches, sharing one Schur factorization per patch among all directions
  /// and groups; on extruded 3-D patches (any in-plane curvature) the
  /// partially separable ExtrudedSolver (Schur along the extruded axis, one
  /// in-plane band solve per mode); other patches fall back to BANDED_LU.
  /// Neither structured solver stores factorizations. The default.
  SYLVESTER,
  /// SYLVESTER's structured solvers on affine and extruded patches; on other
  /// curved ones GMRES on the matrix-free sum-factorized operator,
  /// preconditioned by the patch's Kronecker-sum parametric twin (see
  /// IterativeSolver). No factorization is stored.
  /// Experimental: the averaged-metric preconditioner weakens as curved
  /// patches grow, and unconverged solves fall back to LU.
  ITERATIVE,
};

/// @brief How sweep units are grouped into scheduler tasks.
enum class TaskGranularity : uint8_t {
  /// One task per unit, angle set and group set: the most concurrency, for
  /// a few large units (PDG patches).
  UNIT,
  /// One task per angle set and group set sweeping every local unit in
  /// upwind order (the AAH-style chunk): the least scheduling overhead, for
  /// many small units (FDG elements).
  SUBDOMAIN,
};

/// @brief Coupling of group sets in the across-group-set iteration.
enum class GroupIteration : uint8_t {
  /// Every group set sees the previous pass's flux of the other sets
  /// (concurrent-friendly, slow with strong group coupling).
  JACOBI,
  /// Group sets are solved in energy order, each seeing the latest flux of
  /// the sets already solved: downscatter is resolved in one pass.
  GAUSS_SEIDEL,
};

/// @brief Solver of the within-group-set problem
/// (I - D L^{-1} M S_ss) phi_s = D L^{-1} q_s, one sweep per product.
enum class InnerSolver : uint8_t {
  /// Fixed-point (source) iteration.
  RICHARDSON,
  /// Restarted GMRES on the moments and the lagged face traces.
  GMRES,
};

/// @brief How each transport solve (one application of the swept operator)
/// is carried out.
enum class TransportSolve : uint8_t {
  /// Sweep every (direction, group) pair.
  EXACT,
  /// Sweep a few pairs chosen by a TT-cross and contract the moments and
  /// lagged traces from the resulting low-rank angular flux.
  CROSS,
  /// Sweep a few directions chosen by residual-greedy Galerkin sampling
  /// (Guo & Peng) and fill the others by reduced Galerkin solves.
  GALERKIN,
};

/// @brief Configuration of the transport sweep solver.
/// Largest within-set tolerance SweepConfig::global_inner_tolerance may give
/// a group set.
inline constexpr double GLOBAL_TOLERANCE_CAP = 0.1;

struct SweepConfig {
  /// Local patch solver (SYLVESTER: the structured solvers where the patch
  /// separates, banded LU elsewhere).
  LocalSolverType local_solver = LocalSolverType::SYLVESTER;
  /// Keep the angular flux, in the solver's own form: the full sweep's
  /// dense psi of every patch (N_Omega x G x N per patch); sampled transport
  /// (CROSS, GALERKIN) the samplers' low-rank flux, kept after the solve (no
  /// dense psi is formed). The solution (build_solution()) and
  /// get_angular_flux() hold it as it is; get_dense_angular_flux() densifies.
  /// When false only the flux moments and the face traces needed by the
  /// sweep (interfaces and reflective faces) are stored.
  bool store_angular_flux = false;
  /// ITERATIVE: relative tolerance, restart length and maximum operator
  /// applications of the local GMRES (a solve that does not converge falls
  /// back to LU).
  double local_tol = 1e-11;
  int64_t local_restart = 20;
  int64_t local_max_iter = 100;
  /// Factor every (direction, group) local system once and reuse the
  /// factors in later sweeps (the operators do not change between source
  /// iterations). Trades memory -- N_Omega * G * (N * 2kl+ku+1 or N^2)
  /// doubles per unit, see SweepDriver::factorization_bytes() -- for
  /// skipping assembly and factorization after the first sweep. Each pair
  /// is cached by the first sweep that factors it, exact or (with transport
  /// = CROSS) a fiber sweep.
  bool cache_factorizations = false;
  /// Grouping of units into tasks (overridden by an explicit chunk map
  /// passed to SweepDriver::setup()).
  TaskGranularity task_granularity = TaskGranularity::UNIT;
  /// Worker threads of the task scheduler.
  int64_t num_threads = 1;
  /// Directions swept by one task (<= 0: a whole angle set). Smaller blocks
  /// give independent copies of the sweep DAG and so more concurrent tasks,
  /// at the cost of more, shorter tasks (16-32 was best on C5G7 with 64-96
  /// threads).
  int64_t directions_per_task = 32;
  /// Number of energy groups per sweep task (<= 0 means all groups in one
  /// task). Smaller group sets expose more concurrent tasks.
  int64_t group_set_size = 0;
  /// Coupling of group sets.
  GroupIteration group_iteration = GroupIteration::GAUSS_SEIDEL;
  /// Within-group-set solver.
  InnerSolver inner_solver = InnerSolver::GMRES;
  /// Within-group-set tolerance: GMRES relative residual or Richardson
  /// relative scalar flux change (<= 0 uses 0.1 * tol).
  double inner_tol = 0.0;
  /// Make every group set's within-set tolerance (and so its cross
  /// tolerance) relative to the whole scalar flux instead of the set's own:
  /// multiply it by ||phi|| / ||phi_s|| of the current iterate (the result
  /// capped at GLOBAL_TOLERANCE_CAP; 1 while the set has no flux), so sets
  /// holding little of the flux
  /// are solved more loosely relative to themselves at the same accuracy
  /// relative to the whole. The outer test is relative to the whole flux.
  /// With fission the factor is at most P / P_s (the set's share of the
  /// fission production), so fission-heavy sets with little flux stay tight.
  bool global_inner_tolerance = false;
  /// Inexact-Newton style forcing of the within-group-set tolerance (<= 0
  /// disables it): outer iteration k solves to max(floor, inner_forcing *
  /// min(e_{k-1}, 1)), e_{k-1} being the previous outer scalar flux change
  /// (taken as 1 on the first outer) and floor the tolerance above. The
  /// outer iteration converges only after an outer solved to at most
  /// max(tol, floor): a loosely solved outer can change the flux little
  /// without being close (a false convergence after a large change).
  /// 0.5 by default (2026-12-24, parameter selection on VERA Problem 1:
  /// 11-17% fewer cross sweeps than 0.1 at matched error, the full-rank
  /// sweep insensitive within 1% over 0.01-0.5).
  double inner_forcing = 0.5;
  /// Maximum sweeps of one within-group-set solve (1 with RICHARDSON and
  /// JACOBI is classic source iteration).
  int64_t inner_max_iter = 1000;
  /// GMRES restart length.
  int64_t gmres_restart = 30;
  /// Solve each within-group-set GMRES problem for the correction e to the
  /// current iterate x0: one transport solve of the full source gives
  /// y0 = T(q + S x0) and the residual r0 = y0 - x0, GMRES solves
  /// (I - T S) e = r0 to ||r|| <= tol ||y0||, and x0 + e is accepted without
  /// a final sweep (y0 itself when r0 already meets the tolerance). The
  /// first solve of each group set uses the standard form to measure
  /// ||b|| / ||x||, which keeps the tolerances relative to ||b||. One
  /// transport solve per group set per outer instead of three, and with CROSS
  /// the Krylov products only need accuracy relative to ||y0|| / ||r0||, which
  /// grows as the outer iteration converges. Storing the angular flux or
  /// keeping the cross's TT costs one more transport solve of the accepted
  /// iterate per group set.
  bool correction_form = false;
  /// Correction form only: transport just the change of the input (sources
  /// and lagged traces) since the previous outer iteration, y0 = y_prev +
  /// T(input - input_prev). The change is solved to the same absolute
  /// accuracy as y0, which relative to its (small) size is crude: a cross
  /// keeps low ranks as the outer iteration converges. A full transport
  /// solve is done when the change of the Krylov input or of the source
  /// moments exceeds incremental_switch times its size, and after
  /// 1 / sampling_inner_factor increments in a row (each adds up to
  /// inner_factor of the inner tolerance to y0, so the drift stays within
  /// it).
  bool incremental_transport = false;
  double incremental_switch = 0.3;
  /// Return a Solution (each patch's flux compressed into a TT at 1e-14)
  /// from solve_fixed_source() and solve_eigenvalue(); false returns none
  /// and skips the compression.
  bool build_solution = true;
  /// Relative tolerance on the scalar flux change between outer iterations
  /// (across-group-set passes for fixed source, power iterations for
  /// k-eigenvalue).
  double tol = 1e-6;
  /// Maximum number of outer iterations.
  int64_t max_iter = 1000;
  /// Scale the stopping tests of the flux and of k by (1 - rho), rho being
  /// the estimated spectral radius (the geometric mean of the ratios of
  /// successive flux changes over the last three outers, capped at 0.999), so
  /// slowly converging iterations are not mistaken for converged ones (OpenSn's
  /// criterion, there for the flux only). An iteration whose changes stop
  /// shrinking (rho near 1, e.g. at a truncation noise floor) does not
  /// converge. Outer tests only: the within-group-set tolerance is a forcing
  /// schedule (inner_forcing), not an accuracy target.
  bool rho_safety = true;
  /// Highest Legendre order l of the flux moments in the convergence tests
  /// of the outer and Richardson iterations (0: the scalar flux only; -1:
  /// every moment). The tests are relative L2 changes (the solver stores the
  /// moments weighted, z = L^T phi / sqrt(du): mass Cholesky factor in space,
  /// per unit lethargy in energy, so their Euclidean norm is the L2 norm).
  /// GMRES always converges its whole unknown.
  int64_t convergence_order = -1;
  /// Also require the lagged face traces (reflective faces, cycle-broken
  /// interfaces) to change by less than the tolerance, relative to their own
  /// L2 norm (face mass, quadrature weights in angle, lethargy in energy):
  /// the change tested is max(moments, traces). GMRES always carries them in
  /// its unknown. Off by default: under sampled transport the traces are
  /// evaluated from the low-rank flux, whose accuracy is controlled in the
  /// volume L2 norm, not on faces, so their change stalls above the tolerance
  /// (2026-12-19: a reflective cross case at 5e-4 for 300 outers, 1.8e5 sweep
  /// equivalents, against 2 outers with the moments alone).
  bool converge_traces = false;
  /// Faces whose upwind integral is below this fraction of the face area
  /// carry no sweep dependency for a direction.
  double face_weight_tol = 1e-12;
  /// Print iteration progress.
  bool verbose = true;
  /// With verbose, also print the within-group-set iterations (residual,
  /// group set, elapsed time) once at least this many seconds passed since
  /// the last progress line (0: every iteration, < 0: never). Also prints
  /// the memory held by the solver after setup.
  double progress_seconds = 30.0;
  /// Transport solve of every sweep.
  TransportSolve transport = TransportSolve::EXACT;
  /// Options of the TT-cross (TransportSolve::CROSS).
  cross::CrossConfig cross;
  /// Options of the greedy Galerkin sampler (TransportSolve::GALERKIN).
  galerkin::GalerkinConfig galerkin;
  /// How the solver drives each sampled (CROSS or GALERKIN) transport solve.
  /// Its accuracy is tol_min = sampling_inner_factor times the within-group-set
  /// tolerance; with sampling_relax, GMRES relaxes each product's accuracy as
  /// the residual drops, tol_k = min(sampling_max_tol, tol_min / max(r_k,
  /// tol_min)), r_k the relative residual (Simoncini and Szyld, SISC 25, 2003),
  /// and Richardson asks each sweep for tol_k = min(sampling_max_tol,
  /// max(tol_min, sampling_inner_factor delta_{k-1})), delta_{k-1} the last
  /// relative change of the set's moments (sampling_max_tol at the first).
  double sampling_inner_factor = 0.1;
  /// Off by default (2026-12-23): every sampled solve at tol_min, as the
  /// studies run it.
  bool sampling_relax = false;
  double sampling_max_tol = 1e-2;
  /// Intra-op threads of a sampler's linear algebra, capped by num_threads
  /// (<= 0: num_threads). Its matrices are small (ranks times the fiber
  /// length), so many threads cost more in synchronization than they save:
  /// 64 threads made a Big Ten cross about 40 times slower than 16.
  /// (The sampling_* knobs were cross_* before GALERKIN.)
  int64_t sampling_threads = 16;
  /// Sampled transport (CROSS, GALERKIN): after the outer iteration, one
  /// exact transport solve of every group set at the converged sources (one
  /// full sweep). Its moments and traces replace the sampler's, and the
  /// scalar-flux change (and the change in k) is reported as the
  /// certification error. The only check that sees every (direction, group)
  /// pair; off by default. The angular flux does not follow it: the
  /// samplers' kept low-rank flux (store_angular_flux or keep_angular_flux)
  /// is the one from before it, so get_angular_flux() differs from the
  /// certified moments by the certification error.
  bool certify = false;
  /// CROSS, GALERKIN: stop the solve with an error when a sampled transport
  /// solve ends without meeting its tolerance (the cross out of passes,
  /// CrossConfig::max_sweeps, or stalled), instead of using its unconverged
  /// approximation. An unconverged approximation is as far off as the pass
  /// budget left it, so the iteration around it stalls at that error. On by
  /// default since 2026-12-24; off uses the approximation (its
  /// RunRecord::converged false).
  bool stop_on_sampler_failure = true;
  /// One thread and no cross-rank traces: run the full sweep's chunks in a
  /// fixed order (one task) instead of through the task graph, so the
  /// moments are added in a fixed order and the sweep is reproducible
  /// bitwise run to run. Under the graph the order follows task completion,
  /// which on a loaded machine varies (~1e-16 relative: round-off, either
  /// result equally valid). Costs ~6 % on the FDG lattice (k = 4: 15.4 s
  /// against 14.5 s), so off by default; on for bitwise-identical reruns.
  bool reproducible = false;
};

} // namespace ttnte::sweep
