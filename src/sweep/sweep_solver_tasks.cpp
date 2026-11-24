// SweepSolver: Sweep tasks, fiber sweeps and the cross transport.
#include "ttnte/sweep/sweep_driver.hpp"

namespace ttnte::sweep {

namespace {

// Default; CMake overrides it (TTNTE_FIBER_TASKS_PER_THREAD)
#ifndef TTNTE_FIBER_TASKS_PER_THREAD
#define TTNTE_FIBER_TASKS_PER_THREAD 4
#endif

/// Task families a fiber request is split into, per thread.
constexpr int64_t TASKS_PER_THREAD = TTNTE_FIBER_TASKS_PER_THREAD;

} // namespace

const torch::Tensor& SweepSolver::delayed_buffer(
  const DelayedBlock& blk, bool current) const
{
  const auto& P = patches_[blk.local];
  if (blk.ghost)
    return current ? P.ghost_current[blk.face] : P.ghost_previous[blk.face];
  return current ? P.trace_current[blk.face] : P.trace_previous[blk.face];
}

FaceInflow SweepSolver::face_inflow(
  const AngleSet& set, size_t local, size_t f) const
{
  const auto& P = patches_[local];
  const auto& link = P.links[f];
  FaceInflow in;
  if (link.type == physics::BoundaryType::INTERNAL) {
    const EdgeState state = link.is_first ? set.backward[link.interface]
                                          : set.forward[link.interface];
    if (state == EdgeState::NONE)
      return in;
    return internal_inflow(local, f, state == EdgeState::DEPENDENCY);
  } else if (link.type == physics::BoundaryType::REFLECTIVE) {
    // Reflected directions belong to other angle sets: lag them
    in.kind = FaceInflow::Kind::REFLECTIVE;
    in.trace = P.trace_previous[f].template data_ptr<double>();
    in.source_face_dofs = P.trace_previous[f].size(2);
    in.reflected = link.reflected.template data_ptr<int64_t>();
    in.albedo = link.albedo;
  }
  return in;
}

FaceInflow SweepSolver::internal_inflow(
  size_t local, size_t f, bool current) const
{
  const auto& P = patches_[local];
  const auto& link = P.links[f];
  FaceInflow in;
  {
    const auto& buffer =
      link.remote_rank >= 0
        ? (current ? P.ghost_current[f] : P.ghost_previous[f])
        : (current
              ? patches_[link.neighbor].trace_current[link.neighbor_face]
              : patches_[link.neighbor].trace_previous[link.neighbor_face]);
    in.kind = FaceInflow::Kind::NEIGHBOR;
    in.trace = buffer.template data_ptr<double>();
    in.source_face_dofs = buffer.size(2);
    if (link.coupling_q.defined()) {
      in.num_coupling_pairs = link.coupling_q.numel();
      in.coupling_q = link.coupling_q.template data_ptr<int64_t>();
      in.coupling_a = link.coupling_a.template data_ptr<int64_t>();
      in.coupling_b = link.coupling_b.template data_ptr<int64_t>();
      in.coupling_val = link.coupling_val.template data_ptr<double>();
    } else {
      in.trace_map = link.trace_map.template data_ptr<int64_t>();
    }
  }
  return in;
}

const std::vector<size_t>& SweepSolver::chunk_order(size_t set)
{
  if (chunk_orders_.size() <= set)
    chunk_orders_.resize(schedules_.size());
  auto& order = chunk_orders_[set];
  const auto& chunks = schedules_[set];
  if (!order.empty() || chunks.empty())
    return order;
  // Kahn: a chunk is ready once every upstream chunk is placed
  const size_t n = chunks.size();
  std::vector<int64_t> waiting(n, 0);
  std::vector<std::vector<size_t>> downstream(n);
  for (size_t c = 0; c < n; c++)
    for (int64_t u : chunks[c].upstream) {
      waiting[c]++;
      downstream[static_cast<size_t>(u)].push_back(c);
    }
  for (size_t c = 0; c < n; c++)
    if (waiting[c] == 0)
      order.push_back(c);
  for (size_t i = 0; i < order.size(); i++)
    for (size_t c : downstream[order[i]])
      if (--waiting[c] == 0)
        order.push_back(c);
  if (order.size() != n)
    throw utils::runtime_error(ctx("chunk_order"), "Cyclic chunk schedule");
  return order;
}

void SweepSolver::build_unit_templates()
{
  chunk_orders_.clear();
  unit_templates_.assign(patches_.size(), UnitTemplate {});
  for (size_t local = 0; local < patches_.size(); local++) {
    auto& P = patches_[local];
    auto& T = unit_templates_[local];
    auto& unit = T.unit;
    unit.disc = P.disc.get();
    unit.kronecker = P.kronecker.get();
    unit.extruded = P.extruded.get();
    unit.iterative = P.iterative.get();
    unit.sigma_t = P.sigma_t.template data_ptr<double>();
    unit.source_moments = P.source_moments.template data_ptr<double>();
    T.num_faces = static_cast<int64_t>(P.links.size());
    for (size_t f = 0; f < P.links.size(); f++) {
      const auto& link = P.links[f];
      unit.trace_out[f] = link.has_buffer
                            ? P.trace_current[f].template data_ptr<double>()
                            : nullptr;
      if (link.type == physics::BoundaryType::INTERNAL) {
        T.internal[f] = 1;
        T.interface[f] = link.interface;
        T.is_first[f] = link.is_first ? 1 : 0;
        const bool remote = link.remote_rank >= 0;
        const auto& cur =
          remote ? P.ghost_current[f]
                 : patches_[link.neighbor].trace_current[link.neighbor_face];
        const auto& prev =
          remote ? P.ghost_previous[f]
                 : patches_[link.neighbor].trace_previous[link.neighbor_face];
        if ((T.has_current[f] = cur.defined()))
          unit.inflow[f] = internal_inflow(local, f, true);
        if ((T.has_previous[f] = prev.defined()))
          T.previous[f] = prev.template data_ptr<double>();
      } else if (link.type == physics::BoundaryType::REFLECTIVE) {
        // The same for every set (face_inflow())
        unit.inflow[f] = face_inflow(graph_->angle_sets()[0], local, f);
      }
    }
    if (P.factors.defined()) {
      T.factors = P.factors.template data_ptr<double>();
      T.factor_pivots = P.factor_pivots.template data_ptr<int64_t>();
      T.factor_ready = P.factor_ready.data();
    }
  }
}

SweepBlock SweepSolver::make_block(const std::vector<int64_t>& directions,
  const std::vector<int64_t>& groups) const
{
  SweepBlock block;
  block.directions = directions.data();
  block.num_block_directions = static_cast<int64_t>(directions.size());
  block.groups = groups.data();
  block.num_block_groups = static_cast<int64_t>(groups.size());
  block.num_directions = omega_.size(0);
  block.num_groups = num_groups_;
  block.num_moments = harmonics_.size(1);
  block.omega = omega_.template data_ptr<double>();
  block.harmonics = harmonics_.template data_ptr<double>();
  block.weighted_harmonics = weighted_harmonics_.template data_ptr<double>();
  block.solver = config_.local_solver;
  return block;
}

double SweepSolver::store_sampled_angular_flux()
{
  if (!config_.store_angular_flux || !sampled_transport())
    return 0.0;
  // Each set's sampler holds the flux of its last transport solve (the one
  // the per-solve evaluation used to leave in psi). Evaluated at every
  // direction and dof on the samplers' threads, as in sampled_group_set
  auto t0 = std::chrono::steady_clock::now();
  const int64_t solver_threads = std::max<int64_t>(1, config_.num_threads);
  ThreadCountGuard threads(
    config_.sampling_threads > 0
      ? std::min(config_.sampling_threads, solver_threads)
      : solver_threads);
  for (size_t s = 0; s < samplers_.size(); s++) {
    const auto group_index = torch::tensor(group_indices_[s], torch::kInt64);
    for (size_t i = 0; i < patches_.size(); i++)
      patches_[i].psi.index_copy_(1, group_index, sampled_patch_psi(s, i));
  }
  const double seconds =
    std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
      .count();
  sampling_timings_["angular_flux"] += seconds;
  return seconds;
}

torch::Tensor SweepSolver::sampled_patch_psi(size_t s, size_t local) const
{
  std::vector<int64_t> dirs(omega_.size(0)), groups(group_indices_[s].size()),
    space(patches_[local].disc->num_dofs());
  std::iota(dirs.begin(), dirs.end(), 0);
  std::iota(groups.begin(), groups.end(), 0);
  std::iota(space.begin(), space.end(), fiber_offsets_[local]);
  return samplers_[s]->evaluate(dirs, groups, space);
}

UnitSweep SweepSolver::make_unit(const AngleSet& set, int64_t local) const
{
  // From the template: only the INTERNAL faces depend on the set (their
  // edge state picks the neighbor's current or previous traces, or none)
  const auto& T = unit_templates_[local];
  UnitSweep unit = T.unit;
  for (int64_t f = 0; f < T.num_faces; f++) {
    if (!T.internal[f])
      continue;
    const EdgeState state = T.is_first[f] ? set.backward[T.interface[f]]
                                          : set.forward[T.interface[f]];
    if (state == EdgeState::NONE) {
      unit.inflow[f] = FaceInflow {};
      continue;
    }
    const bool current = state == EdgeState::DEPENDENCY;
    if (!(current ? T.has_current[f] : T.has_previous[f]))
      // No such buffer: as before (throws)
      unit.inflow[f] = face_inflow(set, static_cast<size_t>(local), f);
    else if (!current)
      unit.inflow[f].trace = T.previous[f]; // same layout as the current
  }
  return unit;
}

void SweepSolver::use_factor_cache(int64_t local, UnitSweep& unit) const
{
  const auto& T = unit_templates_[local];
  if (!T.factors)
    return;
  unit.factors = T.factors;
  unit.factor_pivots = T.factor_pivots;
  unit.factor_ready = T.factor_ready;
}

void SweepSolver::run_chunk(size_t block_index, size_t group_set, size_t c)
{
  thread_local std::vector<double> moments;

  const auto& blk = direction_blocks_[block_index];
  const auto& set = graph_->angle_sets()[blk.set];
  const auto& groups = group_indices_[group_set];
  const int64_t M = harmonics_.size(1);
  const int64_t ng = static_cast<int64_t>(groups.size());
  const auto block = make_block(blk.directions, groups);

  for (int64_t local : schedules_[blk.set][c].units) {
    auto& P = patches_[local];
    const int64_t N = P.disc->num_dofs();
    auto unit = make_unit(set, local);
    unit.psi = P.psi.defined() ? P.psi.template data_ptr<double>() : nullptr;
    use_factor_cache(local, unit);
    moments.assign(static_cast<size_t>(M * ng * N), 0.0);
    unit.moments = moments.data();

    sweep_unit(unit, block, workspace());

    // Reduce this task's moment contribution (angle sets run concurrently)
    std::lock_guard<std::mutex> lock(*P.mutex);
    double* dst = P.moments_next.template data_ptr<double>();
    for (int64_t m = 0; m < M; m++) {
      for (int64_t bg = 0; bg < ng; bg++) {
        const double* src = moments.data() + (m * ng + bg) * N;
        double* out = dst + (m * num_groups_ + groups[bg]) * N;
        for (int64_t v = 0; v < N; v++)
          out[v] += src[v];
      }
    }
  }
}

void SweepSolver::run_fiber_chunk(size_t t, size_t c, double* out)
{
  const auto& task = fiber_tasks_[t];
  const auto& set = graph_->angle_sets()[task.set];
  const auto block = make_block(task.directions, task.groups);

  for (int64_t local : schedules_[task.set][c].units) {
    auto unit = make_unit(set, local);
    use_factor_cache(local, unit);
    unit.fibers = out + fiber_offsets_[local];
    unit.fiber_slot = task.slots.data();
    unit.fiber_stride = fiber_length_;
    sweep_unit(unit, block, workspace());
  }
}

void SweepSolver::transport_residual(int64_t direction,
  const std::vector<int64_t>& groups, const double* x, double* r) const
{
  const int64_t num_directions = omega_.size(0);
  if (direction < 0 || direction >= num_directions)
    throw utils::runtime_error(
      ctx("transport_residual"), "Direction out of range");
  std::vector<uint8_t> seen(num_groups_, 0);
  for (int64_t g : groups) {
    if (g < 0 || g >= num_groups_ || seen[g]++)
      throw utils::runtime_error(
        ctx("transport_residual"), "Groups must be distinct and in range");
  }
  const int64_t ng = static_cast<int64_t>(groups.size());
  const int64_t d = direction;
  const auto& set =
    graph_
      ->angle_sets()[graph_->direction_set().template data_ptr<int64_t>()[d]];
  const std::vector<int64_t> dirs {d};
  const auto block = make_block(dirs, groups);
  auto& ws = workspace();
  thread_local std::vector<double> gathered;

  for (size_t local = 0; local < patches_.size(); local++) {
    const auto unit = make_unit(set, static_cast<int64_t>(local));
    const auto upstream = gather_upwind(set, local, ng, x, gathered);
    // The unit's slice of x and r; its groups stay fiber_length_ apart
    unit_residual(unit, block, fiber_at(x, 0, local), fiber_length_, upstream,
      fiber_at(r, 0, local), ws);
  }
}

std::array<const double*, MAX_FACES> SweepSolver::gather_upwind(
  const AngleSet& set, size_t local, int64_t ng, const double* x,
  std::vector<double>& buffer) const
{
  // The DEPENDENCY faces, their upwind unit's face, and where its values go
  struct Upwind {
    size_t face;
    const FaceGeometry* upwind_face;
    int64_t neighbor;
    size_t offset;
  };
  const auto& P = patches_[local];
  std::vector<Upwind> faces;
  size_t total = 0;
  for (size_t f = 0; f < P.links.size(); f++) {
    const auto& link = P.links[f];
    if (link.type != physics::BoundaryType::INTERNAL)
      continue;
    const EdgeState state = link.is_first ? set.backward[link.interface]
                                          : set.forward[link.interface];
    if (state != EdgeState::DEPENDENCY)
      continue;
    if (link.remote_rank >= 0)
      throw utils::runtime_error(
        ctx("gather_upwind"), "An upwind neighbor is on another rank");
    const auto& face =
      patches_[link.neighbor].disc->faces()[link.neighbor_face];
    faces.push_back({f, &face, link.neighbor, total});
    total += static_cast<size_t>(ng * face.num_dofs());
  }

  // (ng, Nf) per face: the upwind unit's x at its face dofs, in the order
  // its sweep writes them to the trace buffer
  buffer.resize(total);
  std::array<const double*, MAX_FACES> upstream {};
  for (const auto& u : faces) {
    const int64_t Nf = u.upwind_face->num_dofs();
    const int64_t* dofs = u.upwind_face->dofs.template data_ptr<int64_t>();
    double* dst = buffer.data() + u.offset;
    for (int64_t bg = 0; bg < ng; bg++) {
      const double* src = fiber_at(x, bg, u.neighbor);
      for (int64_t k = 0; k < Nf; k++)
        dst[bg * Nf + k] = src[dofs[k]];
    }
    upstream[u.face] = dst;
  }
  return upstream;
}

void SweepSolver::sampled_group_set(size_t s)
{
  // The sampler's stand-in for one transport sweep of group set s: build a
  // low-rank psi of the set's groups from sampled fibers (the sources and
  // traces were set by the caller), then produce from it everything an
  // exact sweep would leave behind: the moments, the lagged traces and,
  // if stored, psi. Groups are local to the set inside the sampler
  // (0..ng-1) and global (groups[bg]) in the solver's buffers.
  auto& sampler = *samplers_[s];
  const auto& groups = group_indices_[s];
  const int64_t ng = static_cast<int64_t>(groups.size());
  const int64_t G = num_groups_;

  // Tolerance: sampling_tol_ when the within-set solver set one for this
  // transport solve (relaxed inexact-Krylov products with sampling_relax, the
  // correction form's tol_min), else the sampler's fixed config tol
  const double fixed = config_.transport == TransportSolve::GALERKIN
                         ? config_.galerkin.tol
                         : config_.cross.tol;
  sampler.set_tolerance(sampling_tol_ > 0 ? sampling_tol_ : fixed);
  sampler.set_stop_tolerance(stop_tol_);
  // The sampler's linear algebra runs on at most sampling_threads threads (its
  // matrices are small; more threads cost more in synchronization). The
  // fiber sweeps it requests still use the solver's task pool
  const int64_t solver_threads = std::max<int64_t>(1, config_.num_threads);
  std::optional<ThreadCountGuard> threads(
    std::in_place, config_.sampling_threads > 0
                     ? std::min(config_.sampling_threads, solver_threads)
                     : solver_threads);
  // Run until its stopping test accepts; every fiber it needs is swept
  // through the sweep callback (sweep_fibers)
  sampler.run();

  auto t0 = std::chrono::steady_clock::now();
  auto lap = [&](const char* phase) {
    const auto now = std::chrono::steady_clock::now();
    sampling_timings_[phase] += std::chrono::duration<double>(now - t0).count();
    t0 = now;
  };
  // 1. Moments: (M, ng, fiber_length) from the low-rank flux. Scatter each
  // patch's segment of the fiber into its global groups of moments_next, which
  // the within-set iteration reads as this transport solve's result
  auto moments = sampler.moments();
  const int64_t M = moments.size(0);
  const double* mom = moments.template data_ptr<double>();
  std::vector<int64_t> local_groups(ng);
  std::iota(local_groups.begin(), local_groups.end(), 0);
  for (size_t i = 0; i < patches_.size(); i++) {
    auto& P = patches_[i];
    const int64_t N = P.disc->num_dofs();
    double* dst = P.moments_next.template data_ptr<double>();
    for (int64_t m = 0; m < M; m++)
      for (int64_t bg = 0; bg < ng; bg++) {
        const double* src =
          mom + (m * ng + bg) * fiber_length_ + fiber_offsets_[i];
        std::copy(src, src + N, dst + (m * G + groups[bg]) * N);
      }
  }
  lap("moments");

  // 2. Lagged traces. The next transport solve reads every lagged edge
  // (cycle breaks, reflective faces) from the trace buffers at all of the
  // edge's directions, but the fiber sweeps only wrote the pairs the cross
  // sampled. So each delayed block (unit, face, directions) is evaluated
  // from the low-rank flux at the face's dofs and written into its current
  // buffer, at the set's groups only (other sets' traces are left alone). One
  // lagged block per task (each writes its own directions' rows); the
  // contractions inside run serially, nested in the parallel region
  at::parallel_for(
    0, static_cast<int64_t>(delayed_.size()), 1, [&](int64_t b0, int64_t b1) {
      for (int64_t b = b0; b < b1; b++) {
        const auto& blk = delayed_[b];
        const auto& face = patches_[blk.local].disc->faces()[blk.face];
        const int64_t Nf = face.num_dofs();
        auto dofs = (face.dofs + fiber_offsets_[blk.local]).contiguous();
        std::vector<int64_t> space(dofs.template data_ptr<int64_t>(),
          dofs.template data_ptr<int64_t>() + Nf);
        auto values = sampler.evaluate(blk.directions, local_groups, space);
        const double* v = values.template data_ptr<double>();
        double* buf = delayed_buffer(blk, true).template data_ptr<double>();
        for (size_t i = 0; i < blk.directions.size(); i++)
          for (int64_t bg = 0; bg < ng; bg++)
            std::copy(v + (i * ng + bg) * Nf, v + (i * ng + bg + 1) * Nf,
              buf + (blk.directions[i] * G + groups[bg]) * Nf);
      }
    });
  lap("traces");
  // The iteration has what it needs (moments, traces): the sampler may now
  // compress the flux it keeps or stores (GALERKIN: svd_tol)
  sampler.compress();
  // (The stored angular flux, if any, is evaluated once after the outer
  // iteration: store_sampled_angular_flux)

  // Restore torch's thread count before the bookkeeping
  threads.reset();

  // Per-transport-solve record (the sampler's own record type). A full
  // sweep of this set would be Nd * ng fibers, so the solve counts
  // fibers / (Nd * G) sweep equivalents of the whole problem
  sampling_records_.push_back(sampler.record());
  sampling_seconds_ += sampler.seconds();
  sampling_sweep_seconds_ += sampler.sweep_seconds();
  group_set_sweeps_++;
  equivalent_sweeps_ += static_cast<double>(sampler.num_fibers()) /
                        static_cast<double>(omega_.size(0) * G);
}

void SweepSolver::transport_group_set(size_t s)
{
  if (sampled_transport())
    sampled_group_set(s);
  else
    sweep_group_set(s);
}

void SweepSolver::parallel_for(
  int64_t n, const std::function<void(int64_t)>& fn)
{
  if (!range_dag_ || n < 2) {
    for (int64_t i = 0; i < n; i++)
      fn(i);
    return;
  }
  range_fn_ = &fn;
  range_size_ = n;
  // Cleared on the way out, also when a task throws
  struct Clear {
    const std::function<void(int64_t)>*& fn;
    ~Clear() { fn = nullptr; }
  } clear {range_fn_};
  range_dag_->reset();
  scheduler_->execute(*range_dag_, task::ExecutionMode::PUSH);
}

void SweepSolver::sweep_group_set(size_t s)
{
  // The exact transport solve of group set s: one full sweep of every
  // direction at the set's groups, against the source moments and lagged
  // traces the caller set. It leaves the set's new moments in moments_next
  // and its outgoing traces in trace_current (psi too, if stored); the
  // caller decides whether to commit them (commit_group_set).
  const auto& groups = group_indices_[s];
  const int64_t M = harmonics_.size(1);

  // The sweep tasks ADD their moment contributions (direction blocks of
  // every angle set reduce into the same patch under its mutex), so zero
  // the set's slice of moments_next first. Other sets' groups are left
  // as they are
  for_each_patch([&](PatchState& P) {
    const int64_t N = P.disc->num_dofs();
    double* m = P.moments_next.template data_ptr<double>();
    for (int64_t k = 0; k < M; k++)
      for (int64_t g : groups)
        std::fill(m + (k * num_groups_ + g) * N,
          m + (k * num_groups_ + g + 1) * N, 0.0);
  });

  // Run the set's DAG, built once in setup: one copy of each angle set's
  // chunk schedule per direction block (run_chunk), plus the MPI trace
  // exchange tasks. reset() puts every task back to WAITING so the same
  // graph runs again
  auto t0 = std::chrono::steady_clock::now();
  bool exchanges = false;
  for (size_t a = 0; a < recvs_.size(); a++)
    exchanges = exchanges || !recvs_[a].empty() || !sends_[a].empty();
  if (config_.reproducible && config_.num_threads <= 1 && !exchanges) {
    // One thread, no cross-rank traces: every direction block's chunks in
    // a fixed topological order of its schedule, as sweep_fibers() does.
    // The tasks add their moments into moments_next in completion order,
    // which under the scheduler depends on timing (a loaded machine gave
    // results differing by ~1e-16 run to run); here the order is fixed, so
    // the sweep is reproducible bitwise. The loop is one task of the
    // scheduler's pool: on the calling (Python) thread the same loop took
    // 16.8 s against the scheduler's 14.6 s (k = 4 lattice), on a pool
    // thread as fast
    if (serial_dags_.size() < group_indices_.size())
      serial_dags_.resize(group_indices_.size());
    auto& serial = serial_dags_[s];
    if (!serial) {
      for (size_t b = 0; b < direction_blocks_.size(); b++)
        chunk_order(direction_blocks_[b].set); // cached before the task
      serial = std::make_unique<task::TaskGraph>();
      auto* task = serial->create_task(
        task::DeviceTarget::CPU_ASYNC, "sweep_serial_g" + std::to_string(s));
      task->set_payload([this, s]() {
        for (size_t b = 0; b < direction_blocks_.size(); b++) {
          for (size_t c : chunk_orders_[direction_blocks_[b].set]) {
            auto tc = std::chrono::steady_clock::now();
            run_chunk(b, s, c);
            task_nanoseconds_ +=
              std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - tc)
                .count();
          }
        }
        return task::TaskStatus::COMPLETED;
      });
    }
    serial->reset();
    scheduler_->execute(*serial, task::ExecutionMode::PUSH);
  } else {
    dags_[s]->reset();
    scheduler_->execute(*dags_[s], task::ExecutionMode::PUSH);
  }
  dag_nanoseconds_ += std::chrono::duration_cast<std::chrono::nanoseconds>(
    std::chrono::steady_clock::now() - t0)
                        .count();

  // One transport solve, |set| / G sweeps of the whole problem
  group_set_sweeps_++;
  equivalent_sweeps_ +=
    static_cast<double>(groups.size()) / static_cast<double>(num_groups_);
}

void SweepSolver::sweep_fibers(
  const std::vector<FiberBlock>& blocks, double* out, const FiberDone& done)
{
  // Fills one row of `out` per requested (direction, group) pair: the
  // angular flux of that pair over the whole local space (the patches'
  // dofs end to end at fiber_offsets_), swept against the current sources
  // and traces. Rows are in request order: block by block, direction-major,
  // then group. Only the requested pairs are swept and no moments or psi
  // are written, so the cross gets exact samples without a full sweep.
  if (!is_setup_)
    throw utils::runtime_error(ctx("sweep_fibers"), "Call setup() first");
  // TODO: exchange tasks for multi-rank fiber sweeps
  if (comm_.size() > 1)
    throw utils::runtime_error(
      ctx("sweep_fibers"), "Fiber sweeps are serial in space for now");
  const auto& direction_set = graph_->direction_set();
  const int64_t* set_of = direction_set.template data_ptr<int64_t>();
  const int64_t num_sets = static_cast<int64_t>(graph_->angle_sets().size());
  const int64_t per = config_.directions_per_task;

  // A run is a slice of one request block's directions that share an angle
  // set (and so one upwind schedule), at most directions_per_task long.
  // rows[i] is the output row of directions[i] at the block's first group;
  // group bg of that direction is row rows[i] + bg
  struct DirectionRun {
    size_t block;
    size_t set;
    std::vector<int64_t> directions;
    std::vector<int64_t> rows;
  };
  std::vector<DirectionRun> runs;
  // Flags of the pairs seen so far, to reject repeats
  std::vector<uint8_t> requested(omega_.size(0) * num_groups_, 0);
  // First output row of the current block (the total fiber count at the end)
  int64_t offset = 0;

  // 1. Split each block's directions by angle set, then into runs
  for (size_t k = 0; k < blocks.size(); k++) {
    const auto& blk = blocks[k];
    const int64_t ng = static_cast<int64_t>(blk.groups.size());
    // Bucket the block's directions (and their first rows) by angle set
    std::vector<std::vector<int64_t>> by_set(num_sets), rows(num_sets);
    for (size_t i = 0; i < blk.directions.size(); i++) {
      const int64_t d = blk.directions[i];
      if (d < 0 || d >= omega_.size(0))
        throw utils::runtime_error(
          ctx("sweep_fibers"), "Direction out of range");
      by_set[set_of[d]].push_back(d);
      rows[set_of[d]].push_back(offset + static_cast<int64_t>(i) * ng);
    }
    // Cut each set's bucket into runs of at most directions_per_task
    // (<= 0: the whole bucket)
    for (int64_t a = 0; a < num_sets; a++) {
      const int64_t n = static_cast<int64_t>(by_set[a].size());
      const int64_t step = per > 0 ? per : std::max<int64_t>(n, 1);
      for (int64_t i0 = 0; i0 < n; i0 += step) {
        const int64_t i1 = std::min(i0 + step, n);
        runs.push_back({k, static_cast<size_t>(a),
          {by_set[a].begin() + i0, by_set[a].begin() + i1},
          {rows[a].begin() + i0, rows[a].begin() + i1}});
      }
    }
    for (int64_t g : blk.groups)
      if (g < 0 || g >= num_groups_)
        throw utils::runtime_error(ctx("sweep_fibers"), "Group out of range");
    // A repeated pair would race on its traces and factor-cache slot
    for (int64_t d : blk.directions)
      for (int64_t g : blk.groups) {
        auto& flag = requested[d * num_groups_ + g];
        if (flag)
          throw utils::runtime_error(ctx("sweep_fibers"),
            "Pair (direction " + std::to_string(d) + ", group " +
              std::to_string(g) + ") requested twice");
        flag = 1;
      }
    offset += static_cast<int64_t>(blk.directions.size()) * ng;
  }
  // 2. Split each run's groups into pieces so the request exposes about
  // TASKS_PER_THREAD task families per thread (a cross request can be a
  // few directions, too few families by direction alone). Each piece is a
  // FiberTask; slots[i] is the row of directions[i] at the piece's first
  // group, so the kernel writes (i, bg) to row slots[i] + bg
  const int64_t threads = std::max<int64_t>(1, config_.num_threads);
  // Pieces per run: ceil(TASKS_PER_THREAD * threads / #runs)
  const int64_t wanted =
    (TASKS_PER_THREAD * threads + static_cast<int64_t>(runs.size()) - 1) /
    std::max<int64_t>(1, runs.size());
  fiber_tasks_.clear();
  for (const auto& run : runs) {
    const auto& groups = blocks[run.block].groups;
    const int64_t ng = static_cast<int64_t>(groups.size());
    // At least one group per piece
    const int64_t parts =
      std::clamp<int64_t>(wanted, 1, std::max<int64_t>(ng, 1));
    for (int64_t p = 0; p < parts; p++) {
      const int64_t g0 = p * ng / parts, g1 = (p + 1) * ng / parts;
      if (g0 == g1)
        continue;
      FiberTask task;
      task.set = run.set;
      task.directions = run.directions;
      task.groups.assign(groups.begin() + g0, groups.begin() + g1);
      for (int64_t row : run.rows)
        task.slots.push_back(row + g0);
      fiber_tasks_.push_back(std::move(task));
    }
  }

  // One thread: no task graph. Each family's chunks in a topological order
  // of its schedule, then its `done`: the same work per unit in a valid
  // upwind order (bitwise the same fibers), without building and scheduling
  // one task per chunk (on many small chunks, e.g. FDG, a sizable part of a
  // one-direction request)
  if (config_.num_threads <= 1) {
    auto t0 = std::chrono::steady_clock::now();
    for (size_t t = 0; t < fiber_tasks_.size(); t++) {
      for (size_t c : chunk_order(fiber_tasks_[t].set))
        run_fiber_chunk(t, c, out);
      if (done) {
        const auto& task = fiber_tasks_[t];
        const int64_t ng = static_cast<int64_t>(task.groups.size());
        for (int64_t slot : task.slots)
          done(slot, ng);
      }
    }
    dag_nanoseconds_ += std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::steady_clock::now() - t0)
                          .count();
    num_fibers_ += offset;
    return;
  }

  // 3. One copy of the angle set's chunk schedule per fiber task (a task
  // family): one task per chunk with the schedule's upwind edges, the body
  // sweeping the family's directions and groups through that chunk's
  // units. Families share no edges, so they all run concurrently; within a
  // family a chunk waits for its upstream chunks' traces
  task::TaskGraph dag;
  for (size_t t = 0; t < fiber_tasks_.size(); t++) {
    const auto& chunks = schedules_[fiber_tasks_[t].set];
    auto tasks =
      add_chunk_tasks(dag, fiber_tasks_[t].set, "fiber_t" + std::to_string(t),
        [this, t, out](size_t c) { run_fiber_chunk(t, c, out); });
    if (done) {
      // The family's fibers are finished once its last chunks (those no
      // other chunk depends on) are: hand their rows to `done` from a task
      std::vector<uint8_t> feeds(chunks.size(), 0);
      for (size_t c = 0; c < chunks.size(); c++)
        for (int64_t u : chunks[c].upstream)
          feeds[u] = 1;
      auto* fin = dag.create_task(
        task::DeviceTarget::CPU_ASYNC, "fiber_t" + std::to_string(t) + "_done");
      fin->set_payload([this, t, &done]() {
        const auto& task = fiber_tasks_[t];
        const int64_t ng = static_cast<int64_t>(task.groups.size());
        for (int64_t slot : task.slots)
          done(slot, ng);
        return task::TaskStatus::COMPLETED;
      });
      for (size_t c = 0; c < chunks.size(); c++)
        if (!feeds[c])
          fin->add_dependency(tasks[c]);
    }
  }
  // 4. Run: the tasks are the parallelism, so torch inside them (e.g. the
  // `done` callback's linear algebra) is serial while the DAG runs
  ThreadCountGuard serial_torch(config_.num_threads > 1 ? 1 : 0);
  auto t0 = std::chrono::steady_clock::now();
  scheduler_->execute(dag, task::ExecutionMode::PUSH);
  dag_nanoseconds_ += std::chrono::duration_cast<std::chrono::nanoseconds>(
    std::chrono::steady_clock::now() - t0)
                        .count();
  // Fibers swept, the cross's cost measure (sweep equivalents)
  num_fibers_ += offset;
}

void SweepSolver::sweep()
{
  if (!is_setup_)
    throw utils::runtime_error(ctx("sweep"), "Call setup() first");
  for_each_patch([](PatchState& P) { P.pass_moments.copy_(P.moments); });
  for (size_t s = 0; s < group_indices_.size(); s++) {
    compute_source(s, Within::MOMENTS, true, true);
    transport_group_set(s);
    commit_group_set(s);
  }
  // A step leaves the stored angular flux of its own transport solves
  store_sampled_angular_flux();
}

int64_t SweepSolver::num_tasks() const noexcept
{
  int64_t n = 0;
  for (const auto& dag : dags_)
    n += static_cast<int64_t>(dag->size());
  return n;
}

} // namespace ttnte::sweep
