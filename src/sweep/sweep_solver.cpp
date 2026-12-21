// SweepSolver: Outer iterations, certification, solutions and diagnostics.
#include "ttnte/sweep/sweep_driver.hpp"

namespace ttnte::sweep {

namespace {

/// Relative accuracy of the TT a Solution stores each patch's flux in.
constexpr double SOLUTION_TT_EPS = 1e-14;
/// Largest spectral-radius estimate used by rho_safety (the target stays
/// positive).
constexpr double RHO_CAP = 0.999;
// rho_safety's window: rho_estimate() (sweep_solver_weights.cpp)

} // namespace

typename SweepSolver::Solution::Ptr SweepSolver::make_solution(
  bool angular) const
{
  auto solution = Solution::create(
    serial_ ? parallel::Communicator::self() : parallel::Communicator::world(),
    mesh_, qset_, xs_server_, physics::DGTransportAssemblerConfig(),
    eigenvalue_mode_ ? std::optional<double>(k_) : std::nullopt, angular);
  solution->set_iteration_counts(
    static_cast<int>(num_iterations_), static_cast<int>(num_iterations_));
  if (angular && sampled_transport()) {
    // The samplers' own low-rank fluxes, one global State per group set
    // over every local patch's dofs (fiber order)
    std::vector<linalg::State> fields;
    for (size_t s = 0; s < samplers_.size(); s++) {
      if (!samplers_[s]->holds_flux())
        throw utils::runtime_error(ctx("make_solution"),
          "No low-rank flux held: set store_angular_flux (or the sampler's "
          "keep_angular_flux)");
      fields.push_back(samplers_[s]->flux_state());
    }
    std::vector<std::tuple<int64_t, int64_t, int64_t>> ranges;
    for (size_t i = 0; i < patches_.size(); i++)
      ranges.emplace_back(
        patches_[i].gid, fiber_offsets_[i], patches_[i].disc->num_dofs());
    solution->set_global_fields(std::move(fields), group_indices_, ranges);
    return solution;
  }
  for (size_t i = 0; i < patches_.size(); i++) {
    const auto& P = patches_[i];
    if (angular) {
      if (!P.psi.defined())
        throw utils::runtime_error(ctx("make_solution"),
          "The angular flux is only kept with store_angular_flux = true");
      // The full sweep's angular flux as it is: dense (a copy)
      solution->add_local_patch(P.gid, dense_patch_state(i, true));
    } else {
      solution->add_local_patch(
        P.gid, linalg::State(linalg::TTEngine::from_dense(
                 get_scalar_flux(P.gid), SOLUTION_TT_EPS)));
    }
  }
  return solution;
}

linalg::State SweepSolver::dense_patch_state(size_t local, bool copy) const
{
  using tensor::Index;
  const auto& P = patches_.at(local);
  const auto modes = angular_modes();
  tensor::Layout::Core angles {Index::polar(modes[0])};
  if (modes.size() > 1)
    angles.push_back(Index::azimuthal(modes[1]));
  tensor::Layout layout(
    {angles, {Index::energy(num_groups_)}, {Index::space(P.disc->num_dofs())}});
  // psi is (directions, groups, dofs), directions polar major (the TT core
  // order of angular_modes())
  return linalg::State(
    linalg::DenseEngine(copy ? P.psi.clone() : P.psi), std::move(layout));
}

double SweepSolver::fission_production() const
{
  double total = 0.0;
  for (const auto& P : patches_) {
    if (!P.fission.defined())
      continue;
    total +=
      transfer_total(P.disc->view(), P.fission.template data_ptr<double>(),
        num_groups_, P.moments.template data_ptr<double>(),
        P.weighted_basis_integral.template data_ptr<double>(), nullptr,
        energy_unweight_.data());
  }
  return global_sum(total);
}

void SweepSolver::update_fission_source()
{
  thread_local std::vector<double> scratch;
  std::vector<int64_t> all(num_groups_);
  std::iota(all.begin(), all.end(), 0);
  for (auto& P : patches_) {
    if (!P.fission.defined())
      continue;
    P.fission_source.zero_();
    transfer_source(P.disc->view(), P.fission.template data_ptr<double>(), 1,
      moment_order_raw_.data(), 1, num_groups_,
      P.moments.template data_ptr<double>(), 1.0 / k_, all.data(), num_groups_,
      nullptr, P.fission_source.template data_ptr<double>(), scratch,
      P.mass_factor.template data_ptr<double>(), P.mass_kd,
      energy_unweight_.data());
  }
}

void SweepSolver::certify()
{
  const auto t0 = std::chrono::steady_clock::now();
  const auto old = snapshot({}, false);
  if (eigenvalue_mode_)
    update_fission_source();
  for (size_t s = 0; s < group_indices_.size(); s++) {
    compute_source(s, Within::MOMENTS, true, false);
    sweep_group_set(s);
  }
  for (size_t s = 0; s < group_indices_.size(); s++)
    commit_group_set(s);
  certification_error_ = change(snapshot({}, false), old);
  if (eigenvalue_mode_) {
    const double k_new = fission_production();
    certification_k_change_ = std::abs(k_new - k_);
    k_ = k_new;
  }
  certification_seconds_ =
    std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
      .count();
}

void SweepSolver::outer_iterations(double k_tol)
{
  // Sweep tasks are the parallelism: torch inside them runs serially
  ThreadCountGuard threads(config_.num_threads > 1 ? 1 : 0);

  const bool verbose = config_.verbose && comm_.rank() == 0;
  auto start = std::chrono::steady_clock::now();
  solve_start_ = std::chrono::steady_clock::now();
  last_progress_ = solve_start_;
  double callback_seconds = 0.0;
  solve_seconds_ = 0.0;
  double previous_error = -1.0;
  if (eigenvalue_mode_) {
    // Normalize the initial flux to unit fission production with k = 1, so
    // the first iterate (fission source / k) has the scale of the warm
    // start; an initial k far from the eigenvalue makes a loosely solved
    // first inner (inner_forcing) meaningless.
    const double production = fission_production();
    for (auto& P : patches_)
      P.moments.div_(production);
    k_ = 1.0;
  }

  int64_t it = 0;
  for (; it < config_.max_iter; it++) {
    // The iterate's traces are the previous ones: GMRES unpacks its iterate
    // into them (the current ones hold the last transport solve's output,
    // e.g. a Krylov product), and a Richardson commit copies into them
    const auto old = snapshot({}, false);
    if (eigenvalue_mode_)
      update_fission_source();

    const double inner_tol = inner_tolerance();
    auto t0 = std::chrono::steady_clock::now();
    outer_sweeps_.push_back(group_set_pass());
    sweep_times_.push_back(
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
        .count());

    // Relative to the new iterate in both modes (a fixed-source solve starts
    // from zero, so the old one would be no reference; OpenSn's eq. 13c)
    const double error = change(snapshot({}, false), old);
    double k_error = 0.0;
    if (eigenvalue_mode_) {
      const double k_new = fission_production();
      k_error = std::abs(k_new - k_);
      k_ = k_new;
      k_history_.push_back(k_);
    }
    errors_.push_back(error);
    const double rho = previous_error > 0 ? error / previous_error : 0.0;
    previous_error = error;
    // rho_safety: the change e of a geometric iteration with ratio rho
    // underestimates its error by 1 / (1 - rho); with the geometric mean of
    // the ratios over the last three outers, applied to the flux and to k
    const double rho_hat = rho_estimate(errors_);
    const double safety =
      config_.rho_safety ? 1.0 - std::min(rho_hat, RHO_CAP) : 1.0;
    const double target = config_.tol * safety;

    if (verbose) {
      std::cout << "-- outer (" << it << "): ";
      if (eigenvalue_mode_)
        std::cout << "k = " << std::fixed << std::setprecision(6) << k_
                  << ", dk = " << std::scientific << std::setprecision(2)
                  << k_error << ", ";
      std::cout << "flux change = " << std::scientific << std::setprecision(4)
                << error << ", rho = " << std::fixed << std::setprecision(4)
                << rho << ", rho_hat = " << rho_hat
                << ", group-set sweeps = " << outer_sweeps_.back()
                << ", inner tol = " << std::scientific << std::setprecision(1)
                << inner_tol << std::fixed
                << ", elapsed = " << std::setprecision(3)
                << std::chrono::duration<double>(
                     std::chrono::steady_clock::now() - start)
                     .count()
                << " s" << std::defaultfloat << std::endl;
    }
    solve_seconds_ =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
        .count() -
      callback_seconds;
    if (callback_ && it % callback_frequency_ == 0) {
      auto c0 = std::chrono::steady_clock::now();
      callback_(*this);
      callback_seconds +=
        std::chrono::duration<double>(std::chrono::steady_clock::now() - c0)
          .count();
    }
    const bool k_ok = !eigenvalue_mode_ || k_error < k_tol * safety;
    // With inner_forcing, an outer after a large change is solved loosely
    // (a single sweep may meet it), so its small change measures the inner
    // work, not the error: accept convergence only after an outer solved at
    // most to the outer tolerance (or to the fixed floor, if that is looser)
    const double floor =
      config_.inner_tol > 0 ? config_.inner_tol : 0.1 * config_.tol;
    const bool inner_ok = inner_tol <= std::max(config_.tol, floor);
    if (it > 0 && error < target && k_ok && inner_ok && samplers_settled()) {
      converged_ = true;
      it++;
      break;
    }
  }
  num_iterations_ = std::min<int64_t>(it, config_.max_iter);
  if (config_.certify && sampled_transport()) {
    certify();
    if (verbose) {
      std::cout << "-- certification: exact transport solve, scalar flux "
                   "change = "
                << std::scientific << std::setprecision(3)
                << certification_error_;
      if (eigenvalue_mode_)
        std::cout << ", k change = " << certification_k_change_;
      std::cout << std::defaultfloat << " (" << certification_seconds_ << " s)"
                << std::endl;
    }
  }
  // A stored angular flux of sampled transport is the samplers' own: kept
  for (auto& sampler : samplers_)
    if (!sampler->keeps_flux() && !config_.store_angular_flux)
      sampler->release();
  if (verbose) {
    std::cout << "-- " << (converged_ ? "Converged!" : "Failed to Converge!")
              << " (" << num_iterations_ << " outer iterations, "
              << equivalent_sweeps_ << " sweep equivalents)" << std::endl;
  }
}

sampling::SampledTransport::Ptr SweepSolver::get_sampler(size_t s) const
{
  if (s >= samplers_.size())
    throw utils::runtime_error(
      ctx("get_sampler"), "No sampler for this group set (sampled transport?)");
  return samplers_[s];
}

cross::LayoutCross::Ptr SweepSolver::get_cross(size_t s) const
{
  auto cr = s < samplers_.size()
              ? std::dynamic_pointer_cast<cross::LayoutCross>(samplers_[s])
              : nullptr;
  if (!cr)
    throw utils::runtime_error(
      ctx("get_cross"), "No cross for this group set (transport = CROSS?)");
  return cr;
}

galerkin::GreedyGalerkin::Ptr SweepSolver::get_galerkin(size_t s) const
{
  auto g = s < samplers_.size()
             ? std::dynamic_pointer_cast<galerkin::GreedyGalerkin>(samplers_[s])
             : nullptr;
  if (!g)
    throw utils::runtime_error(ctx("get_galerkin"),
      "No Galerkin sampler for this group set (transport = GALERKIN?)");
  return g;
}

std::map<std::string, double> SweepSolver::get_sampling_timings() const
{
  auto out = sampling_timings_;
  for (const auto& sampler : samplers_)
    for (const auto& [phase, sec] : sampler->timings())
      out[phase] += sec;
  return out;
}

std::vector<int64_t> SweepSolver::local_gids() const
{
  std::vector<int64_t> gids;
  gids.reserve(patches_.size());
  for (const auto& P : patches_)
    gids.push_back(P.gid);
  return gids;
}

typename SweepSolver::Solution::Ptr SweepSolver::solve_fixed_source()
{
  if (!is_setup_)
    throw utils::runtime_error(ctx("solve_fixed_source"), "Call setup() first");
  if (has_fission_)
    throw utils::runtime_error(ctx("solve_fixed_source"),
      "Fissile materials need solve_eigenvalue(); subcritical "
      "multiplication (fixed source + fission) is not supported");
  eigenvalue_mode_ = false;
  reset_state(false);
  outer_iterations(0.0);
  return timed_solution();
}

typename SweepSolver::Solution::Ptr SweepSolver::solve_eigenvalue(double k_tol)
{
  if (!is_setup_)
    throw utils::runtime_error(ctx("solve_eigenvalue"), "Call setup() first");
  if (!has_fission_)
    throw utils::runtime_error(
      ctx("solve_eigenvalue"), "No fissile material in the mesh");
  // Decided on the global mesh at setup, so every rank throws together
  if (has_external_)
    throw utils::runtime_error(ctx("solve_eigenvalue"),
      "Fixed sources are not supported in eigenvalue problems");
  eigenvalue_mode_ = true;
  reset_state(true);
  outer_iterations(k_tol);
  return timed_solution();
}

torch::Tensor SweepSolver::get_scalar_flux(int64_t gid, bool weighted) const
{
  const auto& P = patches_.at(gid_to_local_.at(gid));
  auto shape = P.disc->shape();
  shape.push_back(num_groups_);
  auto phi = P.moments.narrow(0, 0, 1).clone().contiguous();
  if (!weighted)
    weight_moments(P, phi, {}, true);
  return phi[0].transpose(0, 1).reshape(shape).contiguous();
}

torch::Tensor SweepSolver::get_moments(int64_t gid, bool weighted) const
{
  const auto& P = patches_.at(gid_to_local_.at(gid));
  if (weighted)
    return P.moments;
  auto phi = P.moments.clone().contiguous();
  weight_moments(P, phi, {}, true);
  return phi;
}

typename SweepSolver::Solution::Ptr SweepSolver::timed_solution()
{
  if (!config_.build_solution)
    return nullptr;
  // Building the result (the low-rank or dense solution, no arithmetic)
  // is part of the solve
  const auto t0 = std::chrono::steady_clock::now();
  auto solution = build_solution();
  const double seconds =
    std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
      .count();
  solve_seconds_ += seconds;
  solve_timings_["solution"] += seconds;
  return solution;
}

linalg::State SweepSolver::get_angular_flux(int64_t gid, bool weighted) const
{
  if (sampled_transport() && samplers_.size() > 1)
    throw utils::runtime_error(ctx("get_angular_flux"),
      std::to_string(samplers_.size()) +
        " group sets: name one, get_angular_flux(gid, set)");
  return get_angular_flux(gid, 0, weighted);
}

linalg::State SweepSolver::get_angular_flux(
  int64_t gid, size_t set, bool weighted) const
{
  const size_t local = gid_to_local_.at(gid);
  const auto& P = patches_.at(local);
  if (sampled_transport()) {
    if (set >= samplers_.size())
      throw utils::runtime_error(
        ctx("get_angular_flux"), "No group set " + std::to_string(set));
    if (!samplers_[set]->holds_flux())
      throw utils::runtime_error(ctx("get_angular_flux"),
        "No low-rank flux held: set store_angular_flux (or the sampler's "
        "keep_angular_flux)");
    auto view = samplers_[set]->flux_state().narrow(
      tensor::Dimension::SPACE, fiber_offsets_[local], P.disc->num_dofs());
    return weighted ? weight_state(view, local, group_indices_[set], false)
                    : view;
  }
  if (set != 0)
    throw utils::runtime_error(ctx("get_angular_flux"),
      "The full sweep's angular flux holds every group: set 0");
  if (!P.psi.defined())
    throw utils::runtime_error(ctx("get_angular_flux"),
      "The angular flux is only kept with store_angular_flux = true");
  if (!weighted)
    return dense_patch_state(local, false);
  std::vector<int64_t> all(num_groups_);
  std::iota(all.begin(), all.end(), 0);
  return weight_state(dense_patch_state(local, false), local, all, false);
}

torch::Tensor SweepSolver::get_dense_angular_flux(
  int64_t gid, bool weighted) const
{
  const size_t local = gid_to_local_.at(gid);
  const auto& P = patches_.at(local);
  torch::Tensor psi = P.psi;
  if (!psi.defined()) {
    // Samplers that hold their low-rank flux evaluate the patch's from it
    const bool held =
      !samplers_.empty() && std::all_of(samplers_.begin(), samplers_.end(),
                              [](const auto& c) { return c->holds_flux(); });
    if (!held) {
      throw utils::runtime_error(ctx("get_dense_angular_flux"),
        "The angular flux is only kept with store_angular_flux = true (or "
        "the samplers' keep_angular_flux)");
    }
    psi = torch::empty(
      {omega_.size(0), num_groups_, P.disc->num_dofs()}, torch::kFloat64);
    for (size_t s = 0; s < samplers_.size(); s++)
      psi.index_copy_(1, torch::tensor(group_indices_[s], torch::kInt64),
        sampled_patch_psi(s, local));
  }
  if (weighted) {
    std::vector<int64_t> all(num_groups_);
    std::iota(all.begin(), all.end(), 0);
    psi = weight_psi(local, psi, all, false);
  }
  std::vector<int64_t> shape = angular_modes();
  for (auto s : P.disc->shape())
    shape.push_back(s);
  shape.push_back(num_groups_);
  return psi.permute({0, 2, 1}).reshape(shape).contiguous();
}

torch::Tensor SweepSolver::assemble_dense_operator(int64_t gid) const
{
  const auto& P = patches_.at(gid_to_local_.at(gid));
  const auto& disc = *P.disc;
  const int64_t D = omega_.size(0);
  const int64_t N = disc.num_dofs();
  const int64_t G = num_groups_;
  auto A = torch::zeros({D, N, G, D, N, G}, torch::kFloat64);

  // Streaming, collision and outflow (block diagonal in angle and group)
  auto values = disc.streaming_values(omega_);
  for (int64_t g = 0; g < G; g++) {
    auto L = disc.to_dense(
      values + P.sigma_t[g].template item<double>() * disc.mass_values());
    for (int64_t d = 0; d < D; d++) {
      A.index_put_(
        {d, torch::indexing::Slice(), g, d, torch::indexing::Slice(), g}, L[d]);
    }
  }

  // Scattering: K(d, d') w_d' sigma_l(g, g') M
  auto M = disc.to_dense(disc.mass_values().unsqueeze(0))[0];
  const int64_t L = P.scatter.defined() ? P.scatter.size(0) : 0;
  for (int64_t m = 0; m < harmonics_.size(1); m++) {
    int64_t l = moment_order_[m].template item<int64_t>();
    if (l >= L)
      continue;
    auto K = torch::outer(
      harmonics_.select(1, m), weighted_harmonics_.select(1, m)); // (D, D')
    A -= torch::einsum("ab,vu,gh->avgbuh", {K, M, P.scatter[l]});
  }

  // Reflective inflow: rows d, columns reflected d*
  for (size_t f = 0; f < P.links.size(); f++) {
    const auto& link = P.links[f];
    if (link.type != physics::BoundaryType::REFLECTIVE)
      continue;
    const auto& face = disc.faces()[f];
    auto c = link.albedo *
             face.upwind_weights(omega_.index_select(0, link.reflected), true);
    for (int64_t d = 0; d < D; d++) {
      int64_t ds = link.reflected[d].template item<int64_t>();
      auto B = torch::zeros({N, N}, torch::kFloat64);
      auto vals = c[d].index({face.pair_q}) * face.pair_val;
      B.index_put_(
        {face.dofs.index({face.pair_a}), face.dofs.index({face.pair_b})}, vals,
        /*accumulate=*/true);
      for (int64_t g = 0; g < G; g++) {
        A.index(
           {d, torch::indexing::Slice(), g, ds, torch::indexing::Slice(), g})
          .sub_(B);
      }
    }
  }
  return A.reshape({D * N * G, D * N * G});
}

void SweepSolver::set_callback(Callback callback, int64_t frequency)
{
  if (frequency < 1) {
    throw utils::runtime_error(
      ctx("set_callback"), "`frequency` must be at least 1");
  }
  callback_ = std::move(callback);
  callback_frequency_ = frequency;
}

std::map<std::string, int64_t> SweepSolver::memory_report() const
{
  std::map<std::string, int64_t> bytes;
  auto add = [&](const std::string& key, const torch::Tensor& t) {
    if (t.defined())
      bytes[key] += t.numel() * t.element_size();
  };
  for (const auto& P : patches_) {
    add("angular_flux", P.psi);
    for (const auto& t : P.trace_current)
      add("traces", t);
    for (const auto& t : P.trace_previous)
      add("traces", t);
    for (const auto& t : P.ghost_current)
      add("ghost_traces", t);
    for (const auto& t : P.ghost_previous)
      add("ghost_traces", t);
    for (const auto* t : {&P.moments, &P.moments_next, &P.source_moments,
           &P.krylov_moments, &P.pass_moments, &P.fission_source})
      add("moments", *t);
    add("factorizations", P.factors);
    add("factorizations", P.factor_pivots);
  }
  int64_t krylov = 0;
  for (size_t s = 0; s < group_indices_.size(); s++)
    krylov = std::max(krylov, krylov_size(s));
  bytes["krylov_vector"] = krylov * 8;
  bytes["gmres"] = config_.inner_solver == InnerSolver::GMRES
                     ? (config_.gmres_restart + 4) * krylov * 8
                     : 0;
  return bytes;
}

std::tuple<int64_t, int64_t, int64_t> SweepSolver::iterative_statistics() const
{
  int64_t solves = 0, applies = 0, failures = 0;
  for (const auto& P : patches_)
    if (P.iterative) {
      solves += P.iterative->num_solves();
      applies += P.iterative->num_iterations();
      failures += P.iterative->num_failures();
    }
  return {solves, applies, failures};
}

} // namespace ttnte::sweep
