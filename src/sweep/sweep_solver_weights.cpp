// SweepSolver: the weighted (L2) coordinates of the flux moments and lagged
// traces, and the convergence tests on them.
//
// The moments are stored weighted, z_{m,g} = L^T phi_{m,g} / sqrt(du_g) (L
// the lower Cholesky factor of the patch mass matrix, du_g the lethargy
// width), so every norm and inner product of the iteration (outer and
// Richardson changes, GMRES) is the Euclidean one of the stored vector and
// equals the L2 norm in space and per unit lethargy in energy. The weights
// enter once per transport solve (weight_moments_next) and the sources are
// formed from z directly (transfer_source with the factor), so no step
// unweights. The lagged traces stay physical, since the kernel reads them
// for every direction; they are weighted where the iteration compares them
// (snapshot) and where GMRES packs them (pack/unpack).
#include "ttnte/linalg/banded_cholesky.hpp"
#include "ttnte/sweep/sweep_driver.hpp"
#include <cmath>
#include <numeric>

namespace ttnte::sweep {

namespace {

/// Largest spectral-radius estimate (the (1 - rho) target stays positive)
/// and the changes over which rho_estimate() takes the geometric mean of
/// the ratios: one ratio is noisy (inexact inners make it jump).
constexpr double RHO_CAP_W = 0.999;
constexpr size_t RHO_WINDOW_W = 3;

} // namespace

double SweepSolver::rho_estimate(const std::vector<double>& history)
{
  if (history.size() < 2)
    return 0.0;
  const size_t w = std::min(RHO_WINDOW_W, history.size() - 1);
  const double first = history[history.size() - 1 - w];
  if (!(first > 0) || !(history.back() > 0))
    return 0.0;
  return std::min(
    RHO_CAP_W, std::pow(history.back() / first, 1.0 / static_cast<double>(w)));
}

void SweepSolver::build_weights()
{
  // Energy: per unit lethargy when the cross sections carry group bounds
  const auto widths = xs_server_->lethargy_widths();
  if (!widths.empty() && static_cast<int64_t>(widths.size()) != num_groups_)
    throw utils::runtime_error(ctx("setup"),
      "The cross-section server's group boundaries do not match the groups");
  energy_weight_.assign(num_groups_, 1.0);
  energy_unweight_.assign(num_groups_, 1.0);
  for (int64_t g = 0; g < static_cast<int64_t>(widths.size()); g++) {
    energy_weight_[g] = 1.0 / std::sqrt(widths[g]);
    energy_unweight_[g] = std::sqrt(widths[g]);
  }

  // Space: the mass Cholesky factor of every patch
  for (auto& P : patches_) {
    const int64_t N = P.disc->num_dofs();
    auto [band, kd] = linalg::banded::symmetric_band_from_pairs(
      P.disc->pair_row(), P.disc->pair_col(), P.disc->mass_values(), N);
    band = band.contiguous();
    if (linalg::banded::cholesky_factor(band.data_ptr<double>(), N, kd) != 0)
      throw utils::runtime_error(
        ctx("setup"), "A patch mass matrix is not positive definite");
    P.mass_factor = band;
    P.mass_kd = kd;
    P.weighted_basis_integral =
      P.disc->basis_integral().to(torch::kFloat64).clone().contiguous();
    linalg::banded::cholesky_solve_lower(band.data_ptr<double>(), N, kd,
      P.weighted_basis_integral.data_ptr<double>());
    P.face_factor.assign(P.links.size(), torch::Tensor());
  }

  // Faces of the lagged traces: M_f[a, b] = sum_q R_a(q) R_b(q) w_q |n_q|,
  // and its upper factor U (M_f = U^T U), row-major contiguous
  auto factor_of = [](const PatchState& P, int64_t f) {
    const auto& face = P.disc->faces()[f];
    const int64_t Nf = face.num_dofs();
    const auto jw = (face.normal.to(torch::kFloat64).norm(2, 1) *
                     face.weights.to(torch::kFloat64))
                      .contiguous();
    const auto q = face.pair_q.to(torch::kInt64).contiguous();
    const auto a = face.pair_a.to(torch::kInt64).contiguous();
    const auto b = face.pair_b.to(torch::kInt64).contiguous();
    const auto v = face.pair_val.to(torch::kFloat64).contiguous();
    auto Mf = torch::zeros({Nf, Nf}, torch::kFloat64);
    double* m = Mf.data_ptr<double>();
    const double* jwp = jw.data_ptr<double>();
    const int64_t* qp = q.data_ptr<int64_t>();
    const int64_t* ap = a.data_ptr<int64_t>();
    const int64_t* bp = b.data_ptr<int64_t>();
    const double* vp = v.data_ptr<double>();
    for (int64_t p = 0; p < q.numel(); p++)
      m[ap[p] * Nf + bp[p]] += vp[p] * jwp[qp[p]];
    return torch::linalg_cholesky(0.5 * (Mf + Mf.t())).t().contiguous();
  };
  for (const auto& blk : delayed_) {
    auto& P = patches_[blk.local];
    if (!blk.ghost && !P.face_factor[blk.face].defined())
      P.face_factor[blk.face] = factor_of(P, blk.face);
  }

  // Ghost traces are the remote neighbor's face dofs: its rank sends that
  // face's factor once (every cross-rank interface both ways, tagged by the
  // interface's pair index, the same on both ranks)
  std::vector<torch::Tensor> own;
  std::vector<parallel::Request> requests;
  for (auto& P : patches_) {
    P.ghost_factor.assign(P.links.size(), torch::Tensor());
    for (size_t f = 0; f < P.links.size(); f++) {
      const auto& link = P.links[f];
      if (link.remote_rank < 0)
        continue;
      if (link.pair_index < 0 ||
          link.pair_index > sweep_comm_.tag_upper_bound())
        throw utils::runtime_error(
          ctx("setup"), "A cross-rank interface has no usable pair index");
      const int tag = static_cast<int>(link.pair_index);
      own.push_back(factor_of(P, static_cast<int64_t>(f)));
      const int64_t Nn = link.neighbor_face_dofs;
      P.ghost_factor[f] = torch::empty({Nn, Nn}, torch::kFloat64);
      requests.push_back(sweep_comm_.irecv(P.ghost_factor[f].data_ptr<double>(),
        static_cast<int>(Nn * Nn), link.remote_rank, tag));
      requests.push_back(sweep_comm_.isend(own.back().data_ptr<double>(),
        static_cast<int>(own.back().numel()), link.remote_rank, tag));
    }
  }
  parallel::Request::wait_all(requests);
}

void SweepSolver::weight_moments(const PatchState& P, torch::Tensor& t,
  const std::vector<int64_t>& groups, bool unweight) const
{
  const int64_t N = P.disc->num_dofs();
  const int64_t M = t.size(0), G = num_groups_;
  const double* L = P.mass_factor.template data_ptr<double>();
  double* x = t.template data_ptr<double>();
  auto one = [&](int64_t m, int64_t g) {
    double* v = x + (m * G + g) * N;
    if (unweight) {
      const double e = energy_unweight_[g];
      for (int64_t i = 0; i < N; i++)
        v[i] *= e;
      linalg::banded::cholesky_solve_upper(L, N, P.mass_kd, v);
    } else {
      linalg::banded::cholesky_apply_upper(L, N, P.mass_kd, v);
      const double e = energy_weight_[g];
      for (int64_t i = 0; i < N; i++)
        v[i] *= e;
    }
  };
  for (int64_t m = 0; m < M; m++) {
    if (groups.empty())
      for (int64_t g = 0; g < G; g++)
        one(m, g);
    else
      for (int64_t g : groups)
        one(m, g);
  }
}

void SweepSolver::weight_moments_next(size_t s)
{
  const auto& groups = group_indices_[s];
  for_each_patch(
    [&](PatchState& P) { weight_moments(P, P.moments_next, groups, false); });
}

void SweepSolver::weight_trace(
  const DelayedBlock& blk, int64_t d, int64_t g, double* t, bool unweight) const
{
  const double* w = weights_.template data_ptr<double>();
  const double a = std::sqrt(w[d]) * energy_weight_[g];
  const auto& P = patches_[blk.local];
  const auto& U =
    blk.ghost ? P.ghost_factor[blk.face] : P.face_factor[blk.face];
  if (!U.defined()) {
    // No factor (a face no delayed block reads): angle and energy only
    const double f = unweight ? 1.0 / a : a;
    const int64_t Nf = delayed_buffer(blk, false).size(2);
    for (int64_t i = 0; i < Nf; i++)
      t[i] *= f;
    return;
  }
  const int64_t Nf = U.size(0);
  const double* u = U.template data_ptr<double>();
  if (unweight) {
    // t <- U^{-1} t / a (back substitution)
    for (int64_t i = Nf - 1; i >= 0; i--) {
      double r = t[i];
      for (int64_t j = i + 1; j < Nf; j++)
        r -= u[i * Nf + j] * t[j];
      t[i] = r / u[i * Nf + i];
    }
    for (int64_t i = 0; i < Nf; i++)
      t[i] /= a;
  } else {
    // t <- a U t (row i uses t[j], j >= i, not yet overwritten)
    for (int64_t i = 0; i < Nf; i++) {
      double r = 0.0;
      for (int64_t j = i; j < Nf; j++)
        r += u[i * Nf + j] * t[j];
      t[i] = a * r;
    }
  }
}

SweepSolver::Snapshot SweepSolver::snapshot(
  const std::vector<int64_t>& groups_in, bool current_traces,
  bool from_next) const
{
  std::vector<int64_t> all;
  if (groups_in.empty()) {
    all.resize(num_groups_);
    std::iota(all.begin(), all.end(), 0);
  }
  const auto& groups = groups_in.empty() ? all : groups_in;
  const int64_t M = harmonics_.size(1), G = num_groups_;
  Snapshot out;
  for (const auto& P : patches_) {
    const int64_t N = P.disc->num_dofs();
    const auto& src = from_next ? P.moments_next : P.moments;
    const double* z = src.template data_ptr<double>();
    for (int64_t m = 0; m < M; m++) {
      if (config_.convergence_order >= 0 &&
          moment_order_raw_[m] > config_.convergence_order)
        continue;
      for (int64_t g : groups)
        out.moments.insert(
          out.moments.end(), z + (m * G + g) * N, z + (m * G + g + 1) * N);
    }
  }
  if (config_.converge_traces) {
    for (const auto& blk : delayed_) {
      const auto& buf = delayed_buffer(blk, current_traces);
      const int64_t Nf = buf.size(2);
      const double* t = buf.template data_ptr<double>();
      for (int64_t d : blk.directions)
        for (int64_t g : groups) {
          const size_t at = out.traces.size();
          out.traces.insert(
            out.traces.end(), t + (d * G + g) * Nf, t + (d * G + g + 1) * Nf);
          weight_trace(blk, d, g, out.traces.data() + at, false);
        }
    }
  }
  return out;
}

double SweepSolver::change(
  const Snapshot& a, const Snapshot& b, bool relative_to_old) const
{
  auto relative = [&](const std::vector<double>& x,
                    const std::vector<double>& y, bool any_rank) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < x.size(); i++) {
      const double d = x[i] - y[i];
      const double r = relative_to_old ? y[i] : x[i];
      num += d * d;
      den += r * r;
    }
    if (any_rank) {
      num = global_sum(num);
      den = global_sum(den);
    }
    return den > 0 ? std::sqrt(num / den) : 0.0;
  };
  const double moments = relative(a.moments, b.moments, true);
  // Every rank takes part in the trace sums when any rank has traces
  const double has = global_sum(static_cast<double>(a.traces.size()));
  const double traces = has > 0 ? relative(a.traces, b.traces, true) : 0.0;
  return std::max(moments, traces);
}

} // namespace ttnte::sweep

namespace ttnte::sweep {

// =================================================================
// Weighted angular flux (on request: the solver keeps psi physical)

torch::Tensor SweepSolver::weight_psi(size_t local, torch::Tensor psi,
  const std::vector<int64_t>& groups, bool unweight) const
{
  // psi: (directions, |groups|, N); every (d, g) vector becomes
  // sqrt(w_d) L^T psi / sqrt(du_g) (or back)
  const auto& P = patches_.at(local);
  const int64_t D = psi.size(0), ng = psi.size(1), N = psi.size(2);
  psi = psi.to(torch::kFloat64).contiguous().clone();
  const double* w = weights_.template data_ptr<double>();
  const double* L = P.mass_factor.template data_ptr<double>();
  double* x = psi.template data_ptr<double>();
  for (int64_t d = 0; d < D; d++)
    for (int64_t i = 0; i < ng; i++) {
      double* v = x + (d * ng + i) * N;
      const double a = std::sqrt(w[d]) * energy_weight_[groups[i]];
      if (unweight) {
        for (int64_t j = 0; j < N; j++)
          v[j] /= a;
        linalg::banded::cholesky_solve_upper(L, N, P.mass_kd, v);
      } else {
        linalg::banded::cholesky_apply_upper(L, N, P.mass_kd, v);
        for (int64_t j = 0; j < N; j++)
          v[j] *= a;
      }
    }
  return psi;
}

linalg::State SweepSolver::weight_state(const linalg::State& state,
  size_t local, const std::vector<int64_t>& groups, bool unweight) const
{
  using tensor::Dimension;
  if (!state.get_layout().has_value())
    throw utils::runtime_error(
      ctx("weight_state"), "The angular-flux State has no layout");
  const auto& layout = *state.get_layout();
  const auto& P = patches_.at(local);
  const int64_t N = P.disc->num_dofs();
  const auto modes = angular_modes();
  const int64_t Np = modes[0], Na = modes.size() > 1 ? modes[1] : 1;

  // Angle factors: sqrt(w) over (polar, azimuthal) for a core holding both;
  // the factors of a product quadrature for cores holding one
  const auto w = weights_.to(torch::kFloat64).reshape({Np, Na});
  const auto wp = w.sum(1);
  const auto wa = w[0] / wp[0];
  auto sep = [&](bool polar) {
    if (!torch::allclose(torch::outer(wp, wa), w, 1e-12, 1e-300))
      throw utils::runtime_error(ctx("weight_state"),
        "Polar and azimuthal indices in separate cores need a product "
        "quadrature (w_d = w_mu w_gamma)");
    return polar ? wp : wa;
  };
  std::vector<double> ew(groups.size());
  for (size_t i = 0; i < groups.size(); i++)
    ew[i] =
      unweight ? 1.0 / energy_weight_[groups[i]] : energy_weight_[groups[i]];
  const auto ef = torch::tensor(ew, torch::kFloat64);

  // Apply the factors of the indices of one core: t is (a, n_1..n_q, b)
  auto apply = [&](torch::Tensor t, const tensor::Layout::Core& core) {
    std::vector<Dimension> dims;
    for (const auto& idx : core)
      dims.push_back(idx.dimension());
    auto broadcast = [&](const torch::Tensor& f, int64_t axis) {
      std::vector<int64_t> view(t.dim(), 1);
      view[axis] = f.numel();
      return f.reshape(view);
    };
    auto find = [&](Dimension d) -> int64_t {
      for (size_t q = 0; q < dims.size(); q++)
        if (dims[q] == d)
          return static_cast<int64_t>(q) + 1;
      return -1;
    };
    const int64_t ap = find(Dimension::POLAR), aa = find(Dimension::AZIMUTHAL);
    if (ap > 0 && aa > 0) {
      std::vector<int64_t> view(t.dim(), 1);
      view[ap] = Np;
      view[aa] = Na;
      auto f = (ap < aa ? w : w.t()).sqrt();
      t = t * (unweight ? f.reciprocal() : f).reshape(view);
    } else if (ap > 0) {
      auto f = (Na == 1 ? w.reshape({Np}) : sep(true)).sqrt();
      t = t * broadcast(unweight ? f.reciprocal() : f, ap);
    } else if (aa > 0) {
      auto f = sep(false).sqrt();
      t = t * broadcast(unweight ? f.reciprocal() : f, aa);
    }
    const int64_t ae = find(Dimension::ENERGY);
    if (ae > 0)
      t = t * broadcast(ef, ae);
    const int64_t as = find(Dimension::SPACE);
    if (as > 0) {
      // L^T (or its inverse) along space: space last, one row per vector
      auto m = t.movedim(as, -1).contiguous();
      double* x = m.template data_ptr<double>();
      const double* L = P.mass_factor.template data_ptr<double>();
      for (int64_t r = 0; r < m.numel() / N; r++) {
        if (unweight)
          linalg::banded::cholesky_solve_upper(L, N, P.mass_kd, x + r * N);
        else
          linalg::banded::cholesky_apply_upper(L, N, P.mass_kd, x + r * N);
      }
      t = m.movedim(-1, as);
    }
    for (auto d : dims)
      if (d != Dimension::POLAR && d != Dimension::AZIMUTHAL &&
          d != Dimension::ENERGY && d != Dimension::SPACE)
        throw utils::runtime_error(ctx("weight_state"),
          "Only polar, azimuthal, energy and space (one index) are weighted");
    return t;
  };
  auto sizes = [](const tensor::Layout::Core& core) {
    std::vector<int64_t> s;
    for (const auto& idx : core)
      s.push_back(idx.size());
    return s;
  };

  if (state.is_tt()) {
    const auto& cores = state.as_tt().get_cores();
    linalg::TTEngine::Tensors out;
    for (size_t k = 0; k < cores.size(); k++) {
      // Every TT core is 4-D [r_l, m, n, r_r] (n = 1 for a state): the core's
      // merged index is m (TTEngine::ndimension)
      const auto& c = cores[k];
      if (c.dim() != 4 || c.size(2) != 1)
        throw utils::runtime_error(
          ctx("weight_state"), "Expected the 4-D cores of a TT state");
      std::vector<int64_t> view {c.size(0)};
      for (auto s : sizes(layout.cores()[k]))
        view.push_back(s);
      view.push_back(c.size(3));
      auto t = apply(c.to(torch::kFloat64).reshape(view), layout.cores()[k]);
      out.push_back(t.reshape(c.sizes()).contiguous());
    }
    return linalg::State(linalg::TTEngine(out), layout);
  }
  // Dense: one axis per core
  auto T = state.as_dense().get_tensor().to(torch::kFloat64).contiguous();
  if (T.dim() != static_cast<int64_t>(layout.num_cores()))
    throw utils::runtime_error(
      ctx("weight_state"), "A dense State needs one axis per layout core");
  for (int64_t k = 0; k < T.dim(); k++) {
    int64_t before = 1, after = 1;
    for (int64_t i = 0; i < k; i++)
      before *= T.size(i);
    for (int64_t i = k + 1; i < T.dim(); i++)
      after *= T.size(i);
    std::vector<int64_t> view {before};
    for (auto s : sizes(layout.cores()[k]))
      view.push_back(s);
    view.push_back(after);
    T = apply(T.reshape(view), layout.cores()[k]).reshape(T.sizes());
  }
  return linalg::State(linalg::DenseEngine(T.contiguous()), layout);
}

} // namespace ttnte::sweep
