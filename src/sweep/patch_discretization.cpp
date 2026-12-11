#include "ttnte/sweep/patch_discretization.hpp"
#include "ttnte/linalg/banded_lu.hpp"
#include "ttnte/math/quadrature_set.hpp"
#include "ttnte/utils/exception.hpp"
#include <cstring>
#include <memory>
#include <numeric>
#include <type_traits>

namespace {

using torch::indexing::Slice;

/// @brief Per-dimension quadrature and non-vanishing B-spline data.
struct DimData {
  /// (n) parametric quadrature measure (span width x normalized GL weight).
  torch::Tensor weights;
  /// (n, 2, p + 1) non-vanishing B-spline values and first derivatives.
  torch::Tensor basis;
  /// (n) index of the first non-vanishing basis function.
  torch::Tensor first;
  /// p + 1
  int64_t num_active = 0;
};

DimData make_dim_data(const ttnte::cad::BSplineBasis& basis)
{
  auto opts = torch::TensorOptions().dtype(torch::kFloat64);
  const int64_t p = basis.get_degree();

  // Gauss-Legendre with p + 1 points per knot span, exactly as
  // DGFirstOrderTransportBackend::init_spatial_quadrature_()
  auto [u, weights] =
    ttnte::math::QuadratureSet1D::gauss_legendre(p + 1)->map_to_spans(
      basis.get_unique_knots().to(opts));

  DimData d;
  d.weights = weights;
  auto spans = basis.find_spans(u);
  d.basis = basis.evaluate(u, spans, 1).to(opts);
  d.first = spans - p;
  d.num_active = p + 1;
  return d;
}

/// @brief Tensor-product basis data over a set of parametric dimensions.
struct ProductData {
  /// (Q, A) values R_a(q) (rational if the patch is).
  torch::Tensor R;
  /// (Q, A, K) parametric derivatives dR_a/dxi_k for the K dimensions.
  torch::Tensor dR;
  /// (Q, A) flat index (into `grid_shape`) of each active function.
  torch::Tensor index;
  /// (Q) product quadrature measure.
  torch::Tensor weights;
};

/// @brief Build tensor-product values over `dims`, indexing into a control
/// grid of shape `grid_shape` (one entry per dim in `dims`).
ProductData make_product(const std::vector<const DimData*>& dims,
  const std::vector<int64_t>& grid_shape, const torch::Tensor& grid_weights)
{
  const int64_t K = static_cast<int64_t>(dims.size());
  std::vector<int64_t> full_shape;
  for (auto* d : dims)
    full_shape.push_back(d->basis.size(0));
  for (auto* d : dims)
    full_shape.push_back(d->num_active);

  auto opts = torch::TensorOptions().dtype(torch::kFloat64);
  auto shaped = [&](const torch::Tensor& t, int64_t k, bool is_active) {
    // t is (n_k) or (n_k, A_k) -> broadcastable over full_shape
    std::vector<int64_t> s(2 * K, 1);
    s[k] = full_shape[k];
    if (is_active)
      s[K + k] = full_shape[K + k];
    return t.reshape(s);
  };

  auto N = torch::ones(full_shape, opts);
  std::vector<torch::Tensor> dN(K, torch::ones(full_shape, opts));
  auto weights = torch::ones(
    std::vector<int64_t>(full_shape.begin(), full_shape.begin() + K), opts);
  auto index = torch::zeros(full_shape, torch::kInt64);

  int64_t stride = 1;
  std::vector<int64_t> strides(K);
  for (int64_t k = K - 1; k >= 0; k--) {
    strides[k] = stride;
    stride *= grid_shape[k];
  }

  for (int64_t k = 0; k < K; k++) {
    const auto& d = *dims[k];
    auto val = shaped(d.basis.select(1, 0), k, true);
    auto der = shaped(d.basis.select(1, 1), k, true);
    N = N * val;
    for (int64_t j = 0; j < K; j++) {
      dN[j] = dN[j] * (j == k ? der : val);
    }
    std::vector<int64_t> ws(K, 1);
    ws[k] = full_shape[k];
    weights = weights * d.weights.reshape(ws);

    auto local = d.first.unsqueeze(1) +
                 torch::arange(d.num_active, torch::kInt64).unsqueeze(0);
    index = index + shaped(local, k, true) * strides[k];
  }

  int64_t Q = 1, A = 1;
  for (int64_t k = 0; k < K; k++) {
    Q *= full_shape[k];
    A *= full_shape[K + k];
  }
  N = N.reshape({Q, A});
  auto dNs = torch::stack(dN, -1).reshape({Q, A, K});
  index = index.expand(full_shape).reshape({Q, A}).contiguous();

  ProductData out;
  out.weights = weights.reshape({Q});
  out.index = index;
  if (grid_weights.defined()) {
    // NURBS quotient rule
    auto w = grid_weights.flatten().index({index});
    auto W = (w * N).sum(1, true);
    auto dW = (w.unsqueeze(-1) * dNs).sum(1, true);
    out.R = w * N / W;
    out.dR =
      (w.unsqueeze(-1) * dNs * W.unsqueeze(-1) - (w * N).unsqueeze(-1) * dW) /
      W.square().unsqueeze(-1);
  } else {
    out.R = N;
    out.dR = dNs;
  }
  return out;
}

} // namespace

namespace ttnte::sweep {

// =================================================================
// FaceGeometry

torch::Tensor FaceGeometry::upwind_weights(
  const torch::Tensor& omega, bool outflow) const
{
  auto dot = torch::matmul(omega, normal.transpose(0, 1));
  return torch::clamp(outflow ? dot : -dot, 0.0) * weights.unsqueeze(0);
}

// =================================================================
// PatchDiscretization

PatchDiscretization::PatchDiscretization(const cad::Patch& patch)
{
  const std::string ctx = "ttnte::sweep::PatchDiscretization";
  auto opts = torch::TensorOptions().dtype(torch::kFloat64);

  const auto& bases = patch.get_basis();
  ndim_ = static_cast<int64_t>(bases.size());
  // get_ctrlpts_sizes() ends with the coordinate axis; keep the grid only
  auto sizes = patch.get_ctrlpts_sizes();
  shape_.assign(sizes.begin(), sizes.begin() + ndim_);
  num_dofs_ = std::accumulate(
    shape_.begin(), shape_.end(), int64_t {1}, std::multiplies<int64_t>());

  auto ctrlpts = patch.get_ctrlpts().to(opts).reshape({num_dofs_, -1});
  const int64_t phys = ctrlpts.size(1);
  if (phys != ndim_) {
    throw utils::runtime_error(ctx,
      "Sweeps require patches whose parametric and physical dimensions agree "
      "(got " +
        std::to_string(ndim_) + " parametric, " + std::to_string(phys) +
        " physical)");
  }
  torch::Tensor grid_weights;
  if (patch.is_rational()) {
    grid_weights = patch.get_weights().to(opts).contiguous();
  }

  std::vector<DimData> dims;
  dims.reserve(ndim_);
  for (const auto& b : bases) {
    dims.push_back(make_dim_data(b));
  }
  bases_.assign(bases.begin(), bases.end());
  ctrlpts_ = ctrlpts.contiguous();
  orientation_ = patch.get_orientation();

  // ===============================================================
  // Volume integrals
  std::vector<const DimData*> all_dims;
  for (auto& d : dims)
    all_dims.push_back(&d);
  auto vol = make_product(all_dims, shape_, grid_weights);
  const int64_t Q = vol.R.size(0);
  const int64_t A = vol.R.size(1);

  // Geometry: J[q, i, k] = dx_i / dxi_k
  auto P_loc = ctrlpts.index({vol.index}); // (Q, A, phys)
  auto J = torch::einsum("qak,qai->qik", {vol.dR, P_loc});
  auto detJ = torch::linalg_det(J);
  if ((detJ * detJ.sign().select(0, 0) <= 0).any().item<bool>()) {
    throw utils::runtime_error(
      ctx, "The patch Jacobian changes sign or vanishes at a quadrature point");
  }
  auto Jinv = torch::linalg_inv(J); // (Q, k, i) = dxi_k / dx_i
  auto grad = torch::einsum("qak,qki->qai", {vol.dR, Jinv}); // (Q, A, ndim)
  auto Wq = detJ.abs() * vol.weights;                        // (Q)
  quad_measure_ = Wq.contiguous();
  quad_inverse_jacobian_ = Jinv.contiguous();
  control_weights_ = grid_weights.defined()
                       ? grid_weights.reshape({num_dofs_}).contiguous()
                       : torch::Tensor();
  for (size_t k = 0; k < dims.size(); k++) {
    DimBasis db;
    db.first = dims[k].first.to(torch::kInt64).contiguous();
    db.values = dims[k].basis.select(1, 0).contiguous();
    db.derivs = dims[k].basis.select(1, 1).contiguous();
    db.weights = dims[k].weights.contiguous();
    db.num_functions = shape_[k];
    dim_basis_.push_back(std::move(db));
  }

  // Pair list over (q, a, b)
  auto rows = vol.index.unsqueeze(2).expand({Q, A, A}).reshape({-1});
  auto cols = vol.index.unsqueeze(1).expand({Q, A, A}).reshape({-1});
  auto WR = Wq.unsqueeze(1) * vol.R; // (Q, A)
  auto mass = (WR.unsqueeze(2) * vol.R.unsqueeze(1)).reshape({-1});
  std::vector<torch::Tensor> grads;
  for (int64_t i = 0; i < ndim_; i++) {
    auto Wg = Wq.unsqueeze(1) * grad.select(2, i);
    grads.push_back((Wg.unsqueeze(2) * vol.R.unsqueeze(1)).reshape({-1}));
  }

  // Coalesce duplicate (row, col) pairs
  auto keys = rows * num_dofs_ + cols;
  auto [ukeys, inverse] = at::_unique(keys, /*sorted=*/true,
    /*return_inverse=*/true);
  const int64_t P = ukeys.size(0);
  pair_row_ = torch::div(ukeys, num_dofs_, "floor");
  pair_col_ = ukeys - pair_row_ * num_dofs_;
  mass_val_ = torch::zeros({P}, opts).index_add_(0, inverse, mass);
  grad_val_ = torch::zeros({ndim_, P}, opts);
  for (int64_t i = 0; i < ndim_; i++) {
    grad_val_[i].index_add_(0, inverse, grads[i]);
  }
  basis_integral_ = torch::zeros({num_dofs_}, opts)
                      .index_add_(0, vol.index.reshape({-1}), WR.reshape({-1}));

  // ===============================================================
  // Faces
  const double orientation = patch.get_orientation();
  faces_.resize(2 * ndim_);
  for (int64_t dim = 0; dim < ndim_; dim++) {
    for (bool is_upper : {false, true}) {
      FaceGeometry& face = faces_[2 * dim + (is_upper ? 1 : 0)];
      face.dim = dim;
      face.is_upper = is_upper;
      const int64_t layer = is_upper ? shape_[dim] - 1 : 0;

      // Volume index of every face dof, C order over the remaining dims
      auto grid = torch::arange(num_dofs_, torch::kInt64).reshape(shape_);
      face.dofs = grid.select(dim, layer).flatten().contiguous();
      for (int64_t d = 0; d < ndim_; d++)
        if (d != dim)
          face.shape.push_back(shape_[d]);

      double sign = orientation * (is_upper ? 1.0 : -1.0);
      if (ndim_ == 1) {
        face.normal = torch::full({1, 1}, sign, opts);
        face.weights = torch::ones({1}, opts);
        face.pair_q = torch::zeros({1}, torch::kInt64);
        face.pair_a = torch::zeros({1}, torch::kInt64);
        face.pair_b = torch::zeros({1}, torch::kInt64);
        face.pair_val = torch::ones({1}, opts);
        face.basis_values = torch::ones({1, 1}, opts);
        face.basis_index = torch::zeros({1, 1}, torch::kInt64);
        face.area = 1.0;
      } else {
        std::vector<const DimData*> tdims;
        for (int64_t d = 0; d < ndim_; d++)
          if (d != dim)
            tdims.push_back(&dims[d]);
        torch::Tensor face_weights;
        if (grid_weights.defined())
          face_weights = grid_weights.select(dim, layer).contiguous();
        auto fp = make_product(tdims, face.shape, face_weights);
        const int64_t Qf = fp.R.size(0);
        const int64_t Af = fp.R.size(1);

        // Tangents along each tangential parameter
        auto Pf = ctrlpts.index({face.dofs}).index({fp.index}); // (Qf,Af,phys)
        auto T = torch::einsum("qak,qai->qki", {fp.dR, Pf});    // (Qf,K,phys)

        // Scaled outward normal, as assemble_boundary_geometry()
        const double orient = sign * ((dim % 2 != 0) ? -1.0 : 1.0);
        if (ndim_ == 2) {
          auto t = T.select(1, 0);
          face.normal =
            orient * torch::stack({t.select(1, 1), -t.select(1, 0)}, 1);
        } else {
          face.normal =
            orient * torch::linalg_cross(T.select(1, 0), T.select(1, 1), -1);
        }
        face.weights = fp.weights;
        face.area =
          (face.normal.norm(2, 1) * face.weights).sum().item<double>();

        face.pair_q = torch::arange(Qf, torch::kInt64)
                        .view({Qf, 1, 1})
                        .expand({Qf, Af, Af})
                        .reshape({-1});
        face.pair_a = fp.index.unsqueeze(2).expand({Qf, Af, Af}).reshape({-1});
        face.pair_b = fp.index.unsqueeze(1).expand({Qf, Af, Af}).reshape({-1});
        // The quadrature weight lives in upwind_weights(), not here
        face.pair_val = (fp.R.unsqueeze(2) * fp.R.unsqueeze(1)).reshape({-1});
        face.basis_values = fp.R.contiguous();
        face.basis_index = fp.index.contiguous();
      }

      locate_face_pairs(face);
    }
  }

  // ===============================================================
  // Band structure: the natural ordering's bandwidth is set by the
  // dimensions that vary fastest, so order the largest dimension slowest
  // when that narrows the band (banded LU costs about N kl (kl + ku))
  using linalg::banded::bandwidth_from_pairs;
  std::tie(kl_, ku_) = bandwidth_from_pairs(pair_row_, pair_col_);
  auto band_row = pair_row_;
  auto band_col = pair_col_;
  std::vector<int64_t> order(ndim_);
  std::iota(order.begin(), order.end(), int64_t {0});
  std::stable_sort(order.begin(), order.end(),
    [&](int64_t a, int64_t b) { return shape_[a] > shape_[b]; });
  if (ndim_ > 1) {
    auto band_order = torch::arange(num_dofs_, torch::kInt64)
                        .reshape(shape_)
                        .permute(order)
                        .flatten()
                        .contiguous();
    auto position = torch::empty_like(band_order);
    position.index_put_({band_order}, torch::arange(num_dofs_, torch::kInt64));
    auto row = position.index({pair_row_});
    auto col = position.index({pair_col_});
    auto [kl, ku] = bandwidth_from_pairs(row, col);
    if (kl * (kl + ku) < kl_ * (kl_ + ku_)) {
      kl_ = kl;
      ku_ = ku;
      band_row = row;
      band_col = col;
      band_order_ = band_order;
    }
  }
  const int64_t ldab = linalg::banded::factor_ldab(kl_, ku_);
  // linalg::banded::band_offset() of every pair
  band_index_ = band_col * ldab + (kl_ + ku_ + band_row - band_col);
  dense_index_ = pair_row_ * num_dofs_ + pair_col_;

  // Contiguous storage for raw-array kernels
  auto own = [](torch::Tensor& t) {
    if (t.defined())
      t = t.contiguous();
  };
  for (auto* t : {&pair_row_, &pair_col_, &mass_val_, &grad_val_, &band_index_,
         &dense_index_, &basis_integral_, &band_order_}) {
    own(*t);
  }
  build_view();
}

void PatchDiscretization::locate_face_pairs(FaceGeometry& face) const
{
  const int64_t P = pair_row_.size(0);
  auto keys = pair_row_ * num_dofs_ + pair_col_; // sorted (coalesced)
  auto fkeys =
    face.dofs.index({face.pair_a}) * num_dofs_ + face.dofs.index({face.pair_b});
  auto pos = torch::searchsorted(keys, fkeys);
  if (!(keys.index({pos.clamp_max(P - 1)}) == fkeys).all().item<bool>()) {
    throw utils::runtime_error("ttnte::sweep::PatchDiscretization",
      "A face pair has no matching volume pair (unexpected basis support on "
      "the face)");
  }
  face.pair_volume_index = pos;
}

void PatchDiscretization::build_view()
{
  for (auto& face : faces_) {
    for (auto* t :
      {&face.dofs, &face.normal, &face.weights, &face.pair_q, &face.pair_a,
        &face.pair_b, &face.pair_val, &face.pair_volume_index}) {
      if (t->defined())
        *t = t->contiguous();
    }
  }

  view_ = KernelView();
  view_.ndim = ndim_;
  view_.num_dofs = num_dofs_;
  view_.num_pairs = pair_row_.size(0);
  view_.kl = kl_;
  view_.ku = ku_;
  view_.ldab = linalg::banded::factor_ldab(kl_, ku_);
  view_.pair_row = pair_row_.data_ptr<int64_t>();
  view_.pair_col = pair_col_.data_ptr<int64_t>();
  view_.mass = mass_val_.data_ptr<double>();
  view_.grad = grad_val_.data_ptr<double>();
  view_.band_index = band_index_.data_ptr<int64_t>();
  view_.dense_index = dense_index_.data_ptr<int64_t>();
  view_.band_order =
    band_order_.defined() ? band_order_.data_ptr<int64_t>() : nullptr;
  for (const auto& face : faces_) {
    FaceView fv;
    fv.num_dofs = face.dofs.size(0);
    fv.num_points = face.weights.size(0);
    fv.num_pairs = face.pair_q.size(0);
    fv.dofs = face.dofs.data_ptr<int64_t>();
    fv.normal = face.normal.data_ptr<double>();
    fv.weights = face.weights.data_ptr<double>();
    fv.pair_q = face.pair_q.data_ptr<int64_t>();
    fv.pair_a = face.pair_a.data_ptr<int64_t>();
    fv.pair_b = face.pair_b.data_ptr<int64_t>();
    fv.pair_val = face.pair_val.data_ptr<double>();
    fv.pair_volume_index = face.pair_volume_index.data_ptr<int64_t>();
    view_.max_face_points = std::max(view_.max_face_points, fv.num_points);
    view_.faces.push_back(fv);
  }

  // Pack the faces' kernel arrays into one block (8-byte entries, face by
  // face) and repoint the views: the same values, contiguous per unit
  size_t entries = 0;
  for (const auto& face : faces_)
    for (const auto* t : {&face.dofs, &face.normal, &face.weights, &face.pair_q,
           &face.pair_a, &face.pair_b, &face.pair_val, &face.pair_volume_index})
      entries += t->defined() ? static_cast<size_t>(t->numel()) : 0;
  face_arena_ = std::shared_ptr<std::byte[]>(new std::byte[8 * entries]);
  std::byte* at = face_arena_.get();
  auto pack = [&at](const auto* src, int64_t n) {
    using T = std::remove_cv_t<std::remove_pointer_t<decltype(src)>>;
    static_assert(sizeof(T) == 8);
    auto* dst = reinterpret_cast<T*>(at);
    if (n > 0)
      std::memcpy(dst, src, static_cast<size_t>(n) * 8);
    at += 8 * n;
    return static_cast<const T*>(dst);
  };
  auto count = [](const torch::Tensor& t) {
    return t.defined() ? t.numel() : int64_t {0};
  };
  for (size_t i = 0; i < faces_.size(); i++) {
    const auto& face = faces_[i];
    auto& fv = view_.faces[i];
    fv.dofs = pack(fv.dofs, count(face.dofs));
    fv.normal = pack(fv.normal, count(face.normal));
    fv.weights = pack(fv.weights, count(face.weights));
    fv.pair_q = pack(fv.pair_q, count(face.pair_q));
    fv.pair_a = pack(fv.pair_a, count(face.pair_a));
    fv.pair_b = pack(fv.pair_b, count(face.pair_b));
    fv.pair_val = pack(fv.pair_val, count(face.pair_val));
    fv.pair_volume_index =
      pack(fv.pair_volume_index, count(face.pair_volume_index));
  }
}

namespace {

/// @brief evaluate_face() from the face's data alone: its K = ndim - 1
/// tangential bases, the (Nf, ndim) control points and (Nf) control weights
/// (undefined if not rational) of its dofs in C order over `shape`.
FacePoints evaluate_face_data(const std::vector<cad::BSplineBasis>& bases,
  const std::vector<int64_t>& shape, const torch::Tensor& ctrlpts,
  const torch::Tensor& control_weights, int64_t ndim, int64_t dim,
  bool is_upper, double orientation, const torch::Tensor& u)
{
  const std::string ctx = "ttnte::sweep::PatchDiscretization::evaluate_face";
  if (ndim < 2) {
    throw utils::runtime_error(ctx, "1-D patches have point faces");
  }
  auto opts = torch::TensorOptions().dtype(torch::kFloat64);
  const int64_t K = ndim - 1;
  const int64_t Q = u.size(0);
  if (u.dim() != 2 || u.size(1) != K) {
    throw utils::runtime_error(
      ctx, "`u` must be (Q, " + std::to_string(K) + ")");
  }
  auto uu = u.to(opts);

  // Per tangential dimension: (Q, p + 1) values and derivatives of the
  // non-vanishing functions, combined into a (Q, A) tensor product
  auto N = torch::ones({Q, 1}, opts);
  std::vector<torch::Tensor> dN(K, torch::ones({Q, 1}, opts));
  auto index = torch::zeros({Q, 1}, torch::kInt64);
  for (int64_t k = 0; k < K; k++) {
    const auto& basis = bases[k];
    const int64_t p = basis.get_degree();
    auto x = uu.select(1, k).contiguous();
    auto spans = basis.find_spans(x);
    auto val = basis.evaluate(x, spans, 1).to(opts); // (Q, 2, p + 1)
    auto local = (spans - p).to(torch::kInt64).unsqueeze(1) +
                 torch::arange(p + 1, torch::kInt64).unsqueeze(0);
    auto outer = [&](const torch::Tensor& a, const torch::Tensor& b) {
      return (a.unsqueeze(2) * b.unsqueeze(1)).reshape({Q, -1});
    };
    auto v = val.select(1, 0);
    auto dv = val.select(1, 1);
    for (int64_t j = 0; j < K; j++)
      dN[j] = outer(dN[j], j == k ? dv : v);
    N = outer(N, v);
    index =
      (index.unsqueeze(2) * shape[k] + local.unsqueeze(1)).reshape({Q, -1});
  }
  auto dNs = torch::stack(dN, -1); // (Q, A, K)

  FacePoints out;
  out.index = index.contiguous();
  if (control_weights.defined()) {
    // NURBS quotient rule with the face's control weights
    auto w = control_weights.index({index});
    auto W = (w * N).sum(1, true);
    auto dW = (w.unsqueeze(-1) * dNs).sum(1, true);
    out.R = w * N / W;
    dNs =
      (w.unsqueeze(-1) * dNs * W.unsqueeze(-1) - (w * N).unsqueeze(-1) * dW) /
      W.square().unsqueeze(-1);
  } else {
    out.R = N;
  }

  // Points, tangents and the scaled outward normal, as in the constructor
  auto Pf = ctrlpts.index({index}); // (Q, A, phys)
  out.x = torch::einsum("qa,qai->qi", {out.R, Pf});
  auto T = torch::einsum("qak,qai->qki", {dNs, Pf}); // (Q, K, phys)
  const double sign = orientation * (is_upper ? 1.0 : -1.0);
  const double orient = sign * ((dim % 2 != 0) ? -1.0 : 1.0);
  if (ndim == 2) {
    auto t = T.select(1, 0);
    out.normal = orient * torch::stack({t.select(1, 1), -t.select(1, 0)}, 1);
  } else {
    out.normal =
      orient * torch::linalg_cross(T.select(1, 0), T.select(1, 1), -1);
  }
  out.R = out.R.contiguous();
  out.normal = out.normal.contiguous();
  return out;
}

} // namespace

FacePoints PatchDiscretization::evaluate_face(
  int64_t dim, bool is_upper, const torch::Tensor& u) const
{
  if (ndim_ < 2) {
    throw utils::runtime_error(
      "ttnte::sweep::PatchDiscretization::evaluate_face",
      "1-D patches have point faces");
  }
  const auto& face = faces_.at(2 * dim + (is_upper ? 1 : 0));
  std::vector<cad::BSplineBasis> bases;
  for (int64_t d = 0; d < ndim_; d++)
    if (d != dim)
      bases.push_back(bases_[d]);
  return evaluate_face_data(bases, face.shape, ctrlpts_.index({face.dofs}),
    control_weights_.defined() ? control_weights_.index({face.dofs})
                               : torch::Tensor(),
    ndim_, dim, is_upper, orientation_, u);
}

FacePoints PatchDiscretization::evaluate_face(const cad::Patch& face,
  int64_t ndim, int64_t dim, bool is_upper, double orientation,
  const torch::Tensor& u)
{
  auto opts = torch::TensorOptions().dtype(torch::kFloat64);
  const auto& bases = face.get_basis();
  auto sizes = face.get_ctrlpts_sizes();
  std::vector<int64_t> shape(sizes.begin(), sizes.end() - 1);
  // As the constructor reads the patch: control points in float64, then
  // the face's rows
  auto ctrlpts = face.get_ctrlpts().to(opts).reshape({-1, ndim});
  torch::Tensor weights;
  if (face.is_rational())
    weights = face.get_weights().to(opts).reshape({-1});
  return evaluate_face_data(
    std::vector<cad::BSplineBasis>(bases.begin(), bases.end()), shape, ctrlpts,
    weights, ndim, dim, is_upper, orientation, u);
}

void PatchDiscretization::set_face_quadrature(int64_t dim, bool is_upper,
  const torch::Tensor& u, const torch::Tensor& weights,
  const torch::Tensor& normal)
{
  auto opts = torch::TensorOptions().dtype(torch::kFloat64);
  auto& face = faces_.at(2 * dim + (is_upper ? 1 : 0));
  auto fp = evaluate_face(dim, is_upper, u);
  const int64_t Qf = fp.R.size(0);
  const int64_t Af = fp.R.size(1);
  if (weights.numel() != Qf || normal.size(0) != Qf ||
      normal.size(1) != ndim_) {
    throw utils::runtime_error(
      "ttnte::sweep::PatchDiscretization::set_face_quadrature",
      "`weights` must be (Q) and `normal` (Q, ndim)");
  }
  face.normal = normal.to(opts).contiguous();
  face.weights = weights.to(opts).reshape({Qf}).contiguous();
  face.area = (face.normal.norm(2, 1) * face.weights).sum().item<double>();
  face.pair_q = torch::arange(Qf, torch::kInt64)
                  .view({Qf, 1, 1})
                  .expand({Qf, Af, Af})
                  .reshape({-1});
  face.pair_a = fp.index.unsqueeze(2).expand({Qf, Af, Af}).reshape({-1});
  face.pair_b = fp.index.unsqueeze(1).expand({Qf, Af, Af}).reshape({-1});
  face.pair_val = (fp.R.unsqueeze(2) * fp.R.unsqueeze(1)).reshape({-1});
  face.basis_values = fp.R.contiguous();
  face.basis_index = fp.index.contiguous();
  locate_face_pairs(face);
  build_view();
}

torch::Tensor PatchDiscretization::streaming_values(
  const torch::Tensor& omega) const
{
  auto values = -torch::matmul(omega, grad_val_); // (D, P)
  for (const auto& face : faces_) {
    auto c = face.upwind_weights(omega, true); // (D, Qf)
    auto contrib = c.index({Slice(), face.pair_q}) * face.pair_val;
    values.index_add_(1, face.pair_volume_index, contrib);
  }
  return values;
}

torch::Tensor PatchDiscretization::to_band(const torch::Tensor& values) const
{
  const int64_t B = values.size(0);
  const int64_t ldab = linalg::banded::factor_ldab(kl_, ku_);
  auto out = torch::zeros({B, num_dofs_ * ldab}, values.options());
  out.index_copy_(1, band_index_, values);
  return out.view({B, num_dofs_, ldab});
}

torch::Tensor PatchDiscretization::to_dense(const torch::Tensor& values) const
{
  const int64_t B = values.size(0);
  auto out = torch::zeros({B, num_dofs_ * num_dofs_}, values.options());
  out.index_copy_(1, dense_index_, values);
  return out.view({B, num_dofs_, num_dofs_});
}

torch::Tensor PatchDiscretization::apply_mass(const torch::Tensor& x) const
{
  auto y = torch::zeros_like(x);
  y.index_add_(1, pair_row_, x.index_select(1, pair_col_) * mass_val_);
  return y;
}

torch::Tensor PatchDiscretization::local_operator(
  const torch::Tensor& omega, double sigma_t) const
{
  auto values = streaming_values(omega.to(torch::kFloat64).reshape({1, -1}));
  values += sigma_t * mass_val_;
  return to_dense(values)[0];
}

} // namespace ttnte::sweep
