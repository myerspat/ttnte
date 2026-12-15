#include "ttnte/linalg/state.hpp"
#include "ttnte/utils/exception.hpp"
#include <algorithm>
#include <cstring>
#include <numeric>
#include <set>

namespace ttnte::linalg {

namespace {

using tensor::Dimension;
using tensor::Layout;

/// @return A state core (r_l, m[, 1], r_r) as (r_l, m, r_r) (a view: the
/// n-mode of a state is 1).
torch::Tensor as3(const torch::Tensor& core)
{
  return core.dim() == 4
           ? core.reshape({core.size(0), core.size(1), core.size(3)})
           : core;
}

/// @return (r_l, m, r_r) in the engine's core form (r_l, m, 1, r_r) (the
/// TTEngine constructor makes every core 4-D).
torch::Tensor from3(const torch::Tensor& core)
{
  return core.reshape({core.size(0), core.size(1), 1, core.size(2)});
}

/// @return Core `core` (r_l, m, r_r) as (r_l, s_0, ..., s_{q-1}, r_r), the
/// sizes of the layout core's indices.
torch::Tensor split_core(const torch::Tensor& core, const Layout::Core& indices)
{
  std::vector<int64_t> shape {core.size(0)};
  for (const auto& idx : indices)
    shape.push_back(idx.size());
  shape.push_back(core.size(2));
  return core.reshape(shape);
}

/// @return The position of `dim` among a core's indices, or -1.
int64_t position_in(const Layout::Core& indices, Dimension dim)
{
  for (size_t j = 0; j < indices.size(); j++)
    if (indices[j].dimension() == dim)
      return static_cast<int64_t>(j);
  return -1;
}

int64_t product(const std::vector<int64_t>& sizes)
{
  int64_t p = 1;
  for (int64_t s : sizes)
    p *= s;
  return p;
}

} // namespace

// =================================================================
// Public methods

void State::to_buffer(const torch::Tensor& buffer) const
{
  std::visit([&](const auto& v) { v.to_buffer(buffer); }, get_variant());
}

void State::from_buffer(const torch::Tensor& buffer)
{
  std::visit([&](auto& v) { v.from_buffer(buffer); }, get_variant());
}

State& State::to_(
  const torch::TensorOptions& options, bool non_blocking, bool copy)
{
  std::visit(
    [&](auto& v) { v.to_(options, non_blocking, copy); }, data_->vector_);
  return *this;
}

State& State::to_(const torch::Device& device, const at::ScalarType& dtype,
  bool non_blocking, bool copy, std::optional<at::MemoryFormat> memory_format)
{
  std::visit(
    [&](auto& v) { v.to_(device, dtype, non_blocking, copy, memory_format); },
    data_->vector_);
  return *this;
}

State& State::to_(const at::ScalarType& dtype, bool non_blocking, bool copy,
  std::optional<at::MemoryFormat> memory_format)
{
  std::visit([&](auto& v) { v.to_(dtype, non_blocking, copy, memory_format); },
    data_->vector_);
  return *this;
}

State& State::to_(const torch::Device& device, bool non_blocking, bool copy,
  std::optional<at::MemoryFormat> memory_format)
{
  std::visit([&](auto& v) { v.to_(device, non_blocking, copy, memory_format); },
    data_->vector_);
  return *this;
}

// =================================================================
// Layout

const tensor::Layout& State::require_layout(const std::string& func_name) const
{
  const auto& layout = get_layout();
  if (!layout.has_value())
    throw utils::runtime_error(*this, error_context(func_name),
      "The state has no layout (set_layout() first)");
  return *layout;
}

State State::derived(
  StateData::VectorVariant vector, std::optional<tensor::Layout> layout) const
{
  return State(
    c10::make_intrusive<StateData>(std::move(vector), std::move(layout)),
    label_.is_user_defined() ? label_.clone() : Label::create_internal());
}

std::optional<tensor::Layout> State::detail_common_layout(
  const State& a, const State& b)
{
  return detail::common_layout(a, b);
}

namespace detail {
DenseEngine densify(const TTEngine& tt)
{
  const auto m = tt.get_m_modes();
  return DenseEngine(tt.to_dense().reshape(m));
}

std::optional<tensor::Layout> common_layout(const State& a, const State& b)
{
  const auto& la = a.get_layout();
  const auto& lb = b.get_layout();
  if (la.has_value() && lb.has_value() && *la != *lb)
    throw utils::runtime_error("ttnte::linalg::State",
      "States with different layouts (" + la->to_string() + " and " +
        lb->to_string() + ")");
  return la.has_value() ? la : lb;
}
} // namespace detail

// In-place arithmetic with another State: in place when both engines are of
// one kind; a TT meeting a dense engine becomes dense
#define TTNTE_STATE_INPLACE(OP, BINARY)                                        \
  State& State::operator OP(const State& other)                                \
  {                                                                            \
    auto layout = detail::common_layout(*this, other);                         \
    if (get_variant().index() == other.get_variant().index()) {                \
      std::visit(                                                              \
        [&](auto& v0, const auto& v1) {                                        \
          if constexpr (std::is_same_v<std::decay_t<decltype(v0)>,             \
                          std::decay_t<decltype(v1)>>)                         \
            v0 OP v1;                                                          \
        },                                                                     \
        get_variant(), other.get_variant());                                   \
    } else {                                                                   \
      get_data()->vector_ = detail::visit_common(                              \
        *this, other, [](const auto& v0, const auto& v1) {                     \
          return v0 BINARY v1;                                                 \
        }).get_variant();                                                      \
    }                                                                          \
    get_data()->layout_ = std::move(layout);                                   \
    return *this;                                                              \
  }
TTNTE_STATE_INPLACE(+=, +)
TTNTE_STATE_INPLACE(-=, -)
TTNTE_STATE_INPLACE(*=, *)
TTNTE_STATE_INPLACE(/=, /)
#undef TTNTE_STATE_INPLACE

void State::set_layout(std::optional<tensor::Layout> layout)
{
  if (layout.has_value()) {
    const auto modes = std::visit(
      [](const auto& v) {
        auto m = v.get_m_modes();
        return std::vector<int64_t>(m.begin(), m.end());
      },
      get_variant());
    if (layout->num_cores() != modes.size())
      throw utils::runtime_error(*this, error_context("set_layout"),
        "Layout " + layout->to_string() + " has " +
          std::to_string(layout->num_cores()) + " cores, the state " +
          std::to_string(modes.size()) + " modes");
    for (size_t k = 0; k < modes.size(); k++) {
      for (const auto& idx : layout->core(k))
        if (idx.is_symbolic())
          throw utils::runtime_error(*this, error_context("set_layout"),
            "Index " + idx.name() + " of layout " + layout->to_string() +
              " has no size");
      if (layout->core_size(k) != modes[k])
        throw utils::runtime_error(*this, error_context("set_layout"),
          "Core " + std::to_string(k) + " of layout " + layout->to_string() +
            " has size " + std::to_string(layout->core_size(k)) +
            ", the state's mode " + std::to_string(modes[k]));
    }
  }
  get_data()->layout_ = std::move(layout);
}

State& State::narrow_(tensor::Dimension dim, int64_t start, int64_t length)
{
  State out = narrow(dim, start, length);
  get_data()->vector_ = std::move(out.get_data()->vector_);
  get_data()->layout_ = std::move(out.get_data()->layout_);
  return *this;
}

State State::narrow(tensor::Dimension dim, int64_t start, int64_t length) const
{
  const auto& layout = require_layout("narrow");
  const TTEngine empty_tt;
  const auto& tt = is_dense() ? empty_tt : as_tt();
  const int64_t k = dim == Dimension::OTHER ? -1 : layout.core_of(dim);
  if (k < 0)
    throw utils::runtime_error(*this, error_context("narrow"),
      "Dimension " + tensor::dimension_name(dim) + " is not in layout " +
        layout.to_string());
  const auto& indices = layout.core(k);
  const int64_t j = position_in(indices, dim);
  const int64_t size = indices[j].size();
  const int64_t first = start < 0 ? size + start : start;
  if (length < 1 || first < 0 || first + length > size)
    throw utils::runtime_error(*this, error_context("narrow"),
      "Range [" + std::to_string(start) + ", +" + std::to_string(length) +
        ") out of bounds for " + indices[j].name() + " of size " +
        std::to_string(size));

  if (is_dense()) {
    // One axis per index, narrow, back to one axis per core
    const auto& T = as_dense().get_tensor();
    std::vector<int64_t> full;
    int64_t axis = 0;
    for (size_t c = 0; c < layout.num_cores(); c++) {
      if (static_cast<int64_t>(c) == k)
        axis = static_cast<int64_t>(full.size()) + j;
      for (const auto& idx : layout.core(c))
        full.push_back(idx.size());
    }
    const auto narrowed = layout.with_sizes({{dim, length}});
    std::vector<int64_t> shape;
    for (size_t c = 0; c < narrowed.num_cores(); c++)
      shape.push_back(narrowed.core_size(c));
    return derived(
      DenseEngine(T.reshape(full).narrow(axis, first, length).reshape(shape)),
      narrowed);
  }
  const auto core = as3(tt[k]);
  auto cut = split_core(core, indices).narrow(1 + j, first, length);
  auto cores = tt.get_cores();
  cores[k] = from3(cut.reshape({core.size(0), -1, core.size(2)}));
  // Unchecked, as TTEngine::narrow_: the narrowed core stays a view of the
  // original when the index is its core's first (or only) one
  return derived(
    TTEngine(cores, /*check_cores=*/false), layout.with_sizes({{dim, length}}));
}

State State::contract(const std::vector<tensor::Dimension>& dims,
  const torch::Tensor& weights) const
{
  const auto& layout = require_layout("contract");
  const TTEngine empty_tt;
  const auto& tt = is_dense() ? empty_tt : as_tt();
  const int64_t K = static_cast<int64_t>(layout.num_cores());
  auto fail = [&](const std::string& msg) {
    return utils::runtime_error(*this, error_context("contract"), msg);
  };

  // Which indices, and the weights' axes
  if (dims.empty())
    throw fail("No dimensions to contract");
  if (weights.dim() != static_cast<int64_t>(dims.size()))
    throw fail("`weights` needs one axis per dimension (" +
               std::to_string(dims.size()) + "), it has " +
               std::to_string(weights.dim()));
  std::set<Dimension> contracted;
  int64_t k0 = K, k1 = -1;
  for (size_t i = 0; i < dims.size(); i++) {
    const Dimension d = dims[i];
    const int64_t k = d == Dimension::OTHER ? -1 : layout.core_of(d);
    if (k < 0)
      throw fail("Dimension " + tensor::dimension_name(d) +
                 " is not in layout " + layout.to_string());
    if (!contracted.insert(d).second)
      throw fail("Dimension " + tensor::dimension_name(d) + " given twice");
    const auto& idx = layout.core(k)[position_in(layout.core(k), d)];
    if (weights.size(i) != idx.size())
      throw fail("`weights` axis " + std::to_string(i) + " has size " +
                 std::to_string(weights.size(i)) + ", " + idx.name() + " has " +
                 std::to_string(idx.size()));
    k0 = std::min(k0, k);
    k1 = std::max(k1, k);
  }
  auto is_contracted = [&](const tensor::Index& idx) {
    return contracted.count(idx.dimension()) > 0;
  };
  if (is_dense()) {
    // One axis per index: a tensordot, then the kept indices' cores
    const auto indices = layout.indices();
    std::vector<int64_t> full, axes;
    for (const auto& idx : indices)
      full.push_back(idx.size());
    for (Dimension d : dims)
      axes.push_back(static_cast<int64_t>(
        std::find_if(indices.begin(), indices.end(),
          [d](const tensor::Index& idx) { return idx.dimension() == d; }) -
        indices.begin()));
    const auto& T = as_dense().get_tensor();
    std::vector<int64_t> w_axes(dims.size());
    std::iota(w_axes.begin(), w_axes.end(), 0);
    auto R =
      torch::tensordot(T.reshape(full), weights.to(T.options()), axes, w_axes);
    std::vector<Layout::Core> lcores;
    std::vector<int64_t> shape;
    for (size_t c = 0; c < layout.num_cores(); c++) {
      Layout::Core kept;
      int64_t size = 1;
      for (const auto& idx : layout.core(c))
        if (!is_contracted(idx)) {
          kept.push_back(idx);
          size *= idx.size();
        }
      if (!kept.empty()) {
        lcores.push_back(kept);
        shape.push_back(size);
      }
    }
    if (lcores.empty())
      throw fail("Every index would be contracted (use sum())");
    return derived(DenseEngine(R.reshape(shape).contiguous()), Layout(lcores));
  }
  // The weights with their axes in layout order (cores k0..k1, each core's
  // contracted indices in order)
  std::vector<int64_t> perm;
  for (int64_t k = k0; k <= k1; k++)
    for (const auto& idx : layout.core(k))
      if (is_contracted(idx))
        perm.push_back(static_cast<int64_t>(
          std::find(dims.begin(), dims.end(), idx.dimension()) - dims.begin()));
  const auto W = weights.to(tt[0].options()).permute(perm).contiguous();

  // A core as (r_l, kept, contracted, r_r), its kept indices in order
  struct Parts {
    torch::Tensor t;
    int64_t kept = 1, cont = 1;
    Layout::Core kept_indices;
  };
  auto parts = [&](int64_t k) {
    const auto& indices = layout.core(k);
    auto t = split_core(as3(tt[k]), indices);
    std::vector<int64_t> order {0}, cont_axes;
    Parts p;
    for (size_t j = 0; j < indices.size(); j++) {
      if (is_contracted(indices[j])) {
        cont_axes.push_back(1 + j);
        p.cont *= indices[j].size();
      } else {
        order.push_back(1 + j);
        p.kept *= indices[j].size();
        p.kept_indices.push_back(indices[j]);
      }
    }
    order.insert(order.end(), cont_axes.begin(), cont_axes.end());
    order.push_back(t.dim() - 1);
    p.t = t.permute(order).reshape({t.size(0), p.kept, p.cont, t.size(-1)});
    return p;
  };
  std::vector<Parts> P;
  int64_t total = 1;
  for (int64_t k = k0; k <= k1; k++) {
    P.push_back(parts(k));
    total *= P.back().cont;
  }

  // The cores k0..k1 as one core (a, kept, c). Cores between the first and
  // the last may hold kept indices: the partial contraction T carries them
  // with the weights' axes not yet contracted (`rest`). The sweep starts at
  // the end whose core contracts more of W, so `rest` is the smaller of the
  // two (e.g. mu|E|(gamma,x) starts at (gamma,x) and carries only mu).
  torch::Tensor merged;
  Layout::Core kept_indices;
  const int64_t n = static_cast<int64_t>(P.size());
  if (P.front().cont >= P.back().cont) {
    // Left to right: T (a, kept so far, rest, b)
    auto T = torch::einsum(
      "akib,ir->akrb", {P[0].t, W.reshape({P[0].cont, total / P[0].cont})});
    kept_indices = P[0].kept_indices;
    for (int64_t j = 1; j < n; j++) {
      const auto& p = P[j];
      T = T.reshape({T.size(0), T.size(1), p.cont, -1, T.size(-1)});
      T = torch::einsum("aKjrb,bkjd->aKkrd", {T, p.t});
      T = T.reshape({T.size(0), -1, T.size(3), T.size(4)});
      kept_indices.insert(
        kept_indices.end(), p.kept_indices.begin(), p.kept_indices.end());
    }
    merged = T.reshape({T.size(0), T.size(1), T.size(3)});
  } else {
    // Right to left: T (a, rest, kept so far, b)
    const auto& last = P.back();
    auto T = torch::einsum(
      "akib,ri->arkb", {last.t, W.reshape({total / last.cont, last.cont})});
    kept_indices = last.kept_indices;
    for (int64_t j = n - 2; j >= 0; j--) {
      const auto& p = P[j];
      T = T.reshape({T.size(0), -1, p.cont, T.size(2), T.size(3)});
      T = torch::einsum("dkja,arjKb->drkKb", {p.t, T});
      T = T.reshape({T.size(0), T.size(1), -1, T.size(4)});
      kept_indices.insert(
        kept_indices.begin(), p.kept_indices.begin(), p.kept_indices.end());
    }
    merged = T.reshape({T.size(0), T.size(2), T.size(3)});
  }

  // Replace cores k0..k1
  Layout::Core none;
  TTEngine::Tensors cores;
  std::vector<Layout::Core> lcores;
  for (int64_t k = 0; k < k0; k++) {
    cores.push_back(as3(tt[k]));
    lcores.push_back(layout.core(k));
  }
  if (!kept_indices.empty()) {
    cores.push_back(merged);
    lcores.push_back(kept_indices);
    for (int64_t k = k1 + 1; k < K; k++) {
      cores.push_back(as3(tt[k]));
      lcores.push_back(layout.core(k));
    }
  } else {
    // Nothing kept: absorb the (r_l, r_r) matrix into a neighbor
    const auto M = merged.reshape({merged.size(0), merged.size(2)});
    if (k1 + 1 < K) {
      cores.push_back(torch::einsum("ac,cmd->amd", {M, as3(tt[k1 + 1])}));
      lcores.push_back(layout.core(k1 + 1));
      for (int64_t k = k1 + 2; k < K; k++) {
        cores.push_back(as3(tt[k]));
        lcores.push_back(layout.core(k));
      }
    } else if (k0 > 0) {
      cores.back() = torch::einsum("xma,ac->xmc", {cores.back(), M});
    } else {
      throw fail("Every index would be contracted (use sum())");
    }
  }
  for (auto& core : cores)
    core = from3(core.contiguous());
  return derived(TTEngine(cores), Layout(lcores));
}

torch::Tensor State::to_dense(const std::vector<tensor::Dimension>& order) const
{
  const auto& layout = require_layout("to_dense");
  const auto indices = layout.indices();
  std::vector<int64_t> shape, perm;
  for (const auto& idx : indices)
    shape.push_back(idx.size());
  if (order.size() != indices.size())
    throw utils::runtime_error(*this, error_context("to_dense"),
      "`order` must list every dimension of layout " + layout.to_string());
  std::set<Dimension> seen;
  for (Dimension d : order) {
    auto it = std::find_if(indices.begin(), indices.end(),
      [d](const tensor::Index& idx) { return idx.dimension() == d; });
    if (d == Dimension::OTHER || it == indices.end() || !seen.insert(d).second)
      throw utils::runtime_error(*this, error_context("to_dense"),
        "`order` must list every dimension of layout " + layout.to_string() +
          " once (" + tensor::dimension_name(d) + ")");
    perm.push_back(static_cast<int64_t>(it - indices.begin()));
  }
  return to_dense().reshape(shape).permute(perm);
}

State State::to(
  const torch::TensorOptions& options, bool non_blocking, bool copy) const
{
  auto new_variant = std::visit(
    [&](const auto& v) -> StateData::VectorVariant {
      return v.to(options, non_blocking, copy);
    },
    data_->vector_);

  return derived(std::move(new_variant), data_->layout_);
}

State State::to(const torch::Device& device, const at::ScalarType& dtype,
  bool non_blocking, bool copy,
  std::optional<at::MemoryFormat> memory_format) const
{
  auto new_variant = std::visit(
    [&](const auto& v) -> StateData::VectorVariant {
      return v.to(device, dtype, non_blocking, copy);
    },
    data_->vector_);

  return derived(std::move(new_variant), data_->layout_);
}

State State::to(const at::ScalarType& dtype, bool non_blocking, bool copy,
  std::optional<at::MemoryFormat> memory_format) const
{
  auto new_variant = std::visit(
    [&](const auto& v) -> StateData::VectorVariant {
      return v.to(dtype, non_blocking, copy);
    },
    data_->vector_);

  return derived(std::move(new_variant), data_->layout_);
}

State State::to(const torch::Device& device, bool non_blocking, bool copy,
  std::optional<at::MemoryFormat> memory_format) const
{
  auto new_variant = std::visit(
    [&](const auto& v) -> StateData::VectorVariant {
      return v.to(device, non_blocking, copy);
    },
    data_->vector_);

  return derived(std::move(new_variant), data_->layout_);
}

State& State::neg_()
{
  std::visit([](auto& v) { v.neg_(); }, data_->vector_);
  return *this;
}

int64_t State::ndimension() const
{
  return std::visit(
    [](const auto& v) -> int64_t {
      using T = std::decay_t<decltype(v)>;
      if constexpr (std::is_same_v<T, TTEngine>) {
        return v.ndimension() - v.size();
      } else {
        return v.ndimension();
      }
    },
    get_variant());
}

State& State::narrow_(size_t dim, int64_t start, int64_t length)
{
  State out = narrow(dim, start, length);
  get_data()->vector_ = std::move(out.get_data()->vector_);
  get_data()->layout_ = std::move(out.get_data()->layout_);
  return *this;
}

State State::narrow(size_t dim, int64_t start, int64_t length) const
{
  const auto& layout = get_layout();
  if (layout.has_value()) {
    // Only a single-index core can be narrowed by position
    if (dim >= layout->num_cores() || layout->core(dim).size() != 1)
      throw utils::runtime_error(*this, error_context("narrow"),
        "Core " + std::to_string(dim) + " of layout " + layout->to_string() +
          " is not a single index: narrow by Dimension");
    return narrow(layout->core(dim)[0].dimension(), start, length);
  }
  return std::visit(
    [dim, start, length](
      const auto& v) -> State { return State(v.narrow(dim, start, length)); },
    get_variant());
}

State& State::flip_(at::IntArrayRef dims, bool interleaved)
{
  std::visit([dims, interleaved](auto& v) { v.flip_(dims, interleaved); },
    get_variant());
  return *this;
}

State State::flip(at::IntArrayRef dims, bool interleaved) const
{
  return detail::with_layout(std::visit(
                               [dims, interleaved](const auto& v) -> State {
                                 return State(v.flip(dims, interleaved));
                               },
                               get_variant()),
    get_layout());
}

namespace {
/// @return `layout` with its cores reordered: core k is old core dims[k].
std::optional<Layout> permuted(
  const std::optional<Layout>& layout, at::IntArrayRef dims)
{
  if (!layout.has_value())
    return std::nullopt;
  std::vector<Layout::Core> cores;
  for (int64_t d : dims)
    cores.push_back(layout->core(static_cast<size_t>(d)));
  return Layout(cores);
}
} // namespace

State& State::permute_(at::IntArrayRef dims, double eps, int64_t max_rank)
{
  auto layout = permuted(get_layout(), dims);
  std::visit(
    [dims, eps, max_rank](auto& v) { v.permute_(dims, eps, max_rank); },
    get_variant());
  get_data()->layout_ = std::move(layout);
  return *this;
}

State State::permute(at::IntArrayRef dims, double eps, int64_t max_rank) const
{
  return detail::with_layout(std::visit(
                               [dims, eps, max_rank](const auto& v) -> State {
                                 return State(v.permute(dims, eps, max_rank));
                               },
                               get_variant()),
    permuted(get_layout(), dims));
}

State& State::round_(double eps, int64_t max_rank)
{
  std::visit(
    [eps, max_rank](auto& v) {
      using Type = std::decay_t<decltype(v)>;
      if constexpr (std::is_same_v<Type, TTEngine>) {
        v.round_(eps, max_rank);
      }
    },
    get_variant());

  return *this;
}

State State::round(double eps, int64_t max_rank) const
{
  return detail::with_layout(std::visit(
                               [eps, max_rank](const auto& v) {
                                 using Type = std::decay_t<decltype(v)>;
                                 Type r;

                                 if constexpr (std::is_same_v<Type, TTEngine>) {
                                   r = v.round(eps, max_rank);
                                 } else {
                                   r = v;
                                 }

                                 return State(std::move(r));
                               },
                               get_variant()),
    get_layout());
}

torch::Tensor State::pack(const torch::Tensor& buffer) const
{
  if (!defined())
    throw utils::runtime_error(error_context("pack"), "State is undefined");
  // TODO: put the layout on the wire when a laid-out state is communicated
  if (get_layout().has_value())
    throw utils::runtime_error(*this, error_context("pack"),
      "The layout is not serialized yet: clear it (set_layout(None)) to pack");
  return std::visit(
    [&buffer](const auto& v) { return v.pack(buffer); }, get_variant());
}

State State::unpack(const torch::Tensor& buffer)
{
  TORCH_CHECK(buffer.dim() == 1, "State::unpack: buffer must be a 1D tensor");

  const auto format_id = static_cast<FormatType>(buffer[0].item<int64_t>());
  switch (format_id) {
  case FormatType::TENSOR_TRAIN:
    return State(TTEngine::unpack(buffer));
  case FormatType::DENSE:
    return State(DenseEngine::unpack(buffer));
  default:
    throw utils::runtime_error("ttnte::linalg::State::unpack",
      "Unknown format_id in buffer: " +
        std::to_string(static_cast<int>(format_id)));
  }
}

State State::zeros(FormatType fmt, const c10::SmallVector<int64_t, 6>& m_modes,
  std::optional<torch::Device> device, std::optional<torch::ScalarType> dtype,
  std::optional<std::string> label)
{
  switch (fmt) {
  case linalg::FormatType::TENSOR_TRAIN:
    return State(TTEngine::zeros(m_modes, device, dtype), label);
  case linalg::FormatType::DENSE:
    return State(DenseEngine::zeros(m_modes, device, dtype), label);
  default:
    throw utils::runtime_error(error_context("zeros"), "Format not supported");
  }
}

State State::ones(FormatType fmt, const c10::SmallVector<int64_t, 6>& m_modes,
  std::optional<torch::Device> device, std::optional<torch::ScalarType> dtype,
  std::optional<std::string> label)
{
  switch (fmt) {
  case linalg::FormatType::TENSOR_TRAIN:
    return State(TTEngine::ones(m_modes, device, dtype), label);
  case linalg::FormatType::DENSE:
    return State(DenseEngine::ones(m_modes, device, dtype), label);
  default:
    throw utils::runtime_error(error_context("ones"), "Format not supported");
  }
}

double State::get_compression() const
{
  return std::visit(
    [](const auto& v) {
      using type = std::decay_t<decltype(v)>;
      if constexpr (std::is_same_v<type, TTEngine>) {
        return v.get_compression();
      }
      return 1.0;
    },
    get_variant());
}

torch::Tensor State::to_dense() const
{
  return std::visit(
    [&](const auto& v) -> torch::Tensor {
      using type = std::decay_t<decltype(v)>;
      return v.to_dense();
    },
    get_variant());
}

} // namespace ttnte::linalg
