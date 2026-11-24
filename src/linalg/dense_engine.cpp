#include "ttnte/linalg/dense_engine.hpp"
#include "ttnte/linalg/tt_engine.hpp"
#include "ttnte/utils/exception.hpp"
#include <vector>

namespace ttnte::linalg {

namespace {
std::string ctx(const std::string& func)
{
  return "ttnte::linalg::DenseEngine::" + func;
}
} // namespace

DenseEngine::DenseEngine(torch::Tensor tensor) : tensor_(std::move(tensor))
{
  if (!tensor_.defined() || tensor_.dim() < 1)
    throw utils::runtime_error(
      ctx("DenseEngine"), "The tensor must be defined with at least one axis");
}

DenseEngine DenseEngine::zeros(const Modes& m_modes,
  std::optional<torch::Device> device, std::optional<torch::ScalarType> dtype)
{
  auto options = torch::TensorOptions()
                   .device(device.value_or(torch::kCPU))
                   .dtype(dtype.value_or(torch::kFloat64));
  return DenseEngine(torch::zeros(m_modes, options));
}

DenseEngine DenseEngine::ones(const Modes& m_modes,
  std::optional<torch::Device> device, std::optional<torch::ScalarType> dtype)
{
  auto options = torch::TensorOptions()
                   .device(device.value_or(torch::kCPU))
                   .dtype(dtype.value_or(torch::kFloat64));
  return DenseEngine(torch::ones(m_modes, options));
}

// =================================================================
// Device and dtype

DenseEngine DenseEngine::to(
  const torch::TensorOptions& options, bool non_blocking, bool copy) const
{
  return DenseEngine(tensor_.to(options, non_blocking, copy));
}

DenseEngine DenseEngine::to(const torch::Device& device,
  const at::ScalarType& dtype, bool non_blocking, bool copy,
  std::optional<at::MemoryFormat> memory_format) const
{
  return DenseEngine(
    tensor_.to(device, dtype, non_blocking, copy, memory_format));
}

DenseEngine DenseEngine::to(const at::ScalarType& dtype, bool non_blocking,
  bool copy, std::optional<at::MemoryFormat> memory_format) const
{
  return DenseEngine(tensor_.to(dtype, non_blocking, copy, memory_format));
}

DenseEngine DenseEngine::to(const torch::Device& device, bool non_blocking,
  bool copy, std::optional<at::MemoryFormat> memory_format) const
{
  return DenseEngine(tensor_.to(
    device, tensor_.scalar_type(), non_blocking, copy, memory_format));
}

DenseEngine& DenseEngine::to_(
  const torch::TensorOptions& options, bool non_blocking, bool copy)
{
  tensor_ = tensor_.to(options, non_blocking, copy);
  return *this;
}

DenseEngine& DenseEngine::to_(const torch::Device& device,
  const at::ScalarType& dtype, bool non_blocking, bool copy,
  std::optional<at::MemoryFormat> memory_format)
{
  tensor_ = tensor_.to(device, dtype, non_blocking, copy, memory_format);
  return *this;
}

DenseEngine& DenseEngine::to_(const at::ScalarType& dtype, bool non_blocking,
  bool copy, std::optional<at::MemoryFormat> memory_format)
{
  tensor_ = tensor_.to(dtype, non_blocking, copy, memory_format);
  return *this;
}

DenseEngine& DenseEngine::to_(const torch::Device& device, bool non_blocking,
  bool copy, std::optional<at::MemoryFormat> memory_format)
{
  tensor_ = tensor_.to(
    device, tensor_.scalar_type(), non_blocking, copy, memory_format);
  return *this;
}

// =================================================================
// Buffers

void DenseEngine::to_buffer(const torch::Tensor& buffer) const
{
  TORCH_CHECK(buffer.dim() == 1 && buffer.numel() == get_numel(),
    "DenseEngine::to_buffer: buffer must be 1-D with ", get_numel(),
    " entries");
  buffer.copy_(tensor_.reshape(-1), true);
}

void DenseEngine::from_buffer(const torch::Tensor& buffer)
{
  TORCH_CHECK(buffer.dim() == 1 && buffer.numel() == get_numel(),
    "DenseEngine::from_buffer: buffer must be 1-D with ", get_numel(),
    " entries");
  tensor_ = buffer.view(tensor_.sizes());
}

torch::Tensor DenseEngine::pack(const torch::Tensor& buffer) const
{
  const int64_t K = tensor_.dim();
  const int64_t header = 2 + K;
  const int64_t size = header + get_numel();
  torch::Tensor buf;
  if (buffer.defined()) {
    TORCH_CHECK(buffer.dim() == 1 && buffer.numel() == size,
      "DenseEngine::pack: pre-allocated buffer must be 1-D with ", size,
      " entries, got ", buffer.numel());
    buf = buffer;
  } else {
    buf = torch::empty({size}, tensor_.options());
  }
  buf[0] = static_cast<int>(FormatType::DENSE);
  buf[1] = K;
  for (int64_t k = 0; k < K; k++)
    buf[2 + k] = tensor_.size(k);
  buf.narrow(0, header, get_numel()).copy_(tensor_.reshape(-1));
  return buf;
}

DenseEngine DenseEngine::unpack(const torch::Tensor& buffer)
{
  TORCH_CHECK(buffer.dim() == 1, "DenseEngine::unpack: buffer must be 1-D");
  TORCH_CHECK(
    static_cast<FormatType>(buffer[0].item<int64_t>()) == FormatType::DENSE,
    "DenseEngine::unpack: not a dense buffer");
  const int64_t K = buffer[1].item<int64_t>();
  std::vector<int64_t> shape(K);
  int64_t numel = 1;
  for (int64_t k = 0; k < K; k++) {
    shape[k] = buffer[2 + k].item<int64_t>();
    numel *= shape[k];
  }
  return DenseEngine(buffer.narrow(0, 2 + K, numel).reshape(shape).clone());
}

// =================================================================
// Shape operations

DenseEngine& DenseEngine::neg_()
{
  tensor_ = -tensor_;
  return *this;
}

namespace {
/// @return The m-mode axis named by `dim` (layout of TTEngine::narrow_), or
/// -1 for an n-mode (always size 1 for a state).
int64_t m_axis(size_t dim, bool interleaved, int64_t K)
{
  const auto d = static_cast<int64_t>(dim);
  TORCH_CHECK(
    d < 2 * K, "DenseEngine: dim ", dim, " out of range for ", 2 * K, " modes");
  if (interleaved)
    return d % 2 == 0 ? d / 2 : -1;
  return d < K ? d : -1;
}
} // namespace

DenseEngine& DenseEngine::narrow_(
  size_t dim, int64_t start, int64_t length, bool interleaved)
{
  const int64_t axis = m_axis(dim, interleaved, tensor_.dim());
  if (axis < 0) {
    TORCH_CHECK((start == 0 || start == -1) && length == 1,
      "DenseEngine::narrow_: an n-mode has size 1");
    return *this;
  }
  const int64_t size = tensor_.size(axis);
  const int64_t first = start < 0 ? size + start : start;
  TORCH_CHECK(first >= 0 && first + length <= size,
    "DenseEngine::narrow_: ", "start ", start, " and length ", length,
    " out of range for mode size ", size);
  tensor_ = tensor_.narrow(axis, first, length);
  return *this;
}

DenseEngine DenseEngine::narrow(
  size_t dim, int64_t start, int64_t length, bool interleaved) const
{
  DenseEngine out = *this;
  return out.narrow_(dim, start, length, interleaved);
}

DenseEngine& DenseEngine::flip_(at::IntArrayRef dims, bool interleaved)
{
  std::vector<int64_t> axes;
  for (int64_t d : dims) {
    const int64_t axis =
      m_axis(static_cast<size_t>(d), interleaved, tensor_.dim());
    if (axis >= 0)
      axes.push_back(axis);
  }
  if (!axes.empty())
    tensor_ = tensor_.flip(axes);
  return *this;
}

DenseEngine DenseEngine::flip(at::IntArrayRef dims, bool interleaved) const
{
  DenseEngine out = *this;
  return out.flip_(dims, interleaved);
}

DenseEngine& DenseEngine::permute_(at::IntArrayRef dims, double, int64_t)
{
  TORCH_CHECK(static_cast<int64_t>(dims.size()) == tensor_.dim(),
    "DenseEngine::permute_: `dims` length must equal the number of modes");
  tensor_ = tensor_.permute(dims).contiguous();
  return *this;
}

DenseEngine DenseEngine::permute(
  at::IntArrayRef dims, double eps, int64_t max_rank) const
{
  DenseEngine out = *this;
  return out.permute_(dims, eps, max_rank);
}

// =================================================================
// Arithmetic with another dense state

namespace {
void check_same_shape(const DenseEngine& a, const DenseEngine& b)
{
  TORCH_CHECK(a.get_tensor().sizes() == b.get_tensor().sizes(),
    "DenseEngine: operands of different mode sizes ", a.get_tensor().sizes(),
    " and ", b.get_tensor().sizes());
}
} // namespace

DenseEngine& DenseEngine::operator+=(const DenseEngine& other)
{
  check_same_shape(*this, other);
  tensor_ = tensor_ + other.tensor_;
  return *this;
}

DenseEngine& DenseEngine::operator-=(const DenseEngine& other)
{
  check_same_shape(*this, other);
  tensor_ = tensor_ - other.tensor_;
  return *this;
}

DenseEngine& DenseEngine::operator*=(const DenseEngine& other)
{
  check_same_shape(*this, other);
  tensor_ = tensor_ * other.tensor_;
  return *this;
}

DenseEngine& DenseEngine::operator/=(const DenseEngine& other)
{
  check_same_shape(*this, other);
  tensor_ = tensor_ / other.tensor_;
  return *this;
}

DenseEngine::Modes DenseEngine::get_m_modes() const
{
  return Modes(tensor_.sizes().begin(), tensor_.sizes().end());
}

// =================================================================
// TT-matrix times dense vector

DenseEngine mv(const TTEngine& A, const DenseEngine& x)
{
  const auto& cores = A.get_cores();
  const int64_t K = static_cast<int64_t>(cores.size());
  const auto& X = x.get_tensor();
  TORCH_CHECK(X.dim() == K, "mv(TTEngine, DenseEngine): the vector has ",
    X.dim(), " modes, the operator ", K, " cores");
  for (int64_t k = 0; k < K; k++)
    TORCH_CHECK(cores[k].size(2) == X.size(k),
      "mv(TTEngine, DenseEngine): ", "core ", k, " n-mode ", cores[k].size(2),
      " vs the vector's mode ", X.size(k));
  // T: (r_k, n_k, ..., n_{K-1}, m_0, ..., m_{k-1})
  auto T = X.to(cores[0].options()).unsqueeze(0);
  for (int64_t k = 0; k < K; k++) {
    // (m_k, r_{k+1}, n_{k+1}.., m_0..m_{k-1}) -> r first, m_k last
    T = torch::tensordot(cores[k], T, {0, 2}, {0, 1});
    T = T.movedim(1, 0).movedim(1, -1);
  }
  return DenseEngine(T.squeeze(0).contiguous());
}

} // namespace ttnte::linalg
