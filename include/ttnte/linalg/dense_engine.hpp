#pragma once

#include "ttnte/linalg/format_type.hpp"
#include <c10/util/SmallVector.h>
#include <limits>
#include <optional>
#include <torch/torch.h>
#include <type_traits>

namespace ttnte::linalg {

/// @brief A state held as one dense tensor, one axis per mode: the format of
/// a field that is not low rank (e.g. the full-rank sweep's angular flux).
///
/// It offers the TTEngine interface a State uses (device/dtype transfers,
/// narrow, flip, permute, arithmetic, pack/unpack), with dense semantics:
/// rounding is a no-op, permute reorders axes exactly, and its "m-modes" are
/// the tensor's axes, so a tensor::Layout describes it as it describes a TT
/// (axis k holds the indices of the layout's core k, merged in order).
class DenseEngine {
public:
  // =================================================================
  // Public types
  using Modes = c10::SmallVector<int64_t, 6>;

private:
  // =================================================================
  // Private data
  torch::Tensor tensor_;

public:
  // =================================================================
  // Public constructors
  DenseEngine() = default;
  /// @param tensor The values, one axis per mode (at least one axis).
  /// @throws ttnte::utils::runtime_error If `tensor` is undefined or 0-d.
  explicit DenseEngine(torch::Tensor tensor);

  /// @return The zero (or one) tensor of the given mode sizes.
  static DenseEngine zeros(const Modes& m_modes,
    std::optional<torch::Device> device = std::nullopt,
    std::optional<torch::ScalarType> dtype = std::nullopt);
  static DenseEngine ones(const Modes& m_modes,
    std::optional<torch::Device> device = std::nullopt,
    std::optional<torch::ScalarType> dtype = std::nullopt);

  // =================================================================
  // Device and dtype
  DenseEngine to(const torch::TensorOptions& options, bool non_blocking = false,
    bool copy = false) const;
  DenseEngine to(const torch::Device& device, const at::ScalarType& dtype,
    bool non_blocking = false, bool copy = false,
    std::optional<at::MemoryFormat> memory_format = std::nullopt) const;
  DenseEngine to(const at::ScalarType& dtype, bool non_blocking = false,
    bool copy = false,
    std::optional<at::MemoryFormat> memory_format = std::nullopt) const;
  DenseEngine to(const torch::Device& device, bool non_blocking = false,
    bool copy = false,
    std::optional<at::MemoryFormat> memory_format = std::nullopt) const;
  DenseEngine& to_(const torch::TensorOptions& options,
    bool non_blocking = false, bool copy = false);
  DenseEngine& to_(const torch::Device& device, const at::ScalarType& dtype,
    bool non_blocking = false, bool copy = false,
    std::optional<at::MemoryFormat> memory_format = std::nullopt);
  DenseEngine& to_(const at::ScalarType& dtype, bool non_blocking = false,
    bool copy = false,
    std::optional<at::MemoryFormat> memory_format = std::nullopt);
  DenseEngine& to_(const torch::Device& device, bool non_blocking = false,
    bool copy = false,
    std::optional<at::MemoryFormat> memory_format = std::nullopt);

  // =================================================================
  // Public methods
  double sum() const { return tensor_.sum().item<double>(); }
  double norm() const { return tensor_.norm().item<double>(); }
  /// @return The tensor itself (a dense state is already dense).
  torch::Tensor to_dense() const { return tensor_; }

  /// @brief Copy the values into a 1-D buffer of get_numel() entries.
  void to_buffer(const torch::Tensor& buffer) const;
  /// @brief Take the values from a 1-D buffer (a view of it).
  void from_buffer(const torch::Tensor& buffer);
  /// @brief Serialize to [FormatType::DENSE, K, m_0..m_{K-1}, values].
  torch::Tensor pack(const torch::Tensor& buffer = torch::Tensor()) const;
  /// @brief Inverse of pack().
  static DenseEngine unpack(const torch::Tensor& buffer);

  DenseEngine& neg_();
  /// @brief Narrow mode `dim` (dims >= K name the TT n-modes, always 1 for a
  /// state: only the whole range is accepted). `interleaved` as TTEngine.
  DenseEngine& narrow_(
    size_t dim, int64_t start, int64_t length = 1, bool interleaved = false);
  DenseEngine narrow(size_t dim, int64_t start, int64_t length = 1,
    bool interleaved = false) const;
  /// @brief Reverse modes (dims as TTEngine::flip_; n-modes are size 1).
  DenseEngine& flip_(at::IntArrayRef dims, bool interleaved = false);
  DenseEngine flip(at::IntArrayRef dims, bool interleaved = false) const;
  /// @brief Reorder the modes (dims[k]: the source mode at position k),
  /// exactly; `eps` and `max_rank` are ignored.
  DenseEngine& permute_(at::IntArrayRef dims, double eps = 0.0,
    int64_t max_rank = std::numeric_limits<int64_t>::max());
  DenseEngine permute(at::IntArrayRef dims, double eps = 0.0,
    int64_t max_rank = std::numeric_limits<int64_t>::max()) const;

  // =================================================================
  // Operators (element-wise, as a TT-vector's)
  DenseEngine operator-() const { return DenseEngine(-tensor_); }
  template<typename T>
  typename std::enable_if<std::is_arithmetic<T>::value ||
                            std::is_same<T, torch::Tensor>::value,
    DenseEngine&>::type
  operator+=(const T& other)
  {
    tensor_ = tensor_ + other;
    return *this;
  }
  template<typename T>
  typename std::enable_if<std::is_arithmetic<T>::value ||
                            std::is_same<T, torch::Tensor>::value,
    DenseEngine&>::type
  operator-=(const T& other)
  {
    tensor_ = tensor_ - other;
    return *this;
  }
  template<typename T>
  typename std::enable_if<std::is_arithmetic<T>::value ||
                            std::is_same<T, torch::Tensor>::value,
    DenseEngine&>::type
  operator*=(const T& other)
  {
    tensor_ = tensor_ * other;
    return *this;
  }
  template<typename T>
  typename std::enable_if<std::is_arithmetic<T>::value ||
                            std::is_same<T, torch::Tensor>::value,
    DenseEngine&>::type
  operator/=(const T& other)
  {
    tensor_ = tensor_ / other;
    return *this;
  }
  DenseEngine& operator+=(const DenseEngine& other);
  DenseEngine& operator-=(const DenseEngine& other);
  DenseEngine& operator*=(const DenseEngine& other);
  DenseEngine& operator/=(const DenseEngine& other);

  // =================================================================
  // Public getters
  const torch::Tensor& get_tensor() const noexcept { return tensor_; }
  torch::Device get_device() const { return tensor_.device(); }
  at::ScalarType get_dtype() const { return tensor_.scalar_type(); }
  int64_t get_numel() const { return tensor_.numel(); }
  /// @return 1: nothing is compressed.
  double get_compression() const noexcept { return 1.0; }
  /// @return The mode sizes (the tensor's shape).
  Modes get_m_modes() const;
  /// @return The number of modes.
  int64_t ndimension() const { return tensor_.dim(); }
  /// @return Whether it is a vector (always: a dense state).
  bool is_vector() const noexcept { return true; }
};

// Out-of-place arithmetic
inline DenseEngine operator+(DenseEngine a, const DenseEngine& b)
{
  return a += b;
}
inline DenseEngine operator-(DenseEngine a, const DenseEngine& b)
{
  return a -= b;
}
inline DenseEngine operator*(DenseEngine a, const DenseEngine& b)
{
  return a *= b;
}
inline DenseEngine operator/(DenseEngine a, const DenseEngine& b)
{
  return a /= b;
}
template<typename T>
typename std::enable_if<std::is_arithmetic<T>::value ||
                          std::is_same<T, torch::Tensor>::value,
  DenseEngine>::type
operator+(DenseEngine a, const T& b)
{
  return a += b;
}
template<typename T>
typename std::enable_if<std::is_arithmetic<T>::value ||
                          std::is_same<T, torch::Tensor>::value,
  DenseEngine>::type
operator-(const T& a, const DenseEngine& b)
{
  return DenseEngine(a - b.get_tensor());
}
template<typename T>
typename std::enable_if<std::is_arithmetic<T>::value ||
                          std::is_same<T, torch::Tensor>::value,
  DenseEngine>::type
operator*(DenseEngine a, const T& b)
{
  return a *= b;
}
template<typename T>
typename std::enable_if<std::is_arithmetic<T>::value ||
                          std::is_same<T, torch::Tensor>::value,
  DenseEngine>::type
operator/(DenseEngine a, const T& b)
{
  return a /= b;
}
template<typename T>
typename std::enable_if<std::is_arithmetic<T>::value ||
                          std::is_same<T, torch::Tensor>::value,
  DenseEngine>::type
operator/(const T& a, const DenseEngine& b)
{
  return DenseEngine(a / b.get_tensor());
}

class TTEngine;
/// @brief A TT-matrix applied to a dense vector, exactly: the cores are
/// contracted into the tensor one mode at a time (no dense matrix formed).
/// @param A TT-matrix cores (r_l, m_k, n_k, r_r).
/// @param x Modes (n_0, ..., n_{K-1}).
/// @return Modes (m_0, ..., m_{K-1}).
DenseEngine mv(const TTEngine& A, const DenseEngine& x);

} // namespace ttnte::linalg
