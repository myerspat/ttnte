#pragma once

#include "ttnte/linalg/dense_engine.hpp"
#include "ttnte/linalg/format_type.hpp"
#include "ttnte/linalg/tt_engine.hpp"
#include "ttnte/tensor/layout.hpp"
#include "ttnte/utils/exception.hpp"
#include "ttnte/utils/label.hpp"
#include <ATen/core/ivalue.h>
#include <optional>
#include <string>
#include <variant>
#include <vector>

/// @file
/// @brief Defines the State and StateData classes for representing mathematical
/// states in tensor-train format.

namespace ttnte::linalg {

/// @class StateData
/// @brief Underlying data storage for a state, compatible with libtorch's
/// custom class system.
///
/// This class inherits from `torch::CustomClassHolder` to allow it to be safely
/// managed by libtorch's intrusive pointer system (c10::intrusive_ptr). It
/// wraps a variant containing the actual tensor engine (e.g., TTEngine).
class StateData : public torch::CustomClassHolder {
public:
  // =================================================================
  // Public types
  /// @brief Variant type used to store different underlying engine types:
  /// a tensor train, or a dense tensor (a field that is not low rank).
  using VectorVariant = std::variant<TTEngine, DenseEngine>;

  // =================================================================
  // Public data
  /// Storage for the underlying vector/tensor engine.
  VectorVariant vector_;
  /// What the cores' modes are: core k's m-mode is the indices
  /// `layout_->core(k)` merged in order (the first slowest). Absent: the
  /// modes are positional only (the caller's convention, e.g. AMEn's fixed
  /// order). Kept with the data so every handle sharing it agrees, also
  /// after in-place operations.
  std::optional<tensor::Layout> layout_;

  // =================================================================
  // Public constructors
  /// @brief Construct a new StateData object.
  /// @param vector The underlying vector variant to store.
  /// @param layout The layout of its modes, if any (not checked here).
  StateData(
    VectorVariant vector, std::optional<tensor::Layout> layout = std::nullopt)
    : vector_(std::move(vector)), layout_(std::move(layout))
  {}
};

/// @class State
/// @brief High-level handle for a physical or mathematical state vector.
///
/// The State class provides a safe, reference-counted interface to the
/// underlying `StateData`. It supports a wide array of mathematical operations,
/// device transfers (CPU/GPU), and datatype casting similar to `torch::Tensor`.
class State {
public:
  // =================================================================
  // Public types
  /// @brief Alias for the label type used to identify this state.
  using Label = utils::Label<State>;

private:
  // =================================================================
  // Private data
  /// Label of the state for debugging and tracking.
  Label label_;
  /// Data storage managed via libtorch's intrusive pointer.
  c10::intrusive_ptr<StateData> data_;

  // =================================================================
  // Private constructors
  /// @brief Internal constructor for creating a State from existing data and a
  /// label.
  /// @param data Intrusive pointer to the allocated StateData.
  /// @param label The label to assign to this State.
  explicit State(c10::intrusive_ptr<StateData> data, Label label)
    : data_(std::move(data)), label_(std::move(label))
  {}

  // =================================================================
  // Private methods
  /// @brief Generates an error context string for exception throwing.
  /// @param func_name The name of the function where the error occurred.
  /// @return Formatted string representing the function context.
  [[nodiscard]] static std::string error_context(const std::string& func_name)
  {
    return "ttnte::linalg::State::" + func_name;
  }

  /// @return detail::common_layout(a, b) (declared before the free
  /// functions, which come after the class).
  static std::optional<tensor::Layout> detail_common_layout(
    const State& a, const State& b);

  /// @return The layout, which `func_name` requires.
  /// @throws ttnte::utils::runtime_error If the state has none.
  const tensor::Layout& require_layout(const std::string& func_name) const;

  /// @return A new State sharing nothing with this one: `vector` with
  /// `layout` and this state's label (cloned if user defined).
  State derived(StateData::VectorVariant vector,
    std::optional<tensor::Layout> layout) const;

public:
  // =================================================================
  // Public constructors
  /// @brief Default constructor creating an undefined State.
  State() noexcept : data_(nullptr) {}

  /// @brief Default copy constructor (shallow copy of the intrusive pointer).
  State(const State& other) = default;

  /// @brief Default copy assignment operator.
  State& operator=(const State& other) = default;

  /// @brief Construct a new State from a Tensor Train engine.
  /// @param engine The TTEngine representing a TT-vector.
  /// @param label Optional string label for the state. If omitted, an internal
  /// label is generated.
  /// @throws ttnte::utils::runtime_error If the given engine does not represent
  /// a valid TT-vector.
  State(TTEngine engine, std::optional<std::string> label = std::nullopt)
    : label_(label.has_value() ? Label::from_string(*label)
                               : Label::create_internal())
  {
    if (!engine.is_vector()) {
      throw utils::runtime_error(error_context("State"),
        "The TT-cores given do not make a "
        "TT-vector, all n-modes should be size 1");
    }
    data_ = c10::make_intrusive<StateData>(std::move(engine));
  }

  /// @brief Construct a new State from a Tensor Train engine whose modes
  /// follow `layout`.
  /// @param engine The TTEngine representing a TT-vector.
  /// @param layout The indices of each core (none: positional modes).
  /// @param label Optional string label for the state.
  /// @throws ttnte::utils::runtime_error If the engine is not a TT-vector or
  /// the layout does not match its cores (see set_layout()).
  State(TTEngine engine, std::optional<tensor::Layout> layout,
    std::optional<std::string> label = std::nullopt)
    : State(std::move(engine), std::move(label))
  {
    set_layout(std::move(layout));
  }

  /// @brief Construct a new State from a dense tensor (one axis per mode).
  /// @param engine The DenseEngine.
  /// @param label Optional string label for the state.
  State(DenseEngine engine, std::optional<std::string> label = std::nullopt)
    : label_(label.has_value() ? Label::from_string(*label)
                               : Label::create_internal())
  {
    data_ = c10::make_intrusive<StateData>(std::move(engine));
  }

  /// @brief Construct a new dense State whose modes follow `layout`.
  /// @throws ttnte::utils::runtime_error If the layout does not match the
  /// tensor's axes (see set_layout()).
  State(DenseEngine engine, std::optional<tensor::Layout> layout,
    std::optional<std::string> label = std::nullopt)
    : State(std::move(engine), std::move(label))
  {
    set_layout(std::move(layout));
  }

  // =================================================================
  // Public methods
  /// @brief Check if the state holds valid data.
  /// @return True if the internal data pointer is not null, false otherwise.
  [[nodiscard]] bool defined() const noexcept { return data_ != nullptr; }

  /// @brief Serialize the state data into a contiguous torch::Tensor buffer.
  /// @param buffer The destination tensor buffer.
  void to_buffer(const torch::Tensor& buffer) const;

  /// @brief Deserialize the state data from a contiguous torch::Tensor buffer.
  /// @param buffer The source tensor buffer.
  void from_buffer(const torch::Tensor& buffer);

  /// @brief Serialize the state to a flat tensor suitable for MPI (CUDA-aware
  /// MPI can send/receive it directly without a host round-trip).
  /// Wire format: [FormatType, K, core0_shape[4], ..., core data].
  /// @param buffer If defined, pack into this pre-allocated 1D tensor (its
  ///   device and dtype are used; core data is transferred/cast accordingly).
  ///   If undefined (default), a new buffer is allocated on the state's own
  ///   device, in its native dtype.
  /// @return The buffer containing the serialized state.
  torch::Tensor pack(const torch::Tensor& buffer = torch::Tensor()) const;

  /// @brief Deserialize a State from a flat tensor produced by pack().
  /// The reconstructed State has the same device and dtype as the buffer.
  /// @param buffer A 1D tensor produced by pack().
  /// @return A new State in the format and dtype encoded in the buffer.
  static State unpack(const torch::Tensor& buffer);

  /// @brief Create a vector of zeros in a specific format.
  /// @param fmt The desired format for the vector.
  /// @param m_modes Vector of mode sizes.
  /// @param device The device to put this on.
  /// @param dtype The data type.
  static State zeros(FormatType fmt,
    const c10::SmallVector<int64_t, 6>& m_modes,
    std::optional<torch::Device> device = std::nullopt,
    std::optional<torch::ScalarType> dtype = std::nullopt,
    std::optional<std::string> label = std::nullopt);

  /// @brief Create a vector of ones in a specific format.
  /// @param fmt The desired format for the vector.
  /// @param m_modes Vector of mode sizes.
  /// @param device The device to put this on.
  /// @param dtype The data type.
  static State ones(FormatType fmt, const c10::SmallVector<int64_t, 6>& m_modes,
    std::optional<torch::Device> device = std::nullopt,
    std::optional<torch::ScalarType> dtype = std::nullopt,
    std::optional<std::string> label = std::nullopt);

  /// @brief In-place conversion of the state's tensor options.
  /// @param options Target torch::TensorOptions.
  /// @param non_blocking If true, tries to perform the transfer asynchronously.
  /// @param copy If true, forces a copy even if the options match.
  /// @return Reference to the modified State.
  State& to_(const torch::TensorOptions& options, bool non_blocking = false,
    bool copy = false);

  /// @brief In-place conversion specifying device and dtype.
  State& to_(const torch::Device& device, const at::ScalarType& dtype,
    bool non_blocking = false, bool copy = false,
    std::optional<at::MemoryFormat> memory_format = std::nullopt);

  /// @brief In-place conversion specifying dtype only.
  State& to_(const at::ScalarType& dtype, bool non_blocking = false,
    bool copy = false,
    std::optional<at::MemoryFormat> memory_format = std::nullopt);

  /// @brief In-place conversion specifying device only.
  State& to_(const torch::Device& device, bool non_blocking = false,
    bool copy = false,
    std::optional<at::MemoryFormat> memory_format = std::nullopt);

  /// @brief Out-of-place conversion of the state's tensor options.
  /// @param options Target torch::TensorOptions.
  /// @param non_blocking If true, tries to perform the transfer asynchronously.
  /// @param copy If true, forces a copy even if the options match.
  /// @return A new State with the applied options.
  State to(const torch::TensorOptions& options, bool non_blocking = false,
    bool copy = false) const;

  /// @brief Out-of-place conversion specifying device and dtype.
  State to(const torch::Device& device, const at::ScalarType& dtype,
    bool non_blocking = false, bool copy = false,
    std::optional<at::MemoryFormat> memory_format = std::nullopt) const;

  /// @brief Out-of-place conversion specifying dtype only.
  State to(const at::ScalarType& dtype, bool non_blocking = false,
    bool copy = false,
    std::optional<at::MemoryFormat> memory_format = std::nullopt) const;

  /// @brief Out-of-place conversion specifying device only.
  State to(const torch::Device& device, bool non_blocking = false,
    bool copy = false,
    std::optional<at::MemoryFormat> memory_format = std::nullopt) const;

  /// @brief In-place negation of the state.
  /// @return Reference to the modified State.
  State& neg_();

  /// @brief Restrict a physical dimension to a contiguous sub-range in-place.
  /// `dim` indexes the layout [m_0, m_1, …, m_{K-1}] (n-modes are always 1
  /// for State and are never narrowed). `start` may be negative to index
  /// from the end of the mode. With a layout, core `dim` must hold a single
  /// index (its size is updated); narrow a merged core by Dimension.
  /// @param dim    Physical axis to narrow.
  /// @param start  First index to keep; negative counts from the end.
  /// @param length Number of indices to keep.
  /// @return Reference to the modified State.
  State& narrow_(size_t dim, int64_t start, int64_t length = 1);

  /// @brief Restrict a physical dimension to a contiguous sub-range
  /// (out-of-place). See narrow_() for parameter semantics.
  /// @return A new State with the specified dimension narrowed.
  State narrow(size_t dim, int64_t start, int64_t length = 1) const;

  /// @brief Restrict the index of dimension `dim` to a contiguous sub-range,
  /// wherever the layout puts it (in-place). No arithmetic: the core holding
  /// it is narrowed, a view when the index is the core's only or first one.
  /// @param dim    A dimension in the layout (not OTHER).
  /// @param start  First index to keep; negative counts from the end.
  /// @param length Number of indices to keep (>= 1).
  /// @throws ttnte::utils::runtime_error Without a layout, or if `dim` is
  /// not in it or the range is out of bounds.
  State& narrow_(tensor::Dimension dim, int64_t start, int64_t length = 1);

  /// @brief Out-of-place narrow_() by dimension.
  State narrow(tensor::Dimension dim, int64_t start, int64_t length = 1) const;

  /// @brief Contract indices with a weight tensor:
  /// sum_{i_1..i_n} w[i_1..i_n] x[.., i_1, .., i_n, ..], e.g. the angular
  /// indices with the quadrature weights (the scalar flux). The indices may
  /// sit in one core or across several, and the cores between the first and
  /// the last one involved may hold kept indices (e.g. mu|E|(gamma,x)
  /// contracted over mu, gamma and x). The cores involved become one core of
  /// their kept indices, in layout order; with none kept, the remaining rank
  /// matrix is
  /// absorbed into the next core (the previous one at the end of the train).
  /// @param dims    The dimensions to contract, distinct, in the layout.
  /// @param weights One axis per entry of `dims`, in that order, each of the
  ///   index's size.
  /// @return A new State with those indices removed from its layout.
  /// @throws ttnte::utils::runtime_error Without a layout, on a bad `dims` or
  /// `weights`, or if every index would be contracted (use sum()).
  State contract(const std::vector<tensor::Dimension>& dims,
    const torch::Tensor& weights) const;

  /// @brief Reverse the index ordering of one or more modes in-place.
  /// `dims` follows the same layout convention as TTEngine::flip_().
  /// @param dims        Axis indices in the chosen layout.
  /// @param interleaved Whether dims follow the interleaved layout.
  /// @return Reference to the modified State.
  State& flip_(at::IntArrayRef dims, bool interleaved = false);

  /// @brief Reverse the index ordering of one or more modes (out-of-place).
  /// @param dims        Axis indices in the chosen layout.
  /// @param interleaved Whether dims follow the interleaved layout.
  /// @return A new State with the specified modes flipped.
  State flip(at::IntArrayRef dims, bool interleaved = false) const;

  /// @brief Permute the ordering of TT cores in-place.
  /// @param dims     New order of core indices; dims[k] = source core at
  /// position k.
  /// @param eps      SVD truncation tolerance for each adjacent swap.
  /// @param max_rank Maximum bond dimension after each swap.
  /// @return Reference to the modified State.
  State& permute_(at::IntArrayRef dims, double eps = 0.0,
    int64_t max_rank = std::numeric_limits<int64_t>::max());

  /// @brief Permute the ordering of TT cores (out-of-place).
  /// @param dims     New order of core indices; dims[k] = source core at
  /// position k.
  /// @param eps      SVD truncation tolerance for each adjacent swap.
  /// @param max_rank Maximum bond dimension after each swap.
  /// @return A new State with cores in the requested order.
  State permute(at::IntArrayRef dims, double eps = 0.0,
    int64_t max_rank = std::numeric_limits<int64_t>::max()) const;

  /// @brief In-place rounding/truncation of the Tensor Train ranks.
  /// @param eps The truncation tolerance.
  /// @param max_rank The maximum allowed rank after rounding.
  /// @return Reference to the modified State.
  State& round_(
    double eps = 1e-12, int64_t max_rank = std::numeric_limits<int64_t>::max());

  /// @brief Out-of-place rounding/truncation of the Tensor Train ranks.
  /// @param eps The truncation tolerance.
  /// @param max_rank The maximum allowed rank after rounding.
  /// @return A new State with rounded ranks.
  State round(double eps = 1e-12,
    int64_t max_rank = std::numeric_limits<int64_t>::max()) const;

  /// @brief Sum all elements of the state.
  double sum() const
  {
    return std::visit([](const auto& v) { return v.sum(); }, get_variant());
  }

  /// @brief Frobenius norm of the state.
  double norm() const
  {
    return std::visit([](const auto& v) { return v.norm(); }, get_variant());
  }

  // =================================================================
  // Public operators

  /// @brief Unary negation operator.
  State operator-() const
  {
    auto new_variant =
      std::visit([&](const auto& v) -> StateData::VectorVariant { return -v; },
        get_variant());

    return derived(std::move(new_variant), get_layout());
  }

  /// @brief In-place addition with a scalar or tensor.
  template<typename T>
  typename std::enable_if<std::is_arithmetic<T>::value ||
                            std::is_same<T, torch::Tensor>::value,
    State&>::type
  operator+=(const T& other)
  {
    std::visit([&](auto& v) { v += other; }, get_variant());
    return *this;
  }

  /// @brief In-place subtraction with a scalar or tensor.
  template<typename T>
  typename std::enable_if<std::is_arithmetic<T>::value ||
                            std::is_same<T, torch::Tensor>::value,
    State&>::type
  operator-=(const T& other)
  {
    *this += (-other);
    return *this;
  }

  /// @brief In-place multiplication with a scalar or tensor.
  template<typename T>
  typename std::enable_if<std::is_arithmetic<T>::value ||
                            std::is_same<T, torch::Tensor>::value,
    State&>::type
  operator*=(const T& other)
  {
    std::visit([&](auto& v) { v *= other; }, get_variant());
    return *this;
  }

  /// @brief In-place division by a scalar or tensor.
  template<typename T>
  typename std::enable_if<std::is_arithmetic<T>::value ||
                            std::is_same<T, torch::Tensor>::value,
    State&>::type
  operator/=(const T& other)
  {
    std::visit([&](auto& v) { v /= other; }, get_variant());
    return *this;
  }

  /// @brief In-place addition with another State.
  State& operator+=(const State& other);

  /// @brief In-place subtraction with another State.
  State& operator-=(const State& other);

  /// @brief In-place multiplication with another State.
  State& operator*=(const State& other);

  /// @brief In-place division by another State.
  State& operator/=(const State& other);

  // =================================================================
  // Public getters / setters

  /// @brief Get the label of the state.
  const Label& get_label() const noexcept { return label_; }

  /// @return The layout of the modes (empty: positional only).
  /// @throws ttnte::utils::runtime_error If the State is undefined.
  const std::optional<tensor::Layout>& get_layout() const
  {
    return get_data()->layout_;
  }

  /// @brief Set (or clear, with std::nullopt) the layout of the modes, for
  /// every handle sharing this state's data.
  /// @throws ttnte::utils::runtime_error If it has a different number of
  /// cores than the TT, an index without a size, or a core whose index sizes
  /// do not multiply to the core's mode size.
  void set_layout(std::optional<tensor::Layout> layout);

  /// @brief Get the underlying StateData (const).
  /// @throws ttnte::utils::runtime_error If the State is undefined.
  const c10::intrusive_ptr<StateData>& get_data() const
  {
    if (defined()) {
      return data_;
    }
    throw utils::runtime_error(*this, error_context("get_data"),
      "Attempted to access data of an undefined State");
  }

  /// @brief Get the underlying StateData (mutable).
  /// @throws ttnte::utils::runtime_error If the State is undefined.
  c10::intrusive_ptr<StateData>& get_data()
  {
    if (defined()) {
      return data_;
    }
    throw utils::runtime_error(*this, error_context("get_data"),
      "Attempted to access data of an undefined State");
  }

  /// @brief Get the variant storing the underlying engine (const).
  const StateData::VectorVariant& get_variant() const
  {
    return get_data()->vector_;
  }

  /// @brief Get the variant storing the underlying engine (mutable).
  StateData::VectorVariant& get_variant() { return get_data()->vector_; }

  /// @brief Set the label for this state.
  void set_label(const Label& label) { label_ = label; }

  /// @brief Check if the underlying engine is on a CUDA device.
  bool is_cuda() const { return get_device().is_cuda(); }

  /// @brief Get the PyTorch device where the engine's data resides.
  torch::Device get_device() const
  {
    return std::visit(
      [](const auto& v) { return v.get_device(); }, get_variant());
  }

  /// @brief Get the PyTorch scalar type of the engine's data.
  at::ScalarType get_dtype() const
  {
    return std::visit(
      [](const auto& v) { return v.get_dtype(); }, get_variant());
  }

  /// @brief Get the total number of elements represented by the state.
  int64_t get_numel() const
  {
    return std::visit(
      [](const auto& v) { return v.get_numel(); }, get_variant());
  }

  /// @return The compression ratio.
  double get_compression() const;

  /// @brief Convert the state to a full dense tensor, dispatching on its
  /// underlying format.
  /// @throws ttnte::utils::runtime_error If the state's format does not yet
  /// support dense conversion.
  torch::Tensor to_dense() const;

  /// @brief The dense tensor with one axis per index, in `order`.
  /// @param order Every dimension of the layout, once each.
  /// @throws ttnte::utils::runtime_error Without a layout, or if `order` is
  /// not a permutation of the layout's dimensions.
  torch::Tensor to_dense(const std::vector<tensor::Dimension>& order) const;

  /// @brief Check if the state is represented by a Tensor Train engine.
  bool is_tt() const { return std::holds_alternative<TTEngine>(get_variant()); }

  /// @brief Check if the state is a dense tensor (DenseEngine).
  bool is_dense() const
  {
    return std::holds_alternative<DenseEngine>(get_variant());
  }

  /// @brief Retrieve the underlying DenseEngine.
  /// @throws ttnte::utils::runtime_error If the state is not dense.
  const DenseEngine& as_dense() const
  {
    if (auto* d = std::get_if<DenseEngine>(&get_variant()))
      return *d;
    throw utils::runtime_error(
      *this, error_context("as_dense"), "State does not hold a DenseEngine");
  }

  /// @return The number of physical (non-trivial) dimensions.
  /// For TT states: counts modes with size > 1 across all cores, which equals
  /// K (the number of cores) since n-modes are always 1 for state TTs.
  /// For dense states: the tensor's ndimension().
  int64_t ndimension() const;

  /// @brief Retrieve the underlying TTEngine.
  /// @throws ttnte::utils::runtime_error If the state does not contain a
  /// TTEngine.
  const TTEngine& as_tt() const
  {
    if (auto* tt = std::get_if<TTEngine>(&get_variant()))
      return *tt;
    throw utils::runtime_error(
      *this, error_context("as_tt"), "State does not hold a TTEngine");
  }
};

// =================================================================
// Free Functions / Operators for States
// =================================================================

namespace detail {
/// @return A TT-vector as a dense engine (one axis per mode).
DenseEngine densify(const TTEngine& tt);

/// @brief Visit two states' engines with `f`; a TT meeting a dense engine is
/// densified first (a sum or product with a dense field is not low rank).
template<typename F>
State visit_common(const State& a, const State& b, F&& f)
{
  return std::visit(
    [&](const auto& v0, const auto& v1) -> State {
      using A = std::decay_t<decltype(v0)>;
      using B = std::decay_t<decltype(v1)>;
      if constexpr (std::is_same_v<A, B>)
        return State(f(v0, v1));
      else if constexpr (std::is_same_v<A, TTEngine>)
        return State(f(densify(v0), v1));
      else
        return State(f(v0, densify(v1)));
    },
    a.get_variant(), b.get_variant());
}

/// @return The layout two states share (either's when one has none).
/// @throws ttnte::utils::runtime_error If both have layouts and they differ.
std::optional<tensor::Layout> common_layout(const State& a, const State& b);

/// @return `result` with `layout` set.
inline State with_layout(State result, std::optional<tensor::Layout> layout)
{
  if (layout.has_value())
    result.set_layout(std::move(layout));
  return result;
}
} // namespace detail

/// @brief Addition of a State and a scalar/tensor.
template<typename T>
typename std::enable_if<std::is_arithmetic<T>::value ||
                          std::is_same<T, torch::Tensor>::value,
  State>::type
operator+(const State& a, const T& b)
{
  return detail::with_layout(
    std::visit(
      [&](const auto& v) -> State { return State(v + b); }, a.get_variant()),
    a.get_layout());
}

/// @brief Addition of a scalar/tensor and a State.
template<typename T>
typename std::enable_if<std::is_arithmetic<T>::value ||
                          std::is_same<T, torch::Tensor>::value,
  State>::type
operator+(const T& a, const State& b)
{
  return b + a;
}

/// @brief Addition of two States.
inline State operator+(const State& a, const State& b)
{
  auto layout = detail::common_layout(a, b);
  return detail::with_layout(
    detail::visit_common(
      a, b, [](const auto& v0, const auto& v1) { return v0 + v1; }),
    std::move(layout));
}

/// @brief Subtraction of a scalar/tensor from a State.
template<typename T>
typename std::enable_if<std::is_arithmetic<T>::value ||
                          std::is_same<T, torch::Tensor>::value,
  State>::type
operator-(const State& a, const T& b)
{
  return a + (-b);
}

/// @brief Subtraction of a State from a scalar/tensor.
template<typename T>
typename std::enable_if<std::is_arithmetic<T>::value ||
                          std::is_same<T, torch::Tensor>::value,
  State>::type
operator-(const T& a, const State& b)
{
  return detail::with_layout(
    std::visit(
      [&](const auto& v) -> State { return State(a - v); }, b.get_variant()),
    b.get_layout());
}

/// @brief Subtraction of two States.
inline State operator-(const State& a, const State& b)
{
  auto layout = detail::common_layout(a, b);
  return detail::with_layout(
    detail::visit_common(
      a, b, [](const auto& v0, const auto& v1) { return v0 - v1; }),
    std::move(layout));
}

/// @brief Multiplication of a State and a scalar/tensor.
template<typename T>
typename std::enable_if<std::is_arithmetic<T>::value ||
                          std::is_same<T, torch::Tensor>::value,
  State>::type
operator*(const State& a, const T& b)
{
  return detail::with_layout(
    std::visit(
      [&](const auto& v) -> State { return State(v * b); }, a.get_variant()),
    a.get_layout());
}

/// @brief Multiplication of a scalar/tensor and a State.
template<typename T>
typename std::enable_if<std::is_arithmetic<T>::value ||
                          std::is_same<T, torch::Tensor>::value,
  State>::type
operator*(const T& a, const State& b)
{
  return b * a;
}

/// @brief Multiplication of two States.
inline State operator*(const State& a, const State& b)
{
  auto layout = detail::common_layout(a, b);
  return detail::with_layout(
    detail::visit_common(
      a, b, [](const auto& v0, const auto& v1) { return v0 * v1; }),
    std::move(layout));
}

/// @brief Division of a State by a scalar/tensor.
template<typename T>
typename std::enable_if<std::is_arithmetic<T>::value ||
                          std::is_same<T, torch::Tensor>::value,
  State>::type
operator/(const State& a, const T& b)
{
  return detail::with_layout(
    std::visit(
      [&](const auto& v) -> State { return State(v / b); }, a.get_variant()),
    a.get_layout());
}

/// @brief Division of a scalar/tensor by a State.
template<typename T>
typename std::enable_if<std::is_arithmetic<T>::value ||
                          std::is_same<T, torch::Tensor>::value,
  State>::type
operator/(const T& a, const State& b)
{
  return detail::with_layout(
    std::visit(
      [&](const auto& v) -> State { return State(a / v); }, b.get_variant()),
    b.get_layout());
}

/// @brief Division of two States.
inline State operator/(const State& a, const State& b)
{
  auto layout = detail::common_layout(a, b);
  return detail::with_layout(
    detail::visit_common(
      a, b, [](const auto& v0, const auto& v1) { return v0 / v1; }),
    std::move(layout));
}

} // namespace ttnte::linalg
