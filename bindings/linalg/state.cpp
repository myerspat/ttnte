#include "ttnte/linalg/state.hpp"
#include "../utils/label.hpp"
#include <pybind11/stl.h>
#include <torch/extension.h>

namespace py = pybind11;

void register_State(py::module_& m)
{
  using namespace ttnte::linalg;

  register_Label<State>(m, "State");
  py::class_<State> state(m, "State", "TTNTE linear algebra state vector");

  // =================================================================
  // Constructors (Keep GIL: Fast operations / string conversions)
  state.def(py::init<>(), "Creates an undefined state")
    .def(py::init<const State&>(), py::arg("other"), "Copy constructor")
    .def(py::init([](TTEngine engine, std::optional<std::string> label,
                    std::optional<ttnte::tensor::Layout> layout) {
      return State(std::move(engine), std::move(layout), std::move(label));
    }),
      py::arg("engine"), py::arg("label") = py::none(), py::kw_only(),
      py::arg("layout") = py::none(),
      "Construct from TTEngine; `layout` names the indices of each core "
      "(None: positional modes)");
  state.def(py::init([](DenseEngine engine, std::optional<std::string> label,
                       std::optional<ttnte::tensor::Layout> layout) {
    return State(std::move(engine), std::move(layout), std::move(label));
  }),
    py::arg("engine"), py::arg("label") = py::none(), py::kw_only(),
    py::arg("layout") = py::none(),
    "Construct from DenseEngine (a field that is not low rank); `layout` "
    "names the indices of each axis");

  // =================================================================
  // Properties & Getters/Setters (Keep GIL: O(1) accesses)
  state
    .def_property(
      "label", [](const State& s) { return s.get_label(); }, &State::set_label)
    .def_property_readonly("is_cuda", &State::is_cuda)
    .def_property_readonly("device", &State::get_device)
    .def_property_readonly("dtype", &State::get_dtype)
    .def_property_readonly("numel", &State::get_numel)
    .def_property_readonly("is_tt", &State::is_tt)
    .def_property_readonly("is_dense", &State::is_dense)
    .def_property(
      "layout", [](const State& s) { return s.get_layout(); },
      &State::set_layout,
      "Layout of the modes (None: positional). Setting it checks it against "
      "the cores and applies to every handle sharing the data.");

  // =================================================================
  // Core Methods (Release GIL: Heavy compute / memory transfers)
  state
    .def(
      "defined", &State::defined, "Check if the underlying data is allocated")
    .def("as_tt", &State::as_tt, py::return_value_policy::reference_internal)
    .def(
      "as_dense", &State::as_dense, py::return_value_policy::reference_internal)
    .def("to_dense", py::overload_cast<>(&State::to_dense, py::const_),
      py::call_guard<py::gil_scoped_release>())
    .def("to_dense",
      py::overload_cast<const std::vector<ttnte::tensor::Dimension>&>(
        &State::to_dense, py::const_),
      py::arg("order"),
      "Dense, one axis per index of the layout, in `order` (Dimensions)",
      py::call_guard<py::gil_scoped_release>())

    .def("to_buffer", &State::to_buffer, py::arg("buffer"),
      py::call_guard<py::gil_scoped_release>())
    .def("from_buffer", &State::from_buffer, py::arg("buffer"),
      py::call_guard<py::gil_scoped_release>())
    .def(
      "pack",
      [](const State& self, py::object buf_obj) -> torch::Tensor {
        torch::Tensor buf;
        if (!buf_obj.is_none())
          buf = buf_obj.cast<torch::Tensor>();
        py::gil_scoped_release release;
        return self.pack(buf);
      },
      py::arg("buffer") = py::none())
    .def_static("unpack", &State::unpack, py::arg("buffer"),
      py::call_guard<py::gil_scoped_release>())
    // By Dimension first: an int is not a Dimension, so it falls through
    .def("narrow_",
      py::overload_cast<ttnte::tensor::Dimension, int64_t, int64_t>(
        &State::narrow_),
      py::arg("dim"), py::arg("start"), py::arg("length") = 1,
      py::return_value_policy::reference_internal,
      py::call_guard<py::gil_scoped_release>())
    .def("narrow_",
      py::overload_cast<size_t, int64_t, int64_t>(&State::narrow_),
      py::arg("dim"), py::arg("start"), py::arg("length") = 1,
      py::return_value_policy::reference_internal,
      py::call_guard<py::gil_scoped_release>())
    .def("narrow",
      py::overload_cast<ttnte::tensor::Dimension, int64_t, int64_t>(
        &State::narrow, py::const_),
      py::arg("dim"), py::arg("start"), py::arg("length") = 1,
      py::call_guard<py::gil_scoped_release>())
    .def("narrow",
      py::overload_cast<size_t, int64_t, int64_t>(&State::narrow, py::const_),
      py::arg("dim"), py::arg("start"), py::arg("length") = 1,
      py::call_guard<py::gil_scoped_release>())
    .def("permute_", &State::permute_, py::arg("dims"), py::arg("eps") = 0.0,
      py::arg("max_rank") = std::numeric_limits<int64_t>::max(),
      py::return_value_policy::reference_internal,
      "Reorder the cores (dims[k]: the source core at position k) by adjacent "
      "SVD swaps; the layout's cores follow",
      py::call_guard<py::gil_scoped_release>())
    .def("permute", &State::permute, py::arg("dims"), py::arg("eps") = 0.0,
      py::arg("max_rank") = std::numeric_limits<int64_t>::max(),
      py::call_guard<py::gil_scoped_release>())
    .def("contract", &State::contract, py::arg("dims"), py::arg("weights"),
      "Contract the given Dimensions with `weights` (one axis per "
      "dimension, in that order)",
      py::call_guard<py::gil_scoped_release>())

    .def("flip_", &State::flip_, py::arg("dims"),
      py::arg("interleaved") = false,
      py::return_value_policy::reference_internal,
      py::call_guard<py::gil_scoped_release>())
    .def("flip", &State::flip, py::arg("dims"), py::arg("interleaved") = false,
      py::call_guard<py::gil_scoped_release>())

    .def_property_readonly("ndimension", &State::ndimension)

    .def("neg_", &State::neg_, py::call_guard<py::gil_scoped_release>())

    .def("round_", &State::round_, py::arg("eps") = 1e-12,
      py::arg("max_rank") = std::numeric_limits<int64_t>::max(),
      py::call_guard<py::gil_scoped_release>())
    .def("round", &State::round, py::arg("eps") = 1e-12,
      py::arg("max_rank") = std::numeric_limits<int64_t>::max(),
      py::call_guard<py::gil_scoped_release>());

  // =================================================================
  // Device & Dtype Transfers (to / to_)

  // In-place to_()
  state
    .def("to_",
      py::overload_cast<const torch::TensorOptions&, bool, bool>(&State::to_),
      py::arg("options"), py::arg("non_blocking") = false,
      py::arg("copy") = false, py::call_guard<py::gil_scoped_release>())
    .def("to_",
      py::overload_cast<const torch::Device&, const at::ScalarType&, bool, bool,
        std::optional<at::MemoryFormat>>(&State::to_),
      py::arg("device"), py::arg("dtype"), py::arg("non_blocking") = false,
      py::arg("copy") = false, py::arg("memory_format") = py::none(),
      py::call_guard<py::gil_scoped_release>())
    .def("to_",
      py::overload_cast<const at::ScalarType&, bool, bool,
        std::optional<at::MemoryFormat>>(&State::to_),
      py::arg("dtype"), py::arg("non_blocking") = false,
      py::arg("copy") = false, py::arg("memory_format") = py::none(),
      py::call_guard<py::gil_scoped_release>())
    .def("to_",
      py::overload_cast<const torch::Device&, bool, bool,
        std::optional<at::MemoryFormat>>(&State::to_),
      py::arg("device"), py::arg("non_blocking") = false,
      py::arg("copy") = false, py::arg("memory_format") = py::none(),
      py::call_guard<py::gil_scoped_release>());

  // Out-of-place to()
  state
    .def("to",
      py::overload_cast<const torch::TensorOptions&, bool, bool>(
        &State::to, py::const_),
      py::arg("options"), py::arg("non_blocking") = false,
      py::arg("copy") = false, py::call_guard<py::gil_scoped_release>())
    .def("to",
      py::overload_cast<const torch::Device&, const at::ScalarType&, bool, bool,
        std::optional<at::MemoryFormat>>(&State::to, py::const_),
      py::arg("device"), py::arg("dtype"), py::arg("non_blocking") = false,
      py::arg("copy") = false, py::arg("memory_format") = py::none(),
      py::call_guard<py::gil_scoped_release>())
    .def("to",
      py::overload_cast<const at::ScalarType&, bool, bool,
        std::optional<at::MemoryFormat>>(&State::to, py::const_),
      py::arg("dtype"), py::arg("non_blocking") = false,
      py::arg("copy") = false, py::arg("memory_format") = py::none(),
      py::call_guard<py::gil_scoped_release>())
    .def("to",
      py::overload_cast<const torch::Device&, bool, bool,
        std::optional<at::MemoryFormat>>(&State::to, py::const_),
      py::arg("device"), py::arg("non_blocking") = false,
      py::arg("copy") = false, py::arg("memory_format") = py::none(),
      py::call_guard<py::gil_scoped_release>());

  // =================================================================
  // Python Magic Methods for Math (Release GIL)

  // Unary Negation
  state.def(
    "__neg__", [](const State& a) { return -a; },
    py::call_guard<py::gil_scoped_release>());

  // Addition
  state
    .def(
      "__add__", [](const State& a, const State& b) { return a + b; },
      py::call_guard<py::gil_scoped_release>())
    .def(
      "__add__", [](const State& a, double b) { return a + b; },
      py::call_guard<py::gil_scoped_release>())
    .def(
      "__add__", [](const State& a, const torch::Tensor& b) { return a + b; },
      py::call_guard<py::gil_scoped_release>())
    .def(
      "__radd__", [](const State& a, double b) { return a + b; },
      py::call_guard<py::gil_scoped_release>())
    .def(
      "__radd__", [](const State& a, const torch::Tensor& b) { return a + b; },
      py::call_guard<py::gil_scoped_release>());

  // Subtraction
  state
    .def(
      "__sub__", [](const State& a, const State& b) { return a - b; },
      py::call_guard<py::gil_scoped_release>())
    .def(
      "__sub__", [](const State& a, double b) { return a - b; },
      py::call_guard<py::gil_scoped_release>())
    .def(
      "__sub__", [](const State& a, const torch::Tensor& b) { return a - b; },
      py::call_guard<py::gil_scoped_release>())
    .def(
      "__rsub__", [](const State& a, double b) { return b - a; },
      py::call_guard<py::gil_scoped_release>())
    .def(
      "__rsub__", [](const State& a, const torch::Tensor& b) { return b - a; },
      py::call_guard<py::gil_scoped_release>());

  // Multiplication
  state
    .def(
      "__mul__", [](const State& a, const State& b) { return a * b; },
      py::call_guard<py::gil_scoped_release>())
    .def(
      "__mul__", [](const State& a, double b) { return a * b; },
      py::call_guard<py::gil_scoped_release>())
    .def(
      "__mul__", [](const State& a, const torch::Tensor& b) { return a * b; },
      py::call_guard<py::gil_scoped_release>())
    .def(
      "__rmul__", [](const State& a, double b) { return a * b; },
      py::call_guard<py::gil_scoped_release>())
    .def(
      "__rmul__", [](const State& a, const torch::Tensor& b) { return a * b; },
      py::call_guard<py::gil_scoped_release>());

  // Division
  state
    .def(
      "__truediv__", [](const State& a, const State& b) { return a / b; },
      py::call_guard<py::gil_scoped_release>())
    .def(
      "__truediv__", [](const State& a, double b) { return a / b; },
      py::call_guard<py::gil_scoped_release>())
    .def(
      "__truediv__",
      [](const State& a, const torch::Tensor& b) { return a / b; },
      py::call_guard<py::gil_scoped_release>())
    .def(
      "__rtruediv__", [](const State& a, double b) { return b / a; },
      py::call_guard<py::gil_scoped_release>())
    .def(
      "__rtruediv__",
      [](const State& a, const torch::Tensor& b) { return b / a; },
      py::call_guard<py::gil_scoped_release>());

  // In-place Operations
  state
    .def(
      "__iadd__",
      [](State& a, const State& b) -> State& {
        a += b;
        return a;
      },
      py::call_guard<py::gil_scoped_release>())
    .def(
      "__iadd__",
      [](State& a, double b) -> State& {
        a += b;
        return a;
      },
      py::call_guard<py::gil_scoped_release>())
    .def(
      "__iadd__",
      [](State& a, const torch::Tensor& b) -> State& {
        a += b;
        return a;
      },
      py::call_guard<py::gil_scoped_release>())

    .def(
      "__isub__",
      [](State& a, const State& b) -> State& {
        a -= b;
        return a;
      },
      py::call_guard<py::gil_scoped_release>())
    .def(
      "__isub__",
      [](State& a, double b) -> State& {
        a -= b;
        return a;
      },
      py::call_guard<py::gil_scoped_release>())
    .def(
      "__isub__",
      [](State& a, const torch::Tensor& b) -> State& {
        a -= b;
        return a;
      },
      py::call_guard<py::gil_scoped_release>())

    .def(
      "__imul__",
      [](State& a, const State& b) -> State& {
        a *= b;
        return a;
      },
      py::call_guard<py::gil_scoped_release>())
    .def(
      "__imul__",
      [](State& a, double b) -> State& {
        a *= b;
        return a;
      },
      py::call_guard<py::gil_scoped_release>())
    .def(
      "__imul__",
      [](State& a, const torch::Tensor& b) -> State& {
        a *= b;
        return a;
      },
      py::call_guard<py::gil_scoped_release>())

    .def(
      "__itruediv__",
      [](State& a, const State& b) -> State& {
        a /= b;
        return a;
      },
      py::call_guard<py::gil_scoped_release>())
    .def(
      "__itruediv__",
      [](State& a, double b) -> State& {
        a /= b;
        return a;
      },
      py::call_guard<py::gil_scoped_release>())
    .def(
      "__itruediv__",
      [](State& a, const torch::Tensor& b) -> State& {
        a /= b;
        return a;
      },
      py::call_guard<py::gil_scoped_release>());
}
