#include "ttnte/linalg/dense_engine.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch/extension.h>

namespace py = pybind11;

void register_DenseEngine(py::module_& m)
{
  using namespace ttnte::linalg;

  py::class_<DenseEngine>(m, "DenseEngine",
    "A state held as one dense tensor, one axis per mode (a field that is "
    "not low rank). Wrap it in a State, optionally with a Layout.")
    .def(py::init<torch::Tensor>(), py::arg("tensor"))
    .def_property_readonly("tensor", &DenseEngine::get_tensor)
    .def_property_readonly("m_modes",
      [](const DenseEngine& e) {
        auto m = e.get_m_modes();
        return std::vector<int64_t>(m.begin(), m.end());
      })
    .def("to_dense", &DenseEngine::to_dense)
    .def("norm", &DenseEngine::norm)
    .def("sum", &DenseEngine::sum);
}
