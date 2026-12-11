#pragma once

#include "ttnte/parallel/heuristics.hpp"
#include <pybind11/stl.h>
#include <torch/extension.h>

namespace py = pybind11;

template<typename T>
class PyLoadHeuristic : public ttnte::parallel::heuristics::LoadHeuristic<T> {
public:
  // Inherit the constructors
  using LoadHeuristic =
    ttnte::parallel::heuristics::LoadHeuristic<T>::LoadHeuristic;
  using MeshBlock = ttnte::mesh::MeshBlock<T>;

  // Trampoline for compute_weights
  torch::Tensor compute_weights() const override
  {
    PYBIND11_OVERRIDE_PURE(torch::Tensor, // Return type
      LoadHeuristic,                      // Parent class
      compute_weights,                    // Name of function in C++
    );
  }
};

template<typename T>
void register_heuristics(py::module_& m, const std::string& typestr)
{
  using namespace ttnte::parallel::heuristics;
  using LoadHeuristic = LoadHeuristic<T>;
  using DofHeuristic = DofHeuristic<T>;

  // Bind the interface LoadHeuristic class
  std::string base_name = typestr + "LoadHeuristic";
  py::class_<LoadHeuristic, PyLoadHeuristic<T>, std::shared_ptr<LoadHeuristic>>(
    m, base_name.c_str())
    .def(py::init<>())
    .def("compute_weights", &LoadHeuristic::compute_weights)
    .def("finalize", &LoadHeuristic::finalize, py::arg("mesh"),
      "Point the heuristic at the mesh whose local blocks it weighs "
      "(TransportDriver.distribute() calls it).");

  // Bind the concrete DofHeuristic class
  std::string dof_name = typestr + "DofHeuristic";
  py::class_<DofHeuristic, LoadHeuristic, std::shared_ptr<DofHeuristic>>(
    m, dof_name.c_str())
    .def(py::init<>(), "Weigh each block by its number of degrees of freedom.")
    .def(py::init<typename DofHeuristic::Counts, std::vector<int64_t>, bool>(),
      py::arg("counts"), py::arg("degrees") = std::vector<int64_t> {},
      py::arg("split_elements") = false,
      "Weigh each block by the degrees of freedom it will have after "
      "Mesh.refine_spans(counts, degrees) (and Mesh.split_elements() if "
      "`split_elements`), predicted from the coarse block: distribute the "
      "coarse mesh by the work of its refined blocks.")
    .def_static("refined_num_dofs", &DofHeuristic::refined_num_dofs,
      py::arg("block"), py::arg("counts"),
      py::arg("degrees") = std::vector<int64_t> {},
      py::arg("split_elements") = false,
      "Degrees of freedom of `block` after Patch.elevate_degree (to at least "
      "`degrees`) and Patch.refine_spans(counts) (and split_elements()).");
}
