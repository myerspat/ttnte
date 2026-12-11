#pragma once

#include "ttnte/mesh/mesh.hpp"
#include <memory>
#include <pybind11/functional.h>
#include <pybind11/stl.h>
#include <sstream>
#include <torch/extension.h>

namespace py = pybind11;

template<typename BlockType>
void register_Mesh(py::module_& m, const std::string& typestr)
{
  using namespace ttnte::mesh;
  using Mesh = Mesh<BlockType>;
  using MeshPtr = std::shared_ptr<Mesh>;

  py::class_<Mesh, MeshPtr>(m, (typestr + "Mesh").c_str())
    // =================================================================
    // Public constructors
    .def(py::init([](const ttnte::parallel::ParallelContext& mpi_context,
                    std::optional<std::string> label = std::nullopt) {
      return Mesh::create(mpi_context, label);
    }),
      py::arg("mpi_context"), py::arg("label") = py::none())
    .def(py::init(
           [](int my_rank, std::optional<std::string> label = std::nullopt) {
             return Mesh::create(my_rank, label);
           }),
      py::arg("my_rank"), py::arg("label") = py::none())

    // =================================================================
    // Public methods
    .def("is_finalized", &Mesh::is_finalized)
    .def("is_connected", &Mesh::is_connected)
    .def("finalize", &Mesh::finalize)
    .def("reserve", &Mesh::reserve, py::arg("size"))
    .def("add_block", &Mesh::add_block, py::arg("new_block"))
    .def("refine", &Mesh::refine, py::arg("factors"),
      py::arg("degrees") = std::vector<int64_t> {},
      "Elevate every block to at least `degrees` (if given) and split each "
      "knot span into factors[d] equal parametric pieces (igakit's "
      "cad.refine(nrb, factor, degree)). Blocks keep their order, GID, fill, "
      "sources and boundary conditions; on a connected mesh the connections "
      "are re-matched to the refined faces. Any stage, before assembly.")
    .def("refine_spans", &Mesh::refine_spans, py::arg("counts"),
      py::arg("degrees") = std::vector<int64_t> {},
      "Elevate every block to at least `degrees` (if given) and split the "
      "k-th knot span of block `gid` along direction d into "
      "counts[gid][d][k] pieces (Patch.refine_spans); counts covers the "
      "whole mesh. With refine_counts() of the connected coarse mesh, "
      "conforming faces stay conforming; the connections are re-matched. On "
      "a distributed mesh only this rank's blocks are refined (take counts "
      "before distributing). Any stage, before assembly.")
    .def("refine_to_size", &Mesh::refine_to_size, py::arg("h"),
      py::arg("degrees") = std::vector<int64_t> {},
      "Refine every block to elements of about size `h` (each knot span "
      "split into ceil(L / h) pieces, L its longest edge), after elevating "
      "to at least `degrees`. Before connect(): each block on its own, so "
      "neighbors may become non-conforming. After connect(), with every "
      "block on this rank: refine_spans(refine_counts(h)), keeping "
      "conforming faces conforming.")
    .def("refine_counts", &Mesh::refine_counts, py::arg("h"),
      "After connect(), before distributing: pieces per knot span, per GID "
      "(insertion order) and direction, for elements of about size `h` that "
      "keep conforming faces conforming: spans tied through conforming faces "
      "share their largest ceil(L / h). Refine each coarse block with "
      "Patch.refine_spans(counts[block]).")
    .def("split_elements", &Mesh::split_elements,
      "Replace every block by its elements (Patch.split_elements, C order): "
      "element e of block `gid` gets GID offset[gid] + e and the block's "
      "fill, source and face boundary information. On a connected mesh the "
      "elements are connected directly (needs conforming connections, e.g. "
      "from refine_counts()); on a distributed mesh only this rank's blocks "
      "are split. Any stage, before assembly.")
    .def("connect", &Mesh::connect, py::arg("tol") = 1e-8)
    .def("cull_blocks", &Mesh::cull_blocks, py::arg("keep_gids"),
      py::arg("gid2rank"),
      "Keep only the blocks whose GIDs are in keep_gids (this rank's part of "
      "the partition gid2rank, GID -> rank); connections to the others keep "
      "their face (neighbor_face). TransportDriver.distribute() calls it.")
    .def_static("get_boundary_mapping", &Mesh::get_boundary_mapping,
      py::arg("face_a"), py::arg("face_b"), py::arg("dim_a"), py::arg("dim_b"),
      py::arg("tol") = 1e-8)
    .def("set_axis_aligned_conditions", &Mesh::set_axis_aligned_conditions,
      py::arg("bcplanes"), py::arg("type"), py::arg("source") = py::none(),
      py::arg("tol") = 1e-8, py::arg("albedo") = 1.0)
    .def("build_connectivity_graph", &Mesh::build_connectivity_graph)

    // =================================================================
    // Public overloads
    .def("__repr__",
      [](const Mesh& self) {
        std::stringstream ss;
        ss << self;
        return ss.str();
      })

    // =================================================================
    // Public Getters / Setters
    .def_property("label", &Mesh::get_label, &Mesh::set_label)
    .def_property_readonly("num_blocks", &Mesh::get_num_blocks)
    .def_property_readonly("global_num_blocks", &Mesh::get_global_num_blocks)
    .def_property_readonly("blocks", &Mesh::get_blocks)
    .def_property_readonly("bbox", &Mesh::get_bbox)
    .def_property_readonly("gid2rank", &Mesh::get_gid2rank);
}
