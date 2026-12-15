#pragma once

#include "ttnte/mesh/connectivity_graph.hpp"
#include "ttnte/mesh/mesh_block.hpp"
#include "ttnte/mesh/mesh_block_boundary.hpp"
#include <ATen/Parallel.h>
#include <algorithm>
#include <functional>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <torch/types.h>
#include <tuple>
#include <unordered_map>
#include <unordered_set>

namespace ttnte::mesh {

template<typename BlockType>
class Mesh {
public:
  // =================================================================
  // Public types
  using Label = utils::Label<Mesh>;
  using Ptr = std::shared_ptr<Mesh>;
  using BlockTypeGID = uint64_t;
  using BlockTypePtr = MeshBlock<BlockType>::Ptr;
  using MeshBlocks = std::vector<BlockTypePtr>;
  using GIDtoIdx = std::unordered_map<BlockTypeGID, size_t>;

  static constexpr const char* class_name = "Mesh";

private:
  // =================================================================
  // Private data
  /// The label of the mesh.
  Label label_;
  /// The vector of MeshBlocks.
  MeshBlocks blocks_;
  /// The number of blocks globally (between all ranks).
  size_t global_num_blocks_ = 0;
  /// The global bounding box of the mesh.
  torch::Tensor bbox_;
  /// Global ID to vector index map.
  GIDtoIdx index_map_;
  /// MPI rank of this mesh.
  int my_rank_;
  /// GID -> owning rank, for every GID in the whole mesh (identical on every
  /// rank). Trivially populated in finalize() (every GID -> this rank);
  /// overwritten by cull_blocks() with the real partition if distribute() is
  /// ever called.
  std::unordered_map<int64_t, int> gid2rank_;
  /// Elements per direction of every block of the whole mesh, per GID
  /// (identical on every rank). Set by finalize() and kept up to date by
  /// refinement, also for blocks on other ranks, so split_elements() can
  /// number the elements of the whole mesh without communication.
  std::vector<std::vector<int64_t>> global_shape_;

  // States
  bool is_connected_ = false;
  bool is_finalized_ = false;
  /// Tolerance of connect(), reused to re-match the faces of a connected
  /// mesh after refinement
  double connect_tol_ = 1e-8;

  // Thread lock
  std::mutex mesh_mutex;

  // =================================================================
  // Private methods
  [[nodiscard]] std::string error_context(const std::string& func_name) const
  {
    return "ttnte::mesh::" + std::string(class_name) + "::" + func_name;
  }
  void is_finalized_or_error(const std::string& func_name) const
  {
    if (!is_finalized_) {
      throw utils::runtime_error(*this, func_name,
        "This class must be finalized before running this method");
    }
  }
  void is_connected_or_error(const std::string& func_name) const
  {
    if (!is_connected_) {
      throw utils::runtime_error(*this, func_name,
        "This class must be connected before running this method");
    }
  }
  void is_not_finalized_or_error(const std::string& func_name) const
  {
    if (is_finalized_) {
      throw utils::runtime_error(
        *this, func_name, "This class has already been finalized");
    }
  }
  void is_not_connected_or_error(const std::string& func_name) const
  {
    if (is_connected_) {
      throw utils::runtime_error(
        *this, func_name, "This class has already been connected");
    }
  }

  /// @brief Every parametric direction of an ndim block, in order.
  static std::vector<size_t> all_dims(size_t ndim)
  {
    std::vector<size_t> dims(ndim);
    std::iota(dims.begin(), dims.end(), size_t {0});
    return dims;
  }

  /// @return The index in blocks_ of the block with this GID, or -1 if it is
  /// not on this rank. Before finalize() a GID is the block's index.
  int64_t local_index(int64_t gid) const
  {
    if (!is_finalized_)
      return gid;
    const auto it = index_map_.find(gid);
    return it == index_map_.end() ? -1 : static_cast<int64_t>(it->second);
  }

  /// @brief Replace every block by refine(block, gid, dims), dims all its
  /// directions. Each face keeps its boundary information (type, albedo,
  /// incident source, connections), except a projected incident source,
  /// which is tied to the face's basis, and each block its GID. On a
  /// connected mesh every connection is then re-matched to the neighbor's
  /// new face (update_connections()), which refine() also builds for
  /// neighbors on other ranks.
  /// @param refine (patch, gid, dims) -> refined patch, where the patch is a
  /// block (dims all its directions) or a face of block `gid` (dims the
  /// block's directions along the face, in order).
  template<typename Refine>
  void replace_blocks(const std::string& func_name, Refine&& refine)
  {
    std::lock_guard<std::mutex> lock(mesh_mutex);

    for (size_t i = 0; i < blocks_.size(); i++) {
      auto& bptr = blocks_[i];
      if (!bptr->is_finalized())
        bptr->finalize();
      for (const auto& boundary : bptr->get_boundary_info()) {
        const auto& source = boundary.get_source();
        if (source.has_value() &&
            source->projected_isotropic_source.has_value()) {
          throw utils::runtime_error(*this, error_context(func_name),
            "A projected incident source is tied to its face's basis and "
            "cannot be carried over to a refined block");
        }
      }
      const int64_t gid =
        is_finalized_ ? bptr->get_gid() : static_cast<int64_t>(i);
      auto refined = std::make_shared<BlockType>(
        refine(*bptr, gid, all_dims(bptr->get_ndim())));
      refined->get_boundary_info() = bptr->get_boundary_info();
      if (is_finalized_)
        refined->set_gid(gid);
      bptr = std::move(refined);
    }
    if (is_connected_)
      update_connections(func_name, refine);
  }

  /// @brief Re-match every connection of a connected mesh to the faces its
  /// blocks have now, as connect() matches them (with its tolerance):
  /// conforming if the faces agree control point by control point, else
  /// non-conforming (the same surface refined differently), keeping the
  /// neighbor's face for the interface integrals. The neighbors themselves
  /// do not change, so no geometric search is needed. A neighbor on another
  /// rank is not here: its face is rebuilt from the one cull_blocks() kept
  /// (NeighborInfo::neighbor_face), refined as the neighbor was. Refining a
  /// block's face along its directions gives the face of the refined block,
  /// since knot insertion and degree elevation act on every row of control
  /// points alike and keep a clamped patch's end rows.
  template<typename Refine>
  void update_connections(const std::string& func_name, Refine&& refine)
  {
    for (auto& block : blocks_) {
      const auto ndim = block->get_ndim();
      for (size_t dim = 0; dim < ndim; dim++) {
        for (bool is_upper : {false, true}) {
          auto& info = block->get_boundary_info(dim, is_upper);
          if (info.get_connections().empty())
            continue;
          const auto face = block->get_boundary(dim, is_upper);
          for (auto& conn : info.get_connections()) {
            const int64_t idx = local_index(conn.gid);
            BlockTypePtr other;
            if (idx >= 0) {
              other = blocks_[static_cast<size_t>(idx)]->get_boundary(
                conn.dim, conn.is_upper);
            } else {
              if (!conn.neighbor_face) {
                throw utils::runtime_error(*this, error_context(func_name),
                  "A connection to a block on another rank carries no face "
                  "of it to refine (cull_blocks() keeps one)");
              }
              if (!conn.neighbor_face->is_finalized())
                conn.neighbor_face->finalize();
              std::vector<size_t> dims;
              for (size_t d = 0; d < ndim; d++)
                if (d != conn.dim)
                  dims.push_back(d);
              // A point (the face of a 1-D block) has nothing to refine
              other = dims.empty() ? conn.neighbor_face
                                   : std::make_shared<BlockType>(refine(
                                       *conn.neighbor_face, conn.gid, dims));
            }
            auto [is_coupled, mapping, mapping_other] =
              get_boundary_mapping(face, other, dim, conn.dim, connect_tol_);
            const bool conforming = is_coupled;
            if (!is_coupled) {
              std::tie(is_coupled, mapping, mapping_other) =
                get_nonconforming_mapping(
                  face, other, dim, conn.dim, connect_tol_);
            }
            if (!is_coupled) {
              throw utils::runtime_error(*this, error_context(func_name),
                "A connected face no longer matches its neighbor after "
                "refinement");
            }
            conn.mapping = mapping;
            conn.conforming = conforming;
            // A remote neighbor's face is kept for the next refinement
            conn.neighbor_face = (conforming && idx >= 0) ? nullptr : other;
          }
        }
      }
    }
  }

  /// @return Elements per direction of every block of the whole mesh, per
  /// GID: global_shape_ once finalized, else read from the blocks (all on
  /// this rank, GID = position).
  std::vector<std::vector<int64_t>> element_shapes() const
  {
    if (is_finalized_)
      return global_shape_;
    std::vector<std::vector<int64_t>> shapes;
    shapes.reserve(blocks_.size());
    for (const auto& bptr : blocks_) {
      shapes.emplace_back();
      for (size_t d = 0; d < static_cast<size_t>(bptr->get_ndim()); d++)
        shapes.back().push_back(bptr->get_numel(d));
    }
    return shapes;
  }

  /// @return The C-order position of element `m` in a grid of `shape`.
  static int64_t flat_index(
    const std::vector<int64_t>& shape, const std::vector<int64_t>& m)
  {
    int64_t flat = 0;
    for (size_t d = 0; d < shape.size(); d++)
      flat = flat * shape[d] + m[d];
    return flat;
  }

  /// @return For the directions `dims` of a block (or of its face, whose
  /// k-th direction is dims[k]), the larger of degrees[dims[k]] and the
  /// patch's own degree (least degrees, as igakit's cad.refine), or empty if
  /// `degrees` is.
  std::vector<int64_t> least_degrees(const BlockType& patch,
    const std::vector<size_t>& dims, const std::vector<int64_t>& degrees,
    const std::string& func_name) const
  {
    if (degrees.empty())
      return {};
    if (degrees.size() != blocks_.front()->get_ndim()) {
      throw utils::runtime_error(*this, error_context(func_name),
        "`degrees` must be empty or have one entry per parametric "
        "dimension");
    }
    std::vector<int64_t> targets(dims.size());
    for (size_t k = 0; k < dims.size(); k++)
      targets[k] = std::max(degrees[dims[k]], patch.get_degree(k));
    return targets;
  }

  void check_added_blocks(const std::string& method_name) const
  {
    if (blocks_.empty()) {
      throw utils::runtime_error(*this, error_context(method_name),
        "No MeshBlocks were added to the mesh");
    }

    // Check each block has been finalized and if not we finalize them
    for (const auto& bptr : blocks_) {
      if (!bptr->is_finalized()) {
        bptr->finalize();
      }
    }

    // Make sure all blocks are on the same device with the same data type and
    // same dimensionality
    const auto& dtype = blocks_[0]->get_dtype();
    const auto& device = blocks_[0]->get_device();
    const auto& ndim = blocks_[0]->get_ndim();

    for (const auto& bptr : blocks_) {
      if (bptr->get_dtype() != dtype || bptr->get_device() != device) {
        throw utils::runtime_error(*this, error_context(method_name),
          "All blocks must be on the same device with the same data type");
      }
      if (bptr->get_ndim() != ndim) {
        throw utils::runtime_error(*this, error_context(method_name),
          "All blocks must have the same number of dimensions");
      }
    }
  }

  // =================================================================
  // Private constructors
  Mesh(const parallel::ParallelContext& mpi_context,
    std::optional<std::string> label = std::nullopt)
    : my_rank_(mpi_context.rank()),
      label_(label.has_value() ? Label::from_string(*label)
                               : Label::create_internal())
  {}
  Mesh(int my_rank, std::optional<std::string> label = std::nullopt)
    : my_rank_(my_rank), label_(label.has_value() ? Label::from_string(*label)
                                                  : Label::create_internal())
  {}

public:
  // =================================================================
  // Public methods
  /// @brief Create a new Mesh and return a shared pointer to it.
  template<typename... Args>
  static Ptr create(Args&&... args)
  {
    return std::shared_ptr<Mesh<BlockType>>(
      new Mesh<BlockType>(std::forward<Args>(args)...));
  }

  /// @return Is the Mesh immutable?
  bool is_finalized() const noexcept { return is_finalized_; }
  /// @return Has the MeshBlocks in the mesh been connected?
  bool is_connected() const noexcept { return is_connected_; }
  /// @brief Run a final check on the mesh, set all unknown boundary conditions
  /// to vacuum, and set the Mesh to immutable. This can be called when the mesh
  /// has been connected but has yet to be finalized
  void finalize()
  {
    // Lock class from multiple threads calling
    std::lock_guard<std::mutex> lock(mesh_mutex);

    is_connected_or_error("finalize");
    is_not_finalized_or_error("finalize");

    // Iterate through the remaining unknown boundary types and set them as
    // vacuum
    for (size_t i = 0; i < blocks_.size(); i++) {
      const auto& bptr = blocks_[i];

      // Add a global ID
      bptr->set_gid(i);
      index_map_[i] = i;

      // Trivially populate gid2rank_ (every GID -> this rank) so it's
      // meaningful without ever having to call cull_blocks() -- e.g. a
      // single-rank run, or a mesh nobody ever distributes. cull_blocks()
      // overwrites this with the real partition if/when it's called.
      gid2rank_[i] = my_rank_;

      global_shape_.emplace_back();
      for (size_t d = 0; d < static_cast<size_t>(bptr->get_ndim()); d++)
        global_shape_.back().push_back(bptr->get_numel(d));

      for (size_t dim = 0; dim < blocks_[0]->get_ndim(); dim++) {
        for (bool is_upper : {false, true}) {
          if (bptr->get_boundary_info(dim, is_upper).get_type() ==
              physics::BoundaryType::UNKNOWN) {
            bptr->set_boundary_type(
              dim, is_upper, physics::BoundaryType::VACUUM);
          }
        }
      }
    }

    is_finalized_ = true;
  };

  /// @brief Reserve positions in the MeshBlock vector. This can be called
  /// before the mesh has been connected and finalized.
  /// @param size The new maximum number of MeshBlocks the vector can hold.
  void reserve(const size_t& size)
  {
    // Lock class from multiple threads calling
    std::lock_guard<std::mutex> lock(mesh_mutex);

    is_not_connected_or_error("reserve");
    is_not_finalized_or_error("reserve");

    blocks_.reserve(size);
  }

  /// @brief Add a new MeshBlock to the Mesh. This can be called
  /// before the mesh has been connected and finalized.
  /// @param new_block The shared pointer to the new mesh block.
  void add_block(BlockTypePtr new_block)
  {
    // Lock class from multiple threads calling
    std::lock_guard<std::mutex> lock(mesh_mutex);

    is_not_connected_or_error("add_block");
    is_not_finalized_or_error("add_block");

    blocks_.push_back(new_block);

    // Set the number of blocks
    global_num_blocks_ = blocks_.size();
  }

  /// @brief Uniform refinement of every block: each is elevated to at least
  /// `degrees` (if given), then every knot span is split into factors[d]
  /// equal parametric pieces (BlockType::elevate_degree(),
  /// BlockType::refine(): igakit's cad.refine(nrb, factor, degree)).
  /// Blocks keep their order, GID, fill, fixed source and boundary
  /// conditions; on a connected mesh the connections are re-matched
  /// (replace_blocks()), so faces whose directions get different factors
  /// become non-conforming. Allowed at any stage, also on a distributed
  /// mesh, but before anything is assembled or set up on it.
  /// @param factors One factor >= 1 per parametric dimension.
  /// @param degrees Least degree per parametric dimension, or empty.
  void refine(const std::vector<int64_t>& factors,
    const std::vector<int64_t>& degrees = {})
  {
    replace_blocks("refine",
      [&](const BlockType& patch, int64_t, const std::vector<size_t>& dims) {
        if (factors.size() != blocks_.front()->get_ndim()) {
          throw utils::runtime_error(*this, error_context("refine"),
            "`factors` must have one entry per parametric dimension");
        }
        std::vector<int64_t> f;
        for (auto d : dims)
          f.push_back(factors[d]);
        const auto targets = least_degrees(patch, dims, degrees, "refine");
        if (targets.empty())
          return patch.refine(f);
        return patch.elevate_degree(targets).refine(f);
      });
    for (auto& shape : global_shape_)
      for (size_t d = 0; d < shape.size(); d++)
        shape[d] *= factors[d];
  }

  /// @brief Refinement of every block with one factor per knot span: block
  /// `gid` is elevated to at least `degrees` (if given), then its k-th span
  /// along direction d is split into counts[gid][d][k] equal parametric
  /// pieces (BlockType::refine_spans()). With refine_counts() of the
  /// connected coarse mesh, conforming faces stay conforming. Blocks keep
  /// their order, GID, fill, fixed source and boundary conditions; on a
  /// connected mesh the connections are re-matched (replace_blocks()). On a
  /// distributed mesh only this rank's blocks are refined, and the faces of
  /// their neighbors on other ranks are rebuilt here from `counts`, so take
  /// them from refine_counts() before distributing (every rank gets the same
  /// ones). Allowed at any stage, but before anything is assembled or set up
  /// on the mesh.
  /// @param counts Per GID (before finalize(), the insertion order), per
  /// direction, one factor per knot span, for every block of the mesh.
  /// @param degrees Least degree per parametric dimension, or empty.
  void refine_spans(
    const std::vector<std::vector<std::vector<int64_t>>>& counts,
    const std::vector<int64_t>& degrees = {})
  {
    if (counts.size() != global_num_blocks_) {
      throw utils::runtime_error(*this, error_context("refine_spans"),
        "`counts` must have one entry per block of the whole mesh");
    }
    // The new element shapes of every block, checked first for those on
    // other ranks (which this rank does not refine)
    auto new_shape = global_shape_;
    for (size_t g = 0; g < new_shape.size(); g++) {
      if (counts[g].size() != new_shape[g].size()) {
        throw utils::runtime_error(*this, error_context("refine_spans"),
          "Every entry of `counts` must have one entry per parametric "
          "dimension");
      }
      for (size_t d = 0; d < new_shape[g].size(); d++) {
        if (static_cast<int64_t>(counts[g][d].size()) != new_shape[g][d]) {
          throw utils::runtime_error(*this, error_context("refine_spans"),
            "counts[" + std::to_string(g) + "][" + std::to_string(d) +
              "] must have one entry per knot span of the block");
        }
        new_shape[g][d] = std::accumulate(
          counts[g][d].begin(), counts[g][d].end(), int64_t {0});
      }
    }
    replace_blocks("refine_spans", [&](const BlockType& patch, int64_t gid,
                                     const std::vector<size_t>& dims) {
      const auto& c = counts[static_cast<size_t>(gid)];
      if (c.size() != blocks_.front()->get_ndim()) {
        throw utils::runtime_error(*this, error_context("refine_spans"),
          "Every entry of `counts` must have one entry per parametric "
          "dimension");
      }
      std::vector<std::vector<int64_t>> f;
      for (auto d : dims)
        f.push_back(c[d]);
      const auto targets = least_degrees(patch, dims, degrees, "refine_spans");
      if (targets.empty())
        return patch.refine_spans(f);
      return patch.elevate_degree(targets).refine_spans(f);
    });
    global_shape_ = std::move(new_shape);
  }

  /// @brief Refinement of every block to a target element size, after
  /// elevating to at least `degrees`. Blocks keep their order, GID, fill,
  /// fixed source and boundary conditions.
  /// - Before connect(): each block on its own (BlockType::refine_to_size()):
  ///   every knot span is split into ceil(L / h) equal parametric pieces, L
  ///   its longest boundary edge. Neighbors generally end up with different
  ///   knots along shared faces (non-conforming interfaces, which connect()
  ///   detects).
  /// - After connect(), while every block is on this rank:
  ///   refine_spans(refine_counts(h)), so spans tied through conforming faces
  ///   share one count and those faces stay conforming; the connections are
  ///   re-matched. On a distributed mesh call refine_counts() before
  ///   distributing and refine_spans() after.
  /// @param h Target element size (physical units, > 0).
  /// @param degrees Least degree per parametric dimension, or empty.
  void refine_to_size(double h, const std::vector<int64_t>& degrees = {})
  {
    if (is_connected_) {
      refine_spans(refine_counts(h), degrees);
      return;
    }
    replace_blocks("refine_to_size",
      [&](const BlockType& patch, int64_t, const std::vector<size_t>&) {
        return patch.refine_to_size(h, degrees);
      });
  }

  /// @brief Pieces per knot span for a target element size that keep the
  /// connected (coarse) mesh's conforming faces conforming. Spans tied by a
  /// conforming face (through its flips and permutation) form one group, and
  /// every span of a group gets the group's largest BlockType::size_factors()
  /// count, so elements still average at most h along every span. Faces
  /// that are already non-conforming tie nothing. The counts depend only on
  /// the coarse geometry, so every rank holding the coarse mesh gets the
  /// same ones. Degree elevation keeps the distinct knots, so they hold at
  /// any degree. Needs every block on this rank (before distributing).
  /// @param h Target element size (physical units, > 0).
  /// @return Per GID (insertion order), per direction, one factor per knot
  /// span (refine_spans()).
  std::vector<std::vector<std::vector<int64_t>>> refine_counts(double h)
  {
    std::lock_guard<std::mutex> lock(mesh_mutex);
    is_connected_or_error("refine_counts");
    if (blocks_.size() != global_num_blocks_) {
      throw utils::runtime_error(*this, error_context("refine_counts"),
        "Needs every block of the mesh: call it before distributing, then "
        "refine_spans() with its counts after");
    }

    // Every block's own counts, and a union-find over all its spans
    std::vector<std::vector<std::vector<int64_t>>> counts;
    std::vector<std::vector<int64_t>> offsets;
    int64_t num_spans = 0;
    for (const auto& bptr : blocks_) {
      counts.push_back(bptr->size_factors(h));
      offsets.emplace_back();
      for (const auto& spans : counts.back()) {
        offsets.back().push_back(num_spans);
        num_spans += static_cast<int64_t>(spans.size());
      }
    }
    std::vector<int64_t> parent(num_spans);
    std::iota(parent.begin(), parent.end(), 0);
    auto find = [&parent](int64_t x) {
      while (parent[x] != x) {
        parent[x] = parent[parent[x]];
        x = parent[x];
      }
      return x;
    };

    // Tie the spans of every conforming face to the neighbor's: tangential
    // direction i of the face (the block's directions but the face's own, in
    // order) is the neighbor's direction perm[d], reversed if flip[i]
    for (size_t a = 0; a < blocks_.size(); a++) {
      const auto& block = blocks_[a];
      const int64_t ndim = static_cast<int64_t>(block->get_ndim());
      for (int64_t dim = 0; dim < ndim; dim++) {
        for (bool is_upper : {false, true}) {
          const auto& info = block->get_boundary_info(dim, is_upper);
          for (const auto& conn : info.get_connections()) {
            if (!conn.conforming)
              continue;
            const auto b = static_cast<size_t>(local_index(conn.gid));
            int64_t i = 0;
            for (int64_t da = 0; da < ndim; da++) {
              if (da == dim)
                continue;
              const int64_t db = conn.mapping.perm[da];
              const bool flip = conn.mapping.flip[i++];
              const auto n = static_cast<int64_t>(counts[a][da].size());
              if (static_cast<int64_t>(counts[b][db].size()) != n)
                continue;
              for (int64_t k = 0; k < n; k++) {
                const int64_t kb = flip ? n - 1 - k : k;
                parent[find(offsets[a][da] + k)] = find(offsets[b][db] + kb);
              }
            }
          }
        }
      }
    }

    // Each group's largest count, given to all its spans
    std::vector<int64_t> group_max(num_spans, 1);
    for (size_t a = 0; a < counts.size(); a++)
      for (size_t d = 0; d < counts[a].size(); d++)
        for (size_t k = 0; k < counts[a][d].size(); k++) {
          auto& m = group_max[find(offsets[a][d] + k)];
          m = std::max(m, counts[a][d][k]);
        }
    for (size_t a = 0; a < counts.size(); a++)
      for (size_t d = 0; d < counts[a].size(); d++)
        for (size_t k = 0; k < counts[a][d].size(); k++)
          counts[a][d][k] = group_max[find(offsets[a][d] + k)];
    return counts;
  }

  /// @brief Replace every block by its elements (BlockType::split_elements(),
  /// one block per knot span product in C order, each with a Bernstein
  /// basis): the fully discontinuous (FDG) mesh of the current one. Element
  /// e of block `gid` gets GID offset[gid] + e, offset the running element
  /// count over the GIDs of the whole mesh, and keeps the block's fill and
  /// fixed source. Faces on the block's boundary keep its boundary
  /// information (type, albedo, incident source).
  /// - Before connect(): only the blocks are replaced; connect() then joins
  ///   the elements.
  /// - On a connected mesh, every element is connected directly: to the
  ///   next element of its block across interior faces, and across the
  ///   block's faces to the neighbor's element on the face (found through
  ///   the connection's flips and permutation, which the elements inherit).
  ///   Needs every connection to be conforming (refine_counts() keeps them
  ///   so), since an element face on a non-conforming interface would meet
  ///   parts of several of the neighbor's. Works on a distributed mesh too,
  ///   with only this rank's blocks split: the element counts of the others
  ///   are kept by the mesh, and their faces (NeighborInfo::neighbor_face)
  ///   are split here.
  /// Before anything is assembled or set up on the mesh.
  void split_elements()
  {
    std::lock_guard<std::mutex> lock(mesh_mutex);
    const std::string func_name = "split_elements";

    // Every block of the whole mesh and its first element's GID
    for (auto& bptr : blocks_)
      if (!bptr->is_finalized())
        bptr->finalize();
    const auto shapes = element_shapes();
    std::vector<int64_t> offsets(shapes.size() + 1, 0);
    for (size_t g = 0; g < shapes.size(); g++) {
      offsets[g + 1] =
        offsets[g] + std::accumulate(shapes[g].begin(), shapes[g].end(),
                       int64_t {1}, std::multiplies<int64_t> {});
    }

    for (size_t i = 0; i < blocks_.size(); i++) {
      const auto& bptr = blocks_[i];
      const int64_t gid =
        is_finalized_ ? bptr->get_gid() : static_cast<int64_t>(i);
      for (size_t d = 0; d < static_cast<size_t>(bptr->get_ndim()); d++) {
        if (bptr->get_numel(d) != shapes[gid][d]) {
          throw utils::runtime_error(*this, error_context(func_name),
            "The element counts kept by the mesh do not match block " +
              std::to_string(gid));
        }
      }
      for (const auto& boundary : bptr->get_boundary_info()) {
        const auto& source = boundary.get_source();
        if (source.has_value() &&
            source->projected_isotropic_source.has_value()) {
          throw utils::runtime_error(*this, error_context(func_name),
            "A projected incident source is tied to its face's basis and "
            "cannot be carried over to the face's elements");
        }
        for (const auto& conn : boundary.get_connections()) {
          if (!conn.conforming) {
            throw utils::runtime_error(*this, error_context(func_name),
              "Every connection must be conforming: an element face on a "
              "non-conforming interface meets parts of several of the "
              "neighbor's (refine with refine_counts() to keep conforming "
              "faces conforming)");
          }
        }
      }
    }

    MeshBlocks new_blocks;
    new_blocks.reserve(static_cast<size_t>(offsets.back()));
    for (size_t i = 0; i < blocks_.size(); i++) {
      const auto& block = blocks_[i];
      const int64_t gid =
        is_finalized_ ? block->get_gid() : static_cast<int64_t>(i);
      const int rank = is_finalized_ ? gid2rank_.at(gid) : my_rank_;
      const auto& shape = shapes[gid];
      const auto ndim = static_cast<size_t>(block->get_ndim());

      // The elements of the faces of neighbors on other ranks, per face and
      // connection (in the neighbor's face order)
      std::vector<std::vector<std::vector<BlockTypePtr>>> remote_faces(
        2 * ndim);
      for (size_t f = 0; f < 2 * ndim; f++) {
        for (const auto& conn :
          block->get_boundary_info()[f].get_connections()) {
          remote_faces[f].emplace_back();
          if (local_index(conn.gid) >= 0 || !conn.neighbor_face)
            continue;
          if (!conn.neighbor_face->is_finalized())
            conn.neighbor_face->finalize();
          if (conn.neighbor_face->get_ndim() == 0)
            remote_faces[f].back().push_back(conn.neighbor_face);
          else
            remote_faces[f].back() = conn.neighbor_face->split_elements();
        }
      }

      auto elements = block->split_elements();
      std::vector<int64_t> m(ndim, 0);
      for (size_t e = 0; e < elements.size(); e++) {
        // C-order multi-index of element e
        int64_t rem = static_cast<int64_t>(e);
        for (size_t d = ndim; d-- > 0;) {
          m[d] = rem % shape[d];
          rem /= shape[d];
        }
        auto& element = elements[e];
        for (size_t dim = 0; dim < ndim; dim++) {
          for (bool is_upper : {false, true}) {
            const bool on_face =
              is_upper ? m[dim] == shape[dim] - 1 : m[dim] == 0;
            if (!on_face) {
              // The next element of this block, through identical faces
              if (!is_connected_)
                continue;
              auto next = m;
              next[dim] += is_upper ? 1 : -1;
              BoundaryMapping mapping;
              mapping.flip.assign(ndim - 1, false);
              for (size_t d = 0; d < ndim; d++)
                mapping.perm.push_back(static_cast<int64_t>(d));
              element->add_connection(dim, is_upper,
                {offsets[gid] + flat_index(shape, next),
                  dim * 2 + static_cast<size_t>(!is_upper), rank, dim,
                  !is_upper, mapping, true, nullptr});
              continue;
            }

            // The block's face: its boundary information, and its
            // connections to the neighbor's element on the face
            const size_t f = dim * 2 + static_cast<size_t>(is_upper);
            const auto& info = block->get_boundary_info()[f];
            auto& element_info = element->get_boundary_info(dim, is_upper);
            element_info.set_type(info.get_type());
            element_info.set_albedo(info.albedo());
            if (info.get_source().has_value())
              element_info.set_source(*info.get_source());
            const auto& conns = info.get_connections();
            for (size_t c = 0; c < conns.size(); c++) {
              const auto& conn = conns[c];
              const auto& other_shape = shapes[conn.gid];
              std::vector<int64_t> other(ndim);
              other[conn.dim] = conn.is_upper ? other_shape[conn.dim] - 1 : 0;
              size_t k = 0;
              for (size_t da = 0; da < ndim; da++) {
                if (da == dim)
                  continue;
                const auto db = static_cast<size_t>(conn.mapping.perm[da]);
                other[db] =
                  conn.mapping.flip[k++] ? other_shape[db] - 1 - m[da] : m[da];
              }
              NeighborInfo ninfo = conn;
              ninfo.gid = offsets[conn.gid] + flat_index(other_shape, other);
              ninfo.neighbor_face = nullptr;
              if (!remote_faces[f][c].empty()) {
                // The element of the neighbor's face, in its face order
                std::vector<int64_t> face_shape, face_m;
                for (size_t db = 0; db < ndim; db++) {
                  if (db == conn.dim)
                    continue;
                  face_shape.push_back(other_shape[db]);
                  face_m.push_back(other[db]);
                }
                ninfo.neighbor_face = remote_faces[f][c][static_cast<size_t>(
                  flat_index(face_shape, face_m))];
              }
              element_info.add_connection(ninfo);
            }
          }
        }
        if (is_finalized_)
          element->set_gid(offsets[gid] + static_cast<int64_t>(e));
        new_blocks.push_back(std::move(element));
      }
    }

    blocks_ = std::move(new_blocks);
    global_num_blocks_ = static_cast<size_t>(offsets.back());
    if (is_finalized_) {
      GIDtoIdx index_map;
      for (size_t i = 0; i < blocks_.size(); i++)
        index_map[blocks_[i]->get_gid()] = i;
      index_map_ = std::move(index_map);
      std::unordered_map<int64_t, int> gid2rank;
      for (size_t g = 0; g < shapes.size(); g++)
        for (int64_t e = offsets[g]; e < offsets[g + 1]; e++)
          gid2rank[e] = gid2rank_.at(static_cast<int64_t>(g));
      gid2rank_ = std::move(gid2rank);
      global_shape_.assign(global_num_blocks_,
        std::vector<int64_t>(shapes.empty() ? 0 : shapes.front().size(), 1));
    }
  }

  /// @brief Connect the mesh blocks to each other. We build an undirected graph
  /// of boundaries each pointing to their neighboring MeshBlock. Note this
  /// assumes no hanging nodes at the coarsest level (assumed to be what is
  /// already in the vector of MeshBlocks). Here we calculate the global
  /// bounding box and populate the boundary vectors of each MeshBlock. We use
  /// the center of the bounding box for each MeshBlock to determine the initial
  /// connectivity and then check the MeshBlock coordinates at each face. We
  /// compute any flips or permutations for ghost boundary passing. This may be
  /// called once before the mesh is finalized. Ensure all MeshBlocks have been
  /// added first.
  /// @param tol The tolerance for the geometric checks.
  void connect(const double& tol = 1e-8)
  {
    // Lock class from multiple threads calling
    std::lock_guard<std::mutex> lock(mesh_mutex);

    // State checks
    is_not_connected_or_error("connect");
    connect_tol_ = tol;
    is_not_finalized_or_error("connect");
    check_added_blocks("connect");

    // Calculate the global bounding box from points ON the geometry, not from
    // the control points: a curved boundary's control points can lie outside
    // the domain (the middle control point of a 90-degree arc of radius r is
    // at r sqrt(2)), which would place set_axis_aligned_conditions()' planes
    // beyond the faces that lie on them. A flat face is sampled exactly at
    // every point, so the planes come out exactly; a curved surface can only
    // come out inside its true extent, never beyond it.
    {
      const std::vector<double> s = {0.0, 0.25, 0.5, 0.75, 1.0};
      torch::Tensor bbox_min, bbox_max;
      for (const auto& bptr : blocks_) {
        const auto points = sample_face(bptr, s);
        const auto flat = points.reshape({-1, points.size(-1)});
        const auto lo = std::get<0>(flat.min(0));
        const auto hi = std::get<0>(flat.max(0));
        bbox_min = bbox_min.defined() ? torch::min(bbox_min, lo) : lo;
        bbox_max = bbox_max.defined() ? torch::max(bbox_max, hi) : hi;
      }
      bbox_ = torch::stack({bbox_min, bbox_max}, 0);
    }

    // Hash for the boundaries with matching centroids
    std::unordered_map<PointKey,
      std::vector<std::tuple<size_t, uint64_t, bool>>, PointHash>
      spatial_hash;
    spatial_hash.reserve(blocks_.size() * blocks_[0]->get_ndim() * 2);

    // Iterate through each mesh block face, find the centroid, add it to the
    // hash
    for (size_t i = 0; i < blocks_.size(); i++) {
      const auto& block = blocks_[i];
      for (size_t dim = 0; dim < block->get_ndim(); dim++) {
        for (bool is_upper : {false, true}) {
          // Get the boundary mesh block
          const auto& bblock = block->get_boundary(dim, is_upper);

          // Check if the face is degenerate and set it to be so
          if (is_face_degenerate(bblock->get_coords(), tol)) {
            block->set_boundary_type(
              dim, is_upper, physics::BoundaryType::DEGENERATE);
          } else {
            // Key: the face's point at its parametric center, which (unlike
            // the control-point bounding box) does not depend on how the
            // face is refined and is invariant under its flips and
            // permutations
            auto key = PointKey(sample_face(bblock, {0.5}).reshape({-1}), tol);
            spatial_hash[key].push_back(std::make_tuple(i, dim, is_upper));
          }
        }
      }
    }

    // Find the neighbors for each boundary (if internal)
    for (auto it = spatial_hash.begin(); it != spatial_hash.end(); it++) {
      // The faces for this point
      const auto& faces = it->second;

      // Check if this face is on a boundary with no matches
      if (faces.size() == 1) {
        continue;
      }

      // Given the coarse mesh must have no hanging nodes we expect each
      // face has exactly two mesh blocks
      bool found_match = false;
      size_t i = 0;

      do {
        if (i >= faces.size()) {
          break;
        }

        const auto& [block_a_idx, dim_a, is_upper_a] = faces[i];

        // Get the main MeshBlock
        auto& block_a = blocks_[block_a_idx];
        const auto& bblock_a = block_a->get_boundary(dim_a, is_upper_a);

        // Iterate through the other faces
        for (size_t j = i + 1; j < faces.size(); j++) {
          const auto& [block_b_idx, dim_b, is_upper_b] = faces[j];

          // Get this block and its boundary
          auto& block_b = blocks_[block_b_idx];
          const auto& bblock_b = block_b->get_boundary(dim_b, is_upper_b);

          // Call boundary mapping which is a vector of true/false info
          // For D dimensions:
          // Conforming faces match control point by control point;
          // otherwise both faces must be the same surface (refined
          // differently, no T-junctions)
          auto [is_coupled, mapping_a, mapping_b] =
            get_boundary_mapping(bblock_a, bblock_b, dim_a, dim_b, tol);
          bool conforming = is_coupled;
          if (!is_coupled) {
            std::tie(is_coupled, mapping_a, mapping_b) =
              get_nonconforming_mapping(bblock_a, bblock_b, dim_a, dim_b, tol);
          }

          if (is_coupled) {
            const size_t face_a_id =
              dim_a * 2 + static_cast<size_t>(is_upper_a);
            const size_t face_b_id =
              dim_b * 2 + static_cast<size_t>(is_upper_b);

            // Set the mapping and neighbor information for each boundary
            block_a->add_connection(dim_a, is_upper_a,
              {static_cast<int64_t>(block_b_idx), face_b_id, my_rank_, dim_b,
                is_upper_b, mapping_a, conforming,
                conforming ? nullptr : bblock_b});
            block_b->add_connection(dim_b, is_upper_b,
              {static_cast<int64_t>(block_a_idx), face_a_id, my_rank_, dim_a,
                is_upper_a, mapping_b, conforming,
                conforming ? nullptr : bblock_a});

            // We found a match
            found_match = true;
            break;
          }
        }
        i++;
      } while (!found_match);
    }

    is_connected_ = true;
  }

  /// @brief Check if a boundary is degenerate. An example of a degenerate face
  /// is the corner of a quarter circle NURBS patch. The boundary is isolated to
  /// a single point and thus its area is zero. For degenerate boundaries we
  /// treat them as vacuum boundaries.
  /// @param coords The mesh coordinates.
  /// @param tol The tolerance for geometric checks.
  /// @return Whether the face is degenerate or not.
  static bool is_face_degenerate(const torch::Tensor& coords, double tol = 1e-8)
  {
    // Determine topological dimension (grid_ndim)
    // coords shape is [N1, ..., ND, spatial_dims]
    int64_t tensor_ndim = coords.ndimension();
    int64_t grid_ndim = tensor_ndim - 1;

    // Flatten the grid so we just have a list of points: [Total_Points,
    // Spatial_Dims]
    torch::Tensor pts = coords.reshape({-1, coords.size(-1)});

    // Center the points around their mean
    torch::Tensor center = pts.mean(0);
    torch::Tensor centered_pts = pts - center;

    // Perform SVD to find the physical rank
    // linalg_svd returns a tuple: (U, S, Vh). We only need the singular values
    // (S).
    const auto& s = torch::linalg_svdvals(centered_pts);

    // Count how many singular values are significantly larger than zero
    // This tells us how many physical dimensions the points actually span.
    int physical_rank = (s > tol).sum().item<int>();

    // If the physical rank is less than the grid topology, it has collapsed.
    return physical_rank < grid_ndim;
  }

  /// @brief Check if the two faces match and determine if the dimensions must
  /// permute or flip to make this work.
  /// @param face_a  The first boundary represented as another MeshBlock.
  /// @param face_b  The second boundary represented as another MeshBlock.
  /// @param dim_a   Parametric dimension of the face in block A (0-based).
  /// @param dim_b   Parametric dimension of the face in block B (0-based).
  /// @return A tuple where the first element is a Boolean of whether the two
  /// boundaries match, the second is the mapping for data received from face_b
  /// going to face_a, and the third is the opposite of the first mapping.
  ///
  /// mapping.perm is the full spatial TT core permutation: perm[i] is the
  /// SOURCE spatial index whose data belongs at TARGET spatial position i.
  /// mapping.flip[k] is whether the k-th perpendicular TARGET dimension
  /// (enumerated by skipping the face dimension in natural order) is reversed.
  static std::tuple<bool, BoundaryMapping, BoundaryMapping>
  get_boundary_mapping(const BlockTypePtr& face_a, const BlockTypePtr& face_b,
    size_t dim_a, size_t dim_b, const double& tol = 1e-8)
  {
    // Boundary mappings to fill
    BoundaryMapping mapping_a;
    BoundaryMapping mapping_b;

    // Check they have the same number of elements, dimensions, and their
    // bounding box matches
    if (face_a->get_numel() != face_b->get_numel() ||
        face_a->get_ndim() != face_b->get_ndim() ||
        !torch::allclose(face_a->get_bbox(), face_b->get_bbox(), tol, tol)) {
      return std::make_tuple(false, mapping_a, mapping_b);
    }

    // Get mesh points (N1, ..., ND, xyz)
    return search_mapping(
      face_a->get_coords(), face_b->get_coords(), dim_a, dim_b, tol);
  }

  /// @brief Match two faces that are the same surface but refined
  /// differently (different knot vectors or degrees, whole face to whole
  /// face). The faces are compared by their geometry at a grid of
  /// parametric points symmetric about the center, so flips and
  /// permutations of the parametric axes are found as in
  /// get_boundary_mapping(). The faces must share their parametrization up
  /// to those flips and permutations (e.g. both refined from one patch by
  /// knot insertion and degree elevation).
  /// @param face_a  The first boundary represented as another MeshBlock.
  /// @param face_b  The second boundary represented as another MeshBlock.
  /// @param dim_a   Parametric dimension of the face in block A (0-based).
  /// @param dim_b   Parametric dimension of the face in block B (0-based).
  /// @param tol The tolerance for the geometric checks.
  /// @return As get_boundary_mapping().
  static std::tuple<bool, BoundaryMapping, BoundaryMapping>
  get_nonconforming_mapping(const BlockTypePtr& face_a,
    const BlockTypePtr& face_b, size_t dim_a, size_t dim_b,
    const double& tol = 1e-8)
  {
    if (face_a->get_ndim() != face_b->get_ndim()) {
      return std::make_tuple(false, BoundaryMapping(), BoundaryMapping());
    }
    // The ends and center, plus two off-center, asymmetric points: on a
    // symmetric face the symmetric samples alone cannot tell a permutation
    // or flip of the parameters from the identity
    const std::vector<double> s = {0.0, 0.137, 0.5, 0.863, 1.0};
    return search_mapping(
      sample_face(face_a, s), sample_face(face_b, s), dim_a, dim_b, tol);
  }

  /// @return The face evaluated on the tensor grid of the normalized
  /// parametric coordinates `s` in every dimension, shaped (n, ..., n, xyz).
  static torch::Tensor sample_face(
    const BlockTypePtr& face, const std::vector<double>& s)
  {
    // Point faces (1-D blocks) have no parameters
    if (face->get_basis().empty()) {
      return face->get_coords().to(torch::kFloat64).cpu();
    }
    c10::SmallVector<torch::Tensor, 3> coords;
    for (const auto& basis : face->get_basis()) {
      const auto knots = basis.get_unique_knots();
      const double lo = knots[0].template item<double>();
      const double hi = knots[-1].template item<double>();
      auto u = torch::tensor(s, torch::kFloat64) * (hi - lo) + lo;
      coords.push_back(u.to(knots.options()));
    }
    return face->evaluate(coords).to(torch::kFloat64).cpu();
  }

  /// @brief Find the permutation and flips of the parametric axes that map
  /// the points of face B onto those of face A.
  /// @param coords_a (N1, ..., ND, xyz) points of face A.
  /// @param coords_b (N1, ..., ND, xyz) points of face B.
  /// @param dim_a Parametric dimension of the face in block A.
  /// @param dim_b Parametric dimension of the face in block B.
  /// @param tol The tolerance for the geometric checks.
  /// @return As get_boundary_mapping().
  static std::tuple<bool, BoundaryMapping, BoundaryMapping> search_mapping(
    const torch::Tensor& coords_a, const torch::Tensor& coords_b, size_t dim_a,
    size_t dim_b, const double& tol)
  {
    BoundaryMapping mapping_a;
    BoundaryMapping mapping_b;
    const int64_t ndim = coords_a.dim() - 1;
    if (coords_b.dim() != coords_a.dim()) {
      return std::make_tuple(false, mapping_a, mapping_b);
    }

    // Permutation generator
    c10::SmallVector<int64_t, 2> p(ndim);
    std::iota(p.begin(), p.end(), 0);

    // Search all permutations possible
    do {
      // Search all possible flip states
      int num_flip_states = 1 << ndim;
      for (int flip_state = 0; flip_state < num_flip_states; flip_state++) {
        c10::SmallVector<int64_t, 2> flip_dims;
        c10::SmallVector<bool, 2> current_flips(ndim, false);

        // Decode the bitmask into actual tensor dimensions to flip
        for (int d = 0; d < ndim; ++d) {
          if ((flip_state >> d) & 1) {
            flip_dims.push_back(d);
            current_flips[d] = true;
          }
        }

        // Apply mapping to the other face
        c10::SmallVector<int64_t, 3> full_p(p.begin(), p.end());
        full_p.push_back(ndim);
        torch::Tensor test_b = coords_b.permute(full_p);
        if (!flip_dims.empty()) {
          test_b = test_b.flip(flip_dims);
        }

        // Check for an exact match
        if (coords_a.sizes() == test_b.sizes() &&
            torch::allclose(coords_a, test_b, tol, tol)) {
          // Compute inverse face-coord permutation (used for mapping_b flip)
          c10::SmallVector<int64_t, 2> p_inv(ndim);
          c10::SmallVector<bool, 2> f_inv(ndim, false);
          for (int i = 0; i < ndim; ++i) {
            p_inv[p[i]] = i;
            f_inv[p[i]] = current_flips[i];
          }

          // Build perpendicular spatial dimension lists for each side.
          // num_dim = ndim + 1 = NumDim (full number of spatial dimensions).
          const int64_t num_dim = ndim + 1;
          c10::SmallVector<int64_t, 3> tgt_perp_a, src_perp_a;
          c10::SmallVector<int64_t, 3> tgt_perp_b, src_perp_b;
          for (int64_t d = 0; d < num_dim; ++d) {
            if (d != static_cast<int64_t>(dim_a)) {
              tgt_perp_a.push_back(d);
              src_perp_b.push_back(d);
            }
            if (d != static_cast<int64_t>(dim_b)) {
              src_perp_a.push_back(d);
              tgt_perp_b.push_back(d);
            }
          }

          // Full spatial TT core permutation: perm[i] = source spatial index
          // for target spatial position i.
          //
          // How face A reads face B's ghost data (target=A, source=B):
          c10::SmallVector<int64_t, 3> perm_a(num_dim);
          perm_a[dim_a] = static_cast<int64_t>(dim_b);
          for (int64_t i = 0; i < ndim; ++i) {
            perm_a[tgt_perp_a[i]] = src_perp_a[p[i]];
          }
          mapping_a.perm = perm_a;
          mapping_a.flip = current_flips;

          // How face B reads face A's ghost data (target=B, source=A):
          c10::SmallVector<int64_t, 3> perm_b(num_dim);
          perm_b[dim_b] = static_cast<int64_t>(dim_a);
          for (int64_t i = 0; i < ndim; ++i) {
            perm_b[tgt_perp_b[i]] = src_perp_b[p_inv[i]];
          }
          mapping_b.perm = perm_b;
          mapping_b.flip = f_inv;

          return std::make_tuple(true, mapping_a, mapping_b);
        }
      }
    } while (std::next_permutation(p.begin(), p.end()));

    // No matches found
    return std::make_tuple(false, mapping_a, mapping_b);
  }

  /// @brief Set the boundary conditions along the minimum and/or maximum of
  /// some prescribed dimensions. This assumes the boundaries are along
  /// Euclidean axes.
  /// @param bcplanes Which planes are set with the boundary condition.
  /// @param type The boundary condition type.
  /// @param source Optional incident source, applied to every matched face.
  /// Only valid when `type == BoundaryType::INCIDENT`.
  /// @param tol The tolerance for geometric comparisons.
  /// @param albedo Specular albedo in [0, 1] applied to every matched face.
  /// Only valid (when != 1) for `type == BoundaryType::REFLECTIVE`.
  void set_axis_aligned_conditions(const physics::BCPlane& bcplanes,
    const physics::BoundaryType& type,
    std::optional<physics::FixedSource> source = std::nullopt,
    double tol = 1e-8, double albedo = 1.0)
  {
    // Lock class from multiple threads calling
    std::lock_guard<std::mutex> lock(mesh_mutex);

    // State checks
    is_connected_or_error("set_axis_aligned_condition");
    is_not_finalized_or_error("set_axis_aligned_condition");
    if (source.has_value() && type != physics::BoundaryType::INCIDENT) {
      throw utils::runtime_error(*this,
        error_context("set_axis_aligned_condition"),
        "A source was provided but `type` is not BoundaryType::INCIDENT");
    }
    if (!(albedo >= 0.0 && albedo <= 1.0)) {
      throw utils::runtime_error(*this,
        error_context("set_axis_aligned_condition"),
        "The albedo must be in [0, 1], got " + std::to_string(albedo));
    }
    if (albedo != 1.0 && type != physics::BoundaryType::REFLECTIVE) {
      throw utils::runtime_error(*this,
        error_context("set_axis_aligned_condition"),
        "An albedo != 1 was provided but `type` is not "
        "BoundaryType::REFLECTIVE");
    }

    // Global bbox accessor
    auto bbox_acc = bbox_.accessor<double, 2>();
    const auto& active_planes = bcplanes.get_active_planes();

    // Iterate through the blocks and find those that haven't been assigned yet
    for (const auto& bptr : blocks_) {
      for (size_t dim = 0; dim < bptr->get_ndim(); dim++) {
        for (bool is_upper : {false, true}) {
          // Check the current boundary type
          if (bptr->get_boundary_info(dim, is_upper).get_type() ==
              physics::BoundaryType::UNKNOWN) {
            // Check if this boundary is on the BCPlane
            const auto& bbox =
              bptr->get_boundary(dim, is_upper)->get_bbox().to(torch::kFloat64);
            const torch::Tensor bbox_center = bbox.sum(0) / 2.0;

            for (size_t d = 0; d < bbox_center.size(0); d++) {
              const size_t i = d * 2;

              if (i < active_planes.size() && active_planes[i] &&
                  std::abs(bbox_center[d].item<double>() - bbox_acc[0][d]) <
                    tol) {
                if (source.has_value()) {
                  bptr->set_boundary_source(dim, is_upper, *source);
                } else {
                  bptr->set_boundary_type(dim, is_upper, type);
                }
                bptr->set_boundary_albedo(dim, is_upper, albedo);
              } else if (i + 1 < active_planes.size() && active_planes[i + 1] &&
                         std::abs(bbox_center[d].item<double>() -
                                  bbox_acc[1][d]) < tol) {
                if (source.has_value()) {
                  bptr->set_boundary_source(dim, is_upper, *source);
                } else {
                  bptr->set_boundary_type(dim, is_upper, type);
                }
                bptr->set_boundary_albedo(dim, is_upper, albedo);
              }
            }
          }
        }
      }
    }
  }

  /// @return The local connectivity graph (which MeshBlocks talk
  /// to who) using global indices.
  ConnectivityGraph build_connectivity_graph() const
  {
    is_connected_or_error("build_connectivity_graph");
    const auto& options = torch::TensorOptions().dtype(torch::kInt64);
    int64_t num_blocks = blocks_.size();

    // Create connectivity graph
    ConnectivityGraph graph;
    graph.local_gids = torch::empty({num_blocks}, options);
    graph.xadj = torch::zeros({num_blocks + 1}, options);

    // Accessors
    auto local_gids_acc = graph.local_gids.accessor<int64_t, 1>();
    auto xadj_acc = graph.xadj.accessor<int64_t, 1>();

    // First pass over all connections
    for (size_t i = 0; i < num_blocks; i++) {
      const auto& bptr = blocks_[i];
      xadj_acc[i + 1] = xadj_acc[i];

      // Save the global ID and continue partial sum
      local_gids_acc[i] = bptr->get_gid();

      for (const auto& boundary : bptr->get_boundary_info()) {
        if (boundary.get_type() == physics::BoundaryType::INTERNAL) {
          // Get and add connections
          xadj_acc[i + 1] += boundary.get_connections().size();
        }
      }
    }

    // Allocate adjacency vector
    graph.adjncy =
      torch::empty({graph.xadj[num_blocks].item<int64_t>()}, options);
    graph.mpi_ranks = torch::empty({graph.xadj[num_blocks].item<int64_t>()},
      torch::TensorOptions().dtype(torch::kInt32));

    // Accessors
    auto adjncy_acc = graph.adjncy.accessor<int64_t, 1>();
    auto mpi_ranks_acc = graph.mpi_ranks.accessor<int32_t, 1>();

    // Iterate through all the boundaries again to collect the adjacency list
    // and rank to ID mappings
    for (size_t i = 0; i < num_blocks; i++) {
      const auto& bptr = blocks_[i];

      // xadj_acc[i] gives the starting point in adjncy
      int64_t offset = xadj_acc[i];

      for (const auto& boundary : bptr->get_boundary_info()) {
        if (boundary.get_type() == physics::BoundaryType::INTERNAL) {
          for (const auto& connection : boundary.get_connections()) {
            // Add adjacent GID and MPI rank
            adjncy_acc[offset] = connection.gid;
            mpi_ranks_acc[offset] = connection.mpi_rank;
            offset++;
          }
        }
      }
    }

    return graph;
  }

  /// @brief Remove any blocks who's global ID (GID) does not exist in
  /// keep_gids.
  /// @param keep_gids GIDs of the blocks we plan to keep.
  /// @param gid2rank Map from GID to MPI rank destination.
  void cull_blocks(const torch::Tensor& keep_gids,
    const std::unordered_map<int64_t, int>& gid2rank)
  {
    TORCH_CHECK(
      keep_gids.ndimension() == 1 && keep_gids.size(0) <= blocks_.size(),
      "`keep_gids` must be 1-D and not longer than then number of blocks in\n"
      "the mesh");
    // A connection to a block that leaves this rank keeps that block's face
    // (NeighborInfo::neighbor_face), so refinement can rebuild it here
    // (update_connections())
    {
      auto acc = keep_gids.accessor<int64_t, 1>();
      std::unordered_set<int64_t> kept(acc.data(), acc.data() + acc.size(0));
      for (int64_t i = 0; i < keep_gids.size(0); i++) {
        auto& block = blocks_[index_map_.at(acc[i])];
        const auto ndim = block->get_ndim();
        for (size_t dim = 0; dim < ndim; dim++) {
          for (bool is_upper : {false, true}) {
            auto& info = block->get_boundary_info(dim, is_upper);
            for (auto& conn : info.get_connections()) {
              if (kept.count(conn.gid) || conn.neighbor_face)
                continue;
              const auto it = index_map_.find(conn.gid);
              if (it != index_map_.end())
                conn.neighbor_face =
                  blocks_[it->second]->get_boundary(conn.dim, conn.is_upper);
            }
          }
        }
      }
    }

    MeshBlocks new_blocks_;
    GIDtoIdx new_index_map_;
    new_blocks_.reserve(keep_gids.size(0));
    new_index_map_.reserve(keep_gids.size(0));

    // Accessor
    auto keep_gids_acc = keep_gids.accessor<int64_t, 1>();

    for (size_t i = 0; i < keep_gids.size(0); i++) {
      BlockTypeGID gid = keep_gids_acc[i];
      new_blocks_.push_back(std::move(blocks_[index_map_[gid]]));
      new_index_map_[gid] = i;
    }

    // Save the restricted versions
    blocks_ = std::move(new_blocks_);
    index_map_ = std::move(new_index_map_);
    gid2rank_ = gid2rank;

    // Iterate through the blocks and update their boundaries to the correct MPI
    // ranks
    for (auto& block : blocks_) {
      for (auto& binfo : block->get_boundary_info()) {
        if (binfo.get_type() == physics::BoundaryType::INTERNAL) {
          for (auto& connection : binfo.get_connections()) {
            connection.mpi_rank = gid2rank.at(connection.gid);
          }
        }
      }
    }
  }

  // =================================================================
  // Public Getters / Setters
  /// @return The label of the mesh.
  const inline Label& get_label() const noexcept { return label_; }
  /// @return The number of MeshBlocks.
  inline size_t get_num_blocks() const noexcept { return blocks_.size(); }
  /// @return The number of MeshBlocks globally (across all MPI ranks).
  const inline size_t& get_global_num_blocks() const noexcept
  {
    return global_num_blocks_;
  }
  /// @return The vector of blocks.
  const inline MeshBlocks& get_blocks() const noexcept { return blocks_; }
  /// @return GID -> owning rank, for every GID in the whole mesh (identical
  /// on every rank). Trivial (every GID -> this rank) if cull_blocks() was
  /// never called.
  const inline std::unordered_map<int64_t, int>& get_gid2rank() const noexcept
  {
    return gid2rank_;
  }
  /// @return The global bounding box represented as a tensor with the first
  /// index of the first dimension being the minimum point in Euclidean space
  /// and the second being the maximum.
  const inline torch::Tensor& get_bbox() const noexcept { return bbox_; }
  /// @return Get the dimensionality of the blocks in the mesh
  int64_t inline get_ndim() const
  {
    is_connected_or_error("get_ndim");
    return blocks_[0]->get_ndim();
  }

  /// @param label The new label of the mesh.
  void inline set_label(const std::string& label)
  {
    label_ = Label::from_string(label);
  }
};

template<typename BlockType>
inline std::ostream& operator<<(std::ostream& os, const Mesh<BlockType>& mesh)
{
  os << "Mesh<" << BlockType::class_name
     << ">(num_blocks=" << mesh.get_num_blocks() << ")\n";

  for (const auto& bptr : mesh.get_blocks()) {
    os << " -> " << bptr->to_string() << "\n";
  }

  return os;
}

} // namespace ttnte::mesh
