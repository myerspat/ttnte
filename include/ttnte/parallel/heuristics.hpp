#pragma once

#include "ttnte/mesh/mesh.hpp"
#include "ttnte/utils/exception.hpp"
#include <optional>
#include <vector>

namespace ttnte::parallel::heuristics {

template<typename BlockType>
class LoadHeuristic {
protected:
  // =================================================================
  // Protected data
  /// Pointer to the mesh set when finalized.
  const mesh::Mesh<BlockType>* mesh_;

  // State
  bool is_finalized_ = false;

public:
  // =================================================================
  // Public methods
  virtual ~LoadHeuristic() = default;

  /// @brief Computes the weights of the local (specific to this MPI rank)
  /// MeshBlocks for load balancing with ParMETIS.
  virtual torch::Tensor compute_weights() const = 0;

  /// @brief Finalize the heuristic and pass any pointers to needed data
  void finalize(const std::shared_ptr<mesh::Mesh<BlockType>>& mesh_ptr)
  {
    mesh_ = mesh_ptr.get();
    is_finalized_ = true;
  }
};

template<typename BlockType>
class DofHeuristic : public LoadHeuristic<BlockType> {
public:
  // =================================================================
  // Public types
  /// Per GID, per direction, one factor per knot span (as
  /// mesh::Mesh::refine_counts() returns them).
  using Counts = std::vector<std::vector<std::vector<int64_t>>>;

private:
  // =================================================================
  // Private data
  /// Refinement the weights anticipate (Mesh::refine_spans(counts,
  /// degrees), then optionally Mesh::split_elements()), or none.
  std::optional<Counts> counts_;
  std::vector<int64_t> degrees_;
  bool split_elements_ = false;

public:
  // =================================================================
  // Public constructors
  /// @brief Weigh each block by its number of degrees of freedom.
  DofHeuristic() = default;
  /// @brief Weigh each block by the degrees of freedom it will have after
  /// Mesh::refine_spans(counts, degrees) (and Mesh::split_elements() if
  /// `split_elements`), predicted from the coarse block without refining it,
  /// so a coarse mesh is partitioned by the work of its refined blocks
  /// without any rank building the fine mesh.
  /// @param counts Per GID, per direction, one factor per knot span, for
  /// every block of the mesh (Mesh::refine_counts()).
  /// @param degrees Least degree per parametric dimension, or empty.
  /// @param split_elements Whether the refined blocks are split into their
  /// elements (FDG).
  DofHeuristic(Counts counts, std::vector<int64_t> degrees = {},
    bool split_elements = false)
    : counts_(std::move(counts)), degrees_(std::move(degrees)),
      split_elements_(split_elements)
  {}

  // =================================================================
  // Public methods
  /// @brief Computes the weights of the local (specific to this MPI rank)
  /// MeshBlocks for load balancing with ParMETIS: without counts,
  /// BlockType::get_num_dofs() (for a Patch its control point coordinates,
  /// i.e. basis functions times the physical dimension); with counts, the
  /// number of basis functions after the refinement given at construction.
  /// METIS normalizes each weight, so a common factor does not matter.
  torch::Tensor compute_weights() const override
  {
    const std::string ctx =
      "ttnte::parallel::heuristics::DofHeuristic::compute_weights";
    if (!this->is_finalized_) {
      throw utils::runtime_error(ctx, "This heuristic has not been finalized.");
    }
    const auto& blocks = this->mesh_->get_blocks();
    if (counts_.has_value() &&
        counts_->size() != this->mesh_->get_global_num_blocks()) {
      throw utils::runtime_error(
        ctx, "`counts` must have one entry per block of the whole mesh");
    }

    torch::Tensor weights =
      torch::zeros({static_cast<int64_t>(blocks.size())}, torch::kInt64);
    auto w_acc = weights.accessor<int64_t, 1>();
    for (size_t i = 0; i < blocks.size(); ++i) {
      if (!counts_.has_value()) {
        w_acc[i] = blocks[i]->get_num_dofs();
        continue;
      }
      // GIDs exist once the mesh is finalized; before, a GID is the position
      const int64_t gid = this->mesh_->is_finalized() ? blocks[i]->get_gid()
                                                      : static_cast<int64_t>(i);
      w_acc[i] = refined_num_dofs(*blocks[i],
        (*counts_).at(static_cast<size_t>(gid)), degrees_, split_elements_);
    }
    return weights;
  }

  /// @return The number of degrees of freedom of `block` after elevating it
  /// to at least `degrees` and splitting its k-th span along direction d
  /// into counts[d][k] pieces (Mesh::refine_spans()), then into its elements
  /// if `split_elements` (Mesh::split_elements()). Elevation from degree p
  /// to q raises the multiplicity of every distinct knot by q - p (keeping
  /// the continuity), and refinement inserts single knots, so along each
  /// direction the control points number len(knots) + (s + 1)(q - p) +
  /// (e - s) - q - 1, s the spans and e = sum_k counts[d][k] the elements;
  /// split into elements, e (q + 1).
  static int64_t refined_num_dofs(const BlockType& block,
    const std::vector<std::vector<int64_t>>& counts,
    const std::vector<int64_t>& degrees, bool split_elements)
  {
    const std::string ctx =
      "ttnte::parallel::heuristics::DofHeuristic::refined_num_dofs";
    const auto& bases = block.get_basis();
    const auto ndim = static_cast<int64_t>(bases.size());
    if (static_cast<int64_t>(counts.size()) != ndim ||
        !(degrees.empty() || static_cast<int64_t>(degrees.size()) == ndim)) {
      throw utils::runtime_error(ctx,
        "`counts` (and `degrees`, unless empty) must have one entry per "
        "parametric dimension");
    }
    int64_t dofs = 1;
    for (int64_t d = 0; d < ndim; d++) {
      const auto& basis = bases[d];
      const int64_t p = basis.get_degree();
      const int64_t q = degrees.empty() ? p : std::max(degrees[d], p);
      const int64_t s = basis.get_unique_knots().numel() - 1;
      if (static_cast<int64_t>(counts[d].size()) != s) {
        throw utils::runtime_error(ctx, "Expected one factor per knot span");
      }
      int64_t e = 0;
      for (auto f : counts[d]) {
        if (f < 1)
          throw utils::runtime_error(ctx, "Every factor must be at least one");
        e += f;
      }
      const int64_t n = split_elements ? e * (q + 1)
                                       : basis.get_knotvector().numel() +
                                           (s + 1) * (q - p) + (e - s) - q - 1;
      dofs *= n;
    }
    return dofs;
  }
};

} // namespace ttnte::parallel::heuristics
