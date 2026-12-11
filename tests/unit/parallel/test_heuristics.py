"""Load heuristics: DofHeuristic weighs blocks by their degrees of freedom, now or
after a refinement it predicts from the coarse block (Mesh.refine_spans, then
optionally Mesh.split_elements) without refining it."""

import math

import numpy as np
import pytest
import torch
from igakit import cad

from ttnte import mpi_context
from ttnte.cad import Patch
from ttnte.mesh import IGAMesh
from ttnte.parallel import IGADofHeuristic

CPU = torch.device("cpu")


def _num_dofs(patch):
    return math.prod(patch.ctrlptsw.shape[:-1])


def _patches():
    """Rational rings, an interior knot, a repeated interior knot, 1-D and 3-D."""
    ring = cad.ruled(
        cad.circle(radius=1, angle=np.pi / 2), cad.circle(radius=2, angle=np.pi / 2)
    )
    knot = cad.bilinear(
        np.array([[[0, 0, 0], [0, 1, 0]], [[1, 0, 0], [1, 1, 0]]], dtype=float)
    )
    knot.refine(1, [0.3])
    repeated = cad.refine(knot.copy(), factor=1, degree=2)
    repeated.refine(0, [0.6, 0.6])
    line = cad.line((0, 0, 0), (2, 0, 0))
    solid = cad.extrude(cad.refine(ring.copy(), factor=(2, 1), degree=2), 1.0, 2)
    return [
        Patch.from_igakit(n, device=CPU, dtype=torch.float64)
        for n in (ring, knot, repeated, line, solid)
    ]


def _spans(patch, d):
    return len(patch.basis[d].unique_knots) - 1


@pytest.mark.parametrize("degrees", [None, 2, 3])
@pytest.mark.parametrize("split", [False, True])
def test_refined_num_dofs_matches_refinement(degrees, split):
    for patch in _patches():
        ndim = patch.ndim
        # A different factor per span and direction
        counts = [
            [1 + (d + k) % 3 for k in range(_spans(patch, d))] for d in range(ndim)
        ]
        degs = [] if degrees is None else [degrees] * ndim
        refined = patch
        if degs:
            refined = refined.elevate_degree(
                [max(q, patch.get_degree(d)) for d, q in enumerate(degs)]
            )
        refined = refined.refine_spans(counts)
        expected = (
            sum(_num_dofs(e) for e in refined.split_elements())
            if split
            else _num_dofs(refined)
        )
        assert IGADofHeuristic.refined_num_dofs(patch, counts, degs, split) == expected


def test_weights_from_counts():
    """On a connected coarse mesh, the weights are each block's refined dofs, by GID."""
    mesh = IGAMesh(mpi_context)
    for k, (r0, r1) in enumerate([(1.0, 2.0), (2.0, 2.1), (2.1, 3.0)]):
        nrb = cad.ruled(
            cad.circle(radius=r0, angle=np.pi / 2),
            cad.circle(radius=r1, angle=np.pi / 2),
        )
        mesh.add_block(Patch.from_igakit(nrb, device=CPU, dtype=torch.float64))
    mesh.connect()
    mesh.finalize()
    counts = mesh.refine_counts(0.3)

    # Without counts: Patch.get_num_dofs(), which counts control point
    # coordinates (basis functions times the physical dimension)
    plain = IGADofHeuristic()
    plain.finalize(mesh)
    torch.testing.assert_close(
        plain.compute_weights(),
        torch.tensor([math.prod(b.ctrlpts.shape) for b in mesh.blocks]),
    )

    for split in (False, True):
        heuristic = IGADofHeuristic(counts, [2, 2], split_elements=split)
        heuristic.finalize(mesh)
        weights = heuristic.compute_weights()
        fine = IGAMesh(mpi_context)
        for block in mesh.blocks:
            fine.add_block(block.elevate_degree([2, 2]).refine_spans(counts[block.gid]))
        expected = [
            sum(_num_dofs(e) for e in b.split_elements()) if split else _num_dofs(b)
            for b in fine.blocks
        ]
        assert weights.tolist() == expected

    with pytest.raises(RuntimeError, match="one entry per block of the whole mesh"):
        bad = IGADofHeuristic(counts[:-1])
        bad.finalize(mesh)
        bad.compute_weights()
    with pytest.raises(RuntimeError, match="one factor per knot span"):
        IGADofHeuristic.refined_num_dofs(mesh.blocks[0], [[1, 1], [1]], [], False)
