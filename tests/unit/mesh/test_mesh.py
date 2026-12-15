import os
from itertools import product

import pytest
import torch
import numpy as np
from igakit import cad

from ttnte import mpi_context
from ttnte.xs import Material, Server
from ttnte.cad import Patch
from ttnte.mesh import IGAMesh
from ttnte.physics import BoundaryType, BCPlane

test_params = [
    ("cpu", torch.float32),
    ("cpu", torch.float64),
    # ("cuda", torch.float32),
    # ("cuda", torch.float64),
]


def create_xs_server(device, dtype):
    # Source material
    source = Material("source")
    source.total = torch.tensor([1.0], device=device, dtype=dtype)
    source.scatter_gtg = torch.tensor([[[1.0 * 0.9]]], device=device, dtype=dtype)
    source.finalize()

    # Void material
    void = Material("void")
    void.total = torch.tensor([0.0], device=device, dtype=dtype)
    void.scatter_gtg = torch.tensor([[[0.0]]], device=device, dtype=dtype)
    void.finalize()

    # Create server and add materials
    server = Server()
    server.add_material(source)
    server.add_material(void)
    server.finalize()

    return [source.label, void.label], server


def create_coarse_patches(device, dtype):
    # Create quarter circle NURBS surface
    radius = 5  # cm
    pitch = 12  # cm
    c0 = cad.circle(radius=radius, angle=np.pi / 2)
    c1 = c0.slice(0, 0, 0.5)
    c2 = c0.slice(0, 0.5, 1)
    l0 = cad.line(p0=(0, 0), p1=(0, 0))

    # Create water patch
    l1 = cad.line(p0=(pitch / 2, 0), p1=(pitch / 2, pitch / 2))
    l2 = cad.line(p0=(pitch / 2, pitch / 2), p1=(0, pitch / 2))

    # Create igakit volumes
    source = [cad.ruled(l0, c1), cad.ruled(l0, c2)]
    void = [cad.ruled(c1, l1), cad.ruled(c2, l2)]

    # Extrude all surface
    zdelta = 10  # cm
    source = [cad.extrude(s, displ=zdelta, axis=2) for s in source]
    void = [cad.extrude(s, displ=zdelta, axis=2) for s in void]

    # Refine so there is no hanging nodes
    source = [cad.refine(s, 9, 3) for s in source]
    void = [cad.refine(v, 9, 3) for v in void]

    # Convert to ttnte patches
    source = [Patch.from_igakit(s, device=device, dtype=dtype) for s in source]
    void = [Patch.from_igakit(s, device=device, dtype=dtype) for s in void]

    return source, void


@pytest.mark.parametrize("device, dtype", test_params)
def test_mesh(device, dtype):
    # Skip if GPU is requested but not available
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    # Set defaults for PyTorch
    torch.set_default_dtype(dtype)
    torch.autograd.set_grad_enabled(False)
    torch.set_num_threads(int(os.cpu_count() / mpi_context.world_size))

    # Get XS info and patches
    (slabel, vlabel), _ = create_xs_server(device, dtype)
    spatches, vpatches = create_coarse_patches(device, dtype)

    # Set the material type for the patches
    for s, v in zip(spatches, vpatches):
        s.fill = slabel
        v.fill = vlabel

    # Create a mesh and add these to the mesh
    mesh = IGAMesh(0)
    mesh.reserve(4)
    for p in spatches + vpatches:
        mesh.add_block(p)

    # Mark internal interfaces and connect them
    mesh.connect()

    # Expected connections
    expected_connections = {0: [1, 2], 1: [0, 3], 2: [0, 3], 3: [1, 2]}
    expected_unknowns = {0: 3, 1: 3, 2: 4, 3: 4}
    expected_vacuums = {0: 0, 1: 0, 2: 0, 3: 0}
    expected_degeneracies = {0: 1, 1: 1, 2: 0, 3: 0}

    connections = {0: [], 1: [], 2: [], 3: []}
    unknowns = {0: 0, 1: 0, 2: 0, 3: 0}
    vacuums = {0: 0, 1: 0, 2: 0, 3: 0}
    degeneracies = {0: 0, 1: 0, 2: 0, 3: 0}

    for i, patch in enumerate(mesh.blocks):
        for dim, is_upper in product([0, 1, 2], [False, True]):
            boundary = patch.get_boundary_info(dim, is_upper)
            assert boundary.fid == dim * 2 + is_upper

            # Check boundary types
            if boundary.type == BoundaryType.INTERNAL:
                assert len(boundary.connections) == 1
                connections[i] = sorted(connections[i] + [boundary.connections[0].gid])
            elif boundary.type == BoundaryType.UNKNOWN:
                unknowns[i] += 1
            elif boundary.type == BoundaryType.VACUUM:
                vacuums[i] += 1
            elif boundary.type == BoundaryType.DEGENERATE:
                degeneracies[i] += 1
            else:
                raise RuntimeError("Unexpected boundary type found")

    assert expected_connections == connections
    assert expected_unknowns == unknowns
    assert expected_vacuums == vacuums
    assert expected_degeneracies == degeneracies

    # Set reflective boundary conditions
    mesh.set_axis_aligned_conditions(
        BCPlane(z_min=True, z_max=True), BoundaryType.REFLECTIVE, tol=1e-5
    )

    expected_reflectives = {0: 2, 1: 2, 2: 2, 3: 2}
    expected_unknowns = {0: 1, 1: 1, 2: 2, 3: 2}
    expected_degeneracies = {0: 1, 1: 1, 2: 0, 3: 0}

    connections = {0: [], 1: [], 2: [], 3: []}
    reflectives = {0: 0, 1: 0, 2: 0, 3: 0}
    unknowns = {0: 0, 1: 0, 2: 0, 3: 0}
    vacuums = {0: 0, 1: 0, 2: 0, 3: 0}
    degeneracies = {0: 0, 1: 0, 2: 0, 3: 0}
    for i, patch in enumerate(mesh.blocks):
        for dim, is_upper in product([0, 1, 2], [False, True]):
            boundary = patch.get_boundary_info(dim, is_upper)

            # Check boundary types
            if boundary.type == BoundaryType.INTERNAL:
                assert len(boundary.connections) == 1
                connections[i] = sorted(connections[i] + [boundary.connections[0].gid])
            elif boundary.type == BoundaryType.UNKNOWN:
                unknowns[i] += 1
            elif boundary.type == BoundaryType.VACUUM:
                vacuums[i] += 1
            elif boundary.type == BoundaryType.REFLECTIVE:
                reflectives[i] += 1
            elif boundary.type == BoundaryType.DEGENERATE:
                degeneracies[i] += 1
            else:
                raise RuntimeError("Unexpected boundary type found")

    assert expected_connections == connections
    assert expected_unknowns == unknowns
    assert expected_vacuums == vacuums
    assert expected_reflectives == reflectives
    assert expected_degeneracies == degeneracies

    # Finalize the mesh and check
    mesh.finalize()

    expected_unknowns = {0: 0, 1: 0, 2: 0, 3: 0}
    expected_vacuums = {0: 1, 1: 1, 2: 2, 3: 2}
    expected_degeneracies = {0: 1, 1: 1, 2: 0, 3: 0}

    connections = {0: [], 1: [], 2: [], 3: []}
    reflectives = {0: 0, 1: 0, 2: 0, 3: 0}
    unknowns = {0: 0, 1: 0, 2: 0, 3: 0}
    vacuums = {0: 0, 1: 0, 2: 0, 3: 0}
    degeneracies = {0: 0, 1: 0, 2: 0, 3: 0}
    for i, patch in enumerate(mesh.blocks):
        for dim, is_upper in product([0, 1, 2], [False, True]):
            boundary = patch.get_boundary_info(dim, is_upper)

            # Check boundary types
            if boundary.type == BoundaryType.INTERNAL:
                assert len(boundary.connections) == 1
                connections[i] = sorted(connections[i] + [boundary.connections[0].gid])
            elif boundary.type == BoundaryType.UNKNOWN:
                unknowns[i] += 1
            elif boundary.type == BoundaryType.VACUUM:
                vacuums[i] += 1
            elif boundary.type == BoundaryType.REFLECTIVE:
                reflectives[i] += 1
            elif boundary.type == BoundaryType.DEGENERATE:
                degeneracies[i] += 1
            else:
                raise RuntimeError("Unexpected boundary type found")

    assert expected_connections == connections
    assert expected_unknowns == unknowns
    assert expected_vacuums == vacuums
    assert expected_reflectives == reflectives
    assert expected_degeneracies == degeneracies

    # Check the connectivity graph
    conn_graph = mesh.build_connectivity_graph()
    torch.testing.assert_close(
        conn_graph.local_gids,
        torch.tensor([0, 1, 2, 3], dtype=torch.int64, device="cpu"),
    )
    torch.testing.assert_close(
        conn_graph.xadj,
        torch.tensor([0, 2, 4, 6, 8], dtype=torch.int64, device="cpu"),
    )
    torch.testing.assert_close(
        conn_graph.adjncy,
        torch.tensor([1, 2, 0, 3, 3, 0, 2, 1], dtype=torch.int64, device="cpu"),
    )
    torch.testing.assert_close(
        conn_graph.mpi_ranks,
        torch.tensor([0, 0, 0, 0, 0, 0, 0, 0], dtype=torch.int32, device="cpu"),
    )


# =============================================================================
# Mesh-level refinement (IGAMesh.refine, IGAMesh.refine_to_size)


def _two_rings(device, dtype):
    """Unrefined quarter annuli r in [1, 2] and [2, 3] (angle, radius)."""
    from ttnte.physics import FixedSource

    surfaces = [
        cad.ruled(
            cad.circle(radius=r0, angle=np.pi / 2),
            cad.circle(radius=r1, angle=np.pi / 2),
        )
        for r0, r1 in [(1.0, 2.0), (2.0, 3.0)]
    ]
    patches = []
    for k, nrb in enumerate(surfaces):
        patch = Patch.from_igakit(nrb, device=device, dtype=dtype)
        patch.fill_id = 100 + k
        patches.append(patch)
    strength = torch.tensor([1.0], dtype=dtype)
    patches[0].source = FixedSource(isotropic_strength=strength)
    # Boundary conditions set before refinement: reflective with an albedo on
    # the inner ring's first angular face, an incident flux on the outer ring's
    # outer face
    patches[0].set_boundary_type(0, False, BoundaryType.REFLECTIVE)
    patches[0].set_boundary_albedo(0, False, 0.5)
    patches[1].set_boundary_source(1, True, FixedSource(isotropic_strength=strength))
    return surfaces, patches, strength


def _assert_same_geometry(a, b):
    assert a.ndim == b.ndim
    for d in range(a.ndim):
        assert a.basis[d].degree == b.basis[d].degree
        torch.testing.assert_close(a.basis[d].knotvector, b.basis[d].knotvector)
    torch.testing.assert_close(a.ctrlptsw, b.ctrlptsw)


@pytest.mark.parametrize("device, dtype", test_params)
@pytest.mark.parametrize("method", ["refine", "refine_to_size"])
def test_mesh_refine_blocks(device, dtype, method):
    """Every block becomes its own Patch refinement, in order, keeping fill, source and
    boundary conditions; the faces connect as non-conforming when the neighbors' spans
    differ."""
    surfaces, patches, strength = _two_rings(device, dtype)
    mesh = IGAMesh(mpi_context)
    for patch in patches:
        mesh.add_block(patch)
    if method == "refine":
        mesh.refine([3, 2], [2, 2])
        expected = [p.elevate_degree([2, 2]).refine([3, 2]) for p in patches]
    else:
        mesh.refine_to_size(0.9, [2, 2])  # angular 4 (inner) and 6 (outer)
        expected = [p.refine_to_size(0.9, [2, 2]) for p in patches]

    blocks = mesh.blocks
    assert len(blocks) == 2
    for block, patch, ref in zip(blocks, patches, expected):
        _assert_same_geometry(block, ref)
        assert block.fill_id == patch.fill_id
        assert block.label == patch.label
    torch.testing.assert_close(blocks[0].source.isotropic_strength, strength)
    assert blocks[0].get_boundary_info(0, False).type == BoundaryType.REFLECTIVE
    assert blocks[0].get_boundary_albedo(0, False) == 0.5
    info = blocks[1].get_boundary_info(1, True)
    assert info.type == BoundaryType.INCIDENT

    # connect()'s default tolerance (1e-8) is below float32 round-off, which
    # non-conforming faces (matched by sampling, not control points) need
    mesh.connect(tol=1e-5 if dtype == torch.float32 else 1e-8)
    conns = [
        c
        for b in mesh.blocks
        for d in range(2)
        for up in (False, True)
        for c in b.get_boundary_info(d, up).connections
    ]
    assert len(conns) == 2
    assert all(c.conforming == (method == "refine") for c in conns)

    # Refinement is allowed at any stage: after connect() it re-matches the
    # connections (test_mesh_refine_connected_matches_fresh_connect), after
    # finalize() the blocks keep their GIDs
    mesh.finalize()
    mesh.refine([2, 1])
    assert [b.gid for b in mesh.blocks] == [0, 1]


@pytest.mark.parametrize("device, dtype", test_params)
def test_mesh_refine_checks(device, dtype):
    """Wrong-length degrees and a projected incident source throw."""
    from ttnte.physics import FixedSource

    _, patches, _ = _two_rings(device, dtype)
    mesh = IGAMesh(mpi_context)
    for patch in patches:
        mesh.add_block(patch)
    with pytest.raises(RuntimeError, match="one entry per parametric dimension"):
        mesh.refine([2, 2], [2])

    patches[0].set_boundary_source(
        0, True, FixedSource(projected_isotropic_source=torch.ones(3, 1, dtype=dtype))
    )
    with pytest.raises(RuntimeError, match="projected incident source"):
        mesh.refine_to_size(0.5)


# =============================================================================
# Conforming refinement counts (IGAMesh.refine_counts)
def _connections(mesh):
    return [
        c
        for b in mesh.blocks
        for d in range(b.ndim)
        for up in (False, True)
        for c in b.get_boundary_info(d, up).connections
    ]


def _connect_tol(dtype):
    # connect()'s default tolerance (1e-8) is below float32 round-off
    return 1e-5 if dtype == torch.float32 else 1e-8


def _fuel_gap_clad(device, dtype):
    """Fuel, a thin gap and cladding (r in [0.2, 0.4096], [0.4096, 0.418], [0.418,
    0.475]), each in two angular sections: at h = 0.325 the fuel's outer arc
    (0.3217) takes one piece, the gap's (0.3283) two."""
    radii = [0.2, 0.4096, 0.418, 0.475]
    sections = [(0.0, np.pi / 4), (np.pi / 4, np.pi / 2)]
    patches = []
    for a0, a1 in sections:
        for r0, r1 in zip(radii[:-1], radii[1:]):
            nrb = cad.ruled(
                cad.circle(radius=r0, angle=(a0, a1)),
                cad.circle(radius=r1, angle=(a0, a1)),
            )
            patches.append(Patch.from_igakit(nrb, device=device, dtype=dtype))
    return patches


def _trapezoids(device, dtype):
    """Two trapezoids sharing x = 1, y in [0, 1], with a knot at y = 0.3 on both.

    A: (u, v) along (x, y); its far edge (x = 0) is twice as long. B: (s, t) along
    (-y, x), so the shared face is permuted and flipped; its far edge (x = 2) is
    shorter. At h = 0.25 A's spans along y want (3, 6) pieces, B's (from y = 1)
    (3, 2).
    """
    a = cad.bilinear(
        np.array([[[0, -0.5, 0], [0, 1.5, 0]], [[1, 0, 0], [1, 1, 0]]], dtype=float)
    )
    a.refine(1, [0.3])
    b = cad.bilinear(
        np.array([[[1, 1, 0], [2, 0.8, 0]], [[1, 0, 0], [2, 0.2, 0]]], dtype=float)
    )
    b.refine(0, [0.7])
    return [Patch.from_igakit(n, device=device, dtype=dtype) for n in (a, b)]


def _lines(device, dtype):
    """Three 1-D blocks on x in [0, 1], [1, 1.5], [1.5, 4] (their faces are points)."""
    return [
        Patch.from_igakit(cad.line((a, 0, 0), (b, 0, 0)), device=device, dtype=dtype)
        for a, b in [(0, 1), (1, 1.5), (1.5, 4)]
    ]


def _refine_and_connect(patches, factors, dtype):
    """A fresh mesh of the patches refined by refine_spans(factors[i]), connected."""
    mesh = IGAMesh(mpi_context)
    for patch, f in zip(patches, factors):
        mesh.add_block(patch.refine_spans(f))
    mesh.connect(tol=_connect_tol(dtype))
    return mesh


@pytest.mark.parametrize("device, dtype", test_params)
@pytest.mark.parametrize(
    "case, h, expected",
    [
        # Angular counts from the gap/cladding arcs (2) for every ring; radial 1
        ("fuel_gap_clad", 0.325, [[[2], [1]]] * 6),
        # B's spans along s run from y = 1: tied to A's in reverse, through the
        # permutation (A's v is B's s); along x the slanted edges (1.118 and
        # 1.020) take 5 pieces each
        ("trapezoids", 0.25, [[[5], [3, 6]], [[6, 3], [5]]]),
    ],
)
def test_mesh_refine_counts_keep_faces_conforming(device, dtype, case, h, expected):
    """Each patch refined to its own size_factors() leaves non-conforming faces;
    refine_counts() ties the spans across the coarse conforming faces (through their
    flips and permutations), so the refined mesh stays conforming."""
    make = {"fuel_gap_clad": _fuel_gap_clad, "trapezoids": _trapezoids}[case]
    patches = make(device, dtype)

    own = _refine_and_connect(patches, [p.size_factors(h) for p in patches], dtype)
    assert any(not c.conforming for c in _connections(own))

    coarse = IGAMesh(mpi_context)
    for patch in make(device, dtype):
        coarse.add_block(patch)
    coarse.connect(tol=_connect_tol(dtype))
    assert all(c.conforming for c in _connections(coarse))
    counts = coarse.refine_counts(h)
    assert counts == expected

    # Never fewer pieces than a patch's own size rule
    for patch, c in zip(patches, counts):
        for own_d, c_d in zip(patch.size_factors(h), c):
            assert all(x >= y for x, y in zip(c_d, own_d))

    fine = _refine_and_connect(patches, counts, dtype)
    conns = _connections(fine)
    assert len(conns) == len(_connections(coarse))
    assert all(c.conforming for c in conns)


@pytest.mark.parametrize("device, dtype", test_params)
def test_mesh_refine_counts_isolated_and_checks(device, dtype):
    """Unconnected patches keep their own size_factors(); refine_counts() needs a
    connected, unfinalized mesh."""
    _, patches, _ = _two_rings(device, dtype)
    mesh = IGAMesh(mpi_context)
    mesh.add_block(patches[0])
    with pytest.raises(RuntimeError, match="must be connected"):
        mesh.refine_counts(0.9)
    mesh.connect()
    assert mesh.refine_counts(0.9) == [patches[0].size_factors(0.9)]
    with pytest.raises(RuntimeError, match="must be positive"):
        mesh.refine_counts(0.0)
    # Finalized, with every block here, the counts are per GID
    mesh.finalize()
    assert mesh.refine_counts(0.9) == [patches[0].size_factors(0.9)]


def _nonconforming_rings(device, dtype):
    """The two rings already non-conforming: 2 and 3 angular spans."""
    _, patches, _ = _two_rings(device, dtype)
    return [patches[0].refine([2, 1]), patches[1].refine([3, 1])]


def _plain_two_rings(device, dtype):
    """The two rings without _two_rings()'s face conditions (Patch refinement, which the
    fresh mesh is built with, does not carry face conditions)."""
    surfaces, _, _ = _two_rings(device, dtype)
    return [Patch.from_igakit(nrb, device=device, dtype=dtype) for nrb in surfaces]


def _faces(mesh):
    """Every face's type, albedo and connections, comparable across meshes."""
    out = []
    for b in mesh.blocks:
        for d in range(b.ndim):
            for up in (False, True):
                info = b.get_boundary_info(d, up)
                conns = [
                    (c.gid, c.fid, c.dim, c.is_upper, c.conforming, repr(c.mapping))
                    for c in info.connections
                ]
                out.append((info.type, b.get_boundary_albedo(d, up), conns))
    return out


@pytest.mark.parametrize("device, dtype", test_params)
@pytest.mark.parametrize(
    "case", ["fuel_gap_clad", "trapezoids", "two_rings", "nonconforming_rings"]
)
@pytest.mark.parametrize("method", ["refine_to_size", "refine_spans", "refine"])
def test_mesh_refine_connected_matches_fresh_connect(device, dtype, case, method):
    """Refining a connected mesh gives the mesh that connecting the same refined
    blocks gives: same blocks, connections (conforming or not, mappings, the
    neighbor's face) and boundary conditions set after connect()."""
    make = {
        "fuel_gap_clad": _fuel_gap_clad,
        "trapezoids": _trapezoids,
        "two_rings": _plain_two_rings,
        "nonconforming_rings": _nonconforming_rings,
    }[case]
    h, degrees, tol = 0.3, [2, 2], _connect_tol(dtype)

    def coarse_mesh():
        mesh = IGAMesh(mpi_context)
        for patch in make(device, dtype):
            mesh.add_block(patch)
        mesh.connect(tol=tol)
        # A boundary condition set on the coarse mesh, after connect()
        mesh.blocks[0].set_boundary_type(0, False, BoundaryType.REFLECTIVE)
        mesh.blocks[0].set_boundary_albedo(0, False, 0.5)
        return mesh

    # Refined in place
    mesh = coarse_mesh()
    counts = mesh.refine_counts(h)
    if method == "refine_to_size":
        mesh.refine_to_size(h, degrees)
    elif method == "refine_spans":
        mesh.refine_spans(counts, degrees)
    else:
        mesh.refine([3, 2], degrees)
        counts = [[[3] * len(c[0]), [2] * len(c[1])] for c in counts]

    # The same blocks connected afresh
    fresh = IGAMesh(mpi_context)
    for block in coarse_mesh().blocks:
        fresh.add_block(
            block.elevate_degree(
                [max(p, block.get_degree(d)) for d, p in enumerate(degrees)]
            ).refine_spans(counts[len(fresh.blocks)])
        )
    fresh.connect(tol=tol)
    fresh.blocks[0].set_boundary_type(0, False, BoundaryType.REFLECTIVE)
    fresh.blocks[0].set_boundary_albedo(0, False, 0.5)

    assert len(mesh.blocks) == len(fresh.blocks)
    for a, b in zip(mesh.blocks, fresh.blocks):
        _assert_same_geometry(a, b)
    assert _faces(mesh) == _faces(fresh)
    for a, b in zip(mesh.blocks, fresh.blocks):
        for d in range(a.ndim):
            for up in (False, True):
                ca = a.get_boundary_info(d, up).connections
                cb = b.get_boundary_info(d, up).connections
                for x, y in zip(ca, cb):
                    assert (x.neighbor_face is None) == x.conforming
                    if not x.conforming:
                        _assert_same_geometry(x.neighbor_face, y.neighbor_face)

    if method == "refine_to_size" and case != "nonconforming_rings":
        assert all(c.conforming for c in _connections(mesh))
    mesh.finalize()


@pytest.mark.parametrize("device, dtype", test_params)
def test_mesh_refine_spans_checks(device, dtype):
    """Counts needs one entry per block, and per span."""
    mesh = IGAMesh(mpi_context)
    for patch in _plain_two_rings(device, dtype):
        mesh.add_block(patch)
    mesh.connect()
    with pytest.raises(RuntimeError, match="one entry per block of the whole mesh"):
        mesh.refine_spans([[[1], [1]]])
    with pytest.raises(RuntimeError, match="one factor per knot span"):
        mesh.refine_spans([[[1, 1], [1]]] * 2)


# =============================================================================
# Refinement after distribution (cull_blocks, as TransportDriver.distribute)
def _connect_finalize(patches, dtype):
    mesh = IGAMesh(mpi_context)
    for patch in patches:
        mesh.add_block(patch)
    mesh.connect(tol=_connect_tol(dtype))
    mesh.blocks[0].set_boundary_type(0, False, BoundaryType.REFLECTIVE)
    mesh.finalize()
    return mesh


@pytest.mark.parametrize("device, dtype", test_params)
@pytest.mark.parametrize(
    "case", ["fuel_gap_clad", "trapezoids", "nonconforming_rings", "lines"]
)
@pytest.mark.parametrize("keep_every", [2, 3])
def test_mesh_refine_after_cull_matches_full(device, dtype, case, keep_every):
    """A rank's part of a coarse mesh refined after culling (counts taken before)
    equals that part of the whole mesh refined: blocks, GIDs, faces and every
    connection, including those to blocks on other ranks, whose faces are rebuilt
    from the coarse ones cull_blocks() keeps."""
    make = {
        "fuel_gap_clad": _fuel_gap_clad,
        "trapezoids": _trapezoids,
        "nonconforming_rings": _nonconforming_rings,
        "lines": _lines,
    }[case]
    h = 0.3
    degrees = [2] * make(device, dtype)[0].ndim

    full = _connect_finalize(make(device, dtype), dtype)
    counts = full.refine_counts(h)
    full.refine_spans(counts, degrees)

    # This rank (0) keeps every keep_every-th block; the rest go to rank 1
    part = _connect_finalize(make(device, dtype), dtype)
    assert part.refine_counts(h) == counts
    num = len(part.blocks)
    gid2rank = {g: 0 if g % keep_every == 0 else 1 for g in range(num)}
    keep = [g for g in range(num) if gid2rank[g] == 0]
    part.cull_blocks(torch.tensor(keep, dtype=torch.int64), gid2rank)
    remote = [
        c
        for b in part.blocks
        for d in range(b.ndim)
        for up in (False, True)
        for c in b.get_boundary_info(d, up).connections
        if c.mpi_rank == 1
    ]
    assert remote and all(c.neighbor_face is not None for c in remote)
    with pytest.raises(RuntimeError, match="before distributing"):
        part.refine_counts(h)
    part.refine_spans(counts, degrees)

    assert [b.gid for b in part.blocks] == keep
    for block in part.blocks:
        ref = full.blocks[block.gid]
        _assert_same_geometry(block, ref)
        for d in range(block.ndim):
            for up in (False, True):
                info, ref_info = (
                    block.get_boundary_info(d, up),
                    ref.get_boundary_info(d, up),
                )
                assert info.type == ref_info.type
                ca, cb = info.connections, ref_info.connections
                assert len(ca) == len(cb)
                for x, y in zip(ca, cb):
                    assert (x.gid, x.fid, x.dim, x.is_upper) == (
                        y.gid,
                        y.fid,
                        y.dim,
                        y.is_upper,
                    )
                    assert x.mpi_rank == gid2rank[x.gid]
                    assert x.conforming == y.conforming
                    assert repr(x.mapping) == repr(y.mapping)
                    if x.mpi_rank == 1:
                        # The remote face rebuilt here is the refined block's face
                        face = full.blocks[x.gid].get_boundary(x.dim, x.is_upper)
                        _assert_same_geometry(x.neighbor_face, face)
                    elif not x.conforming:
                        _assert_same_geometry(x.neighbor_face, y.neighbor_face)


# =============================================================================
# Element splitting of a mesh (IGAMesh.split_elements)
def _split_reference(blocks, dtype, finalize):
    """A fresh mesh of every block's elements (Patch.split_elements), connected, with
    the reflective face of block 0 set on its elements."""
    mesh = IGAMesh(mpi_context)
    shape0 = [blocks[0].get_numel(d) for d in range(blocks[0].ndim)]
    for block in blocks:
        for element in block.split_elements():
            mesh.add_block(element)
    mesh.connect(tol=_connect_tol(dtype))
    for e in range(int(np.prod(shape0[1:]))):  # block 0's elements at u = 0
        mesh.blocks[e].set_boundary_type(0, False, BoundaryType.REFLECTIVE)
        mesh.blocks[e].set_boundary_albedo(0, False, 0.5)
    if finalize:
        mesh.finalize()
    return mesh


@pytest.mark.parametrize("device, dtype", test_params)
@pytest.mark.parametrize("case", ["fuel_gap_clad", "trapezoids", "two_rings"])
@pytest.mark.parametrize("finalize", [False, True])
def test_mesh_split_elements_matches_fresh_connect(device, dtype, case, finalize):
    """Splitting a connected, conformingly refined mesh into its elements gives the mesh
    that connecting every block's elements gives: same elements in order (and GIDs),
    connections, mappings and boundary conditions set on the coarse mesh."""
    make = {
        "fuel_gap_clad": _fuel_gap_clad,
        "trapezoids": _trapezoids,
        "two_rings": _plain_two_rings,
    }[case]
    h, degrees = 0.3, [2, 2]

    mesh = IGAMesh(mpi_context)
    for patch in make(device, dtype):
        mesh.add_block(patch)
    mesh.connect(tol=_connect_tol(dtype))
    mesh.blocks[0].set_boundary_type(0, False, BoundaryType.REFLECTIVE)
    mesh.blocks[0].set_boundary_albedo(0, False, 0.5)
    mesh.refine_spans(mesh.refine_counts(h), degrees)
    refined = list(mesh.blocks)
    if finalize:
        mesh.finalize()
    mesh.split_elements()

    fresh = _split_reference(refined, dtype, finalize)
    assert len(mesh.blocks) == len(fresh.blocks)
    assert mesh.global_num_blocks == len(fresh.blocks)
    for a, b in zip(mesh.blocks, fresh.blocks):
        _assert_same_geometry(a, b)
        assert a.fill_id == b.fill_id
    assert _faces(mesh) == _faces(fresh)
    assert all(c.conforming and c.neighbor_face is None for c in _connections(mesh))
    if finalize:
        assert [b.gid for b in mesh.blocks] == list(range(len(fresh.blocks)))
        assert mesh.gid2rank == fresh.gid2rank
    else:
        mesh.finalize()


@pytest.mark.parametrize("device, dtype", test_params)
def test_mesh_split_elements_unconnected_and_checks(device, dtype):
    """Before connect() the blocks are just replaced by their elements (connect() joins
    them); a non-conforming connection throws."""
    patches = _fuel_gap_clad(device, dtype)
    mesh = IGAMesh(mpi_context)
    for patch in patches:
        mesh.add_block(patch.refine([2, 3]))
    mesh.split_elements()
    expected = [e for p in patches for e in p.refine([2, 3]).split_elements()]
    assert len(mesh.blocks) == len(expected) == 6 * 6
    for a, b in zip(mesh.blocks, expected):
        _assert_same_geometry(a, b)
    mesh.connect(tol=_connect_tol(dtype))

    mesh = IGAMesh(mpi_context)
    for patch in _nonconforming_rings(device, dtype):
        mesh.add_block(patch)
    mesh.connect(tol=_connect_tol(dtype))
    with pytest.raises(RuntimeError, match="must be conforming"):
        mesh.split_elements()


@pytest.mark.parametrize("device, dtype", test_params)
@pytest.mark.parametrize("case", ["fuel_gap_clad", "trapezoids", "lines"])
@pytest.mark.parametrize("keep_every", [2, 3])
def test_mesh_split_after_cull_matches_full(device, dtype, case, keep_every):
    """A rank's part of a coarse mesh refined and split after culling equals that
    part of the whole mesh refined and split: elements, GIDs (numbered over the whole
    mesh), gid2rank, faces and every connection, including the faces of the elements
    on other ranks, split here from the refined faces of their blocks."""
    make = {
        "fuel_gap_clad": _fuel_gap_clad,
        "trapezoids": _trapezoids,
        "lines": _lines,
    }[case]
    h = 0.3
    degrees = [2] * make(device, dtype)[0].ndim

    full = _connect_finalize(make(device, dtype), dtype)
    counts = full.refine_counts(h)
    full.refine_spans(counts, degrees)
    full.split_elements()

    part = _connect_finalize(make(device, dtype), dtype)
    num = len(part.blocks)
    gid2rank = {g: 0 if g % keep_every == 0 else 1 for g in range(num)}
    keep = [g for g in range(num) if gid2rank[g] == 0]
    part.cull_blocks(torch.tensor(keep, dtype=torch.int64), gid2rank)
    part.refine_spans(counts, degrees)
    part.split_elements()

    # Every element's owner is its block's
    sizes = [int(np.prod([sum(c) for c in cs])) for cs in counts]
    offsets = np.concatenate([[0], np.cumsum(sizes)])
    owner = {
        e: gid2rank[g] for g in range(num) for e in range(offsets[g], offsets[g + 1])
    }
    assert part.gid2rank == owner
    assert part.global_num_blocks == len(full.blocks)
    assert [b.gid for b in part.blocks] == [e for e in owner if owner[e] == 0]

    remote = 0
    for block in part.blocks:
        ref = full.blocks[block.gid]
        _assert_same_geometry(block, ref)
        for d in range(block.ndim):
            for up in (False, True):
                info, ref_info = (
                    block.get_boundary_info(d, up),
                    ref.get_boundary_info(d, up),
                )
                assert info.type == ref_info.type
                assert block.get_boundary_albedo(d, up) == ref.get_boundary_albedo(
                    d, up
                )
                ca, cb = info.connections, ref_info.connections
                assert len(ca) == len(cb)
                for x, y in zip(ca, cb):
                    assert (x.gid, x.fid, x.dim, x.is_upper, x.conforming) == (
                        y.gid,
                        y.fid,
                        y.dim,
                        y.is_upper,
                        y.conforming,
                    )
                    assert repr(x.mapping) == repr(y.mapping)
                    assert x.mpi_rank == owner[x.gid]
                    if x.mpi_rank == 1:
                        remote += 1
                        face = full.blocks[x.gid].get_boundary(x.dim, x.is_upper)
                        _assert_same_geometry(x.neighbor_face, face)
                    else:
                        assert x.neighbor_face is None
    assert remote > 0


# =============================================================================
# Global bounding box (set_axis_aligned_conditions)
@pytest.mark.parametrize("device, dtype", test_params)
def test_mesh_bbox_from_geometry_not_control_points(device, dtype):
    """A pin cell (disk, two rings, moderator out to the square): the clad arcs' middle
    control points (0.475 sqrt(2) = 0.672) lie beyond the cell's sides (0.63), so a
    bounding box from control points misses every side.

    The mesh's box comes from the geometry, so the four sides get the reflective
    condition.
    """
    from ttnte.cad import surfaces

    half = 0.63

    def ring(arc, radius):
        r = np.linalg.norm(np.asarray(arc.points)[0, :2])
        return cad.ruled(arc, arc.copy().scale(radius / r))

    def to_square(arc):
        p = np.asarray(arc.points)
        side = lambda q: q * half / np.abs(q[:2]).max()
        return cad.ruled(arc, cad.line(side(p[0]), side(p[-1])))

    disk = surfaces.circle(0.4096)
    arcs = [disk.boundary(d, s) for d in (0, 1) for s in (0, 1)]
    gap = [ring(a, 0.418) for a in arcs]
    clad = [ring(g.boundary(1, 1), 0.475) for g in gap]
    moderator = [to_square(c.boundary(1, 1)) for c in clad]

    mesh = IGAMesh(mpi_context)
    for srf in [disk] + gap + clad + moderator:
        mesh.add_block(Patch.from_igakit(srf, device=device, dtype=dtype))
    mesh.connect(tol=_connect_tol(dtype))
    # The control points do reach beyond the cell
    assert max(float(b.ctrlpts.abs().max()) for b in mesh.blocks) > 0.67
    torch.testing.assert_close(
        mesh.bbox,
        torch.tensor([[-half, -half], [half, half]], dtype=torch.float64),
        atol=1e-6,
        rtol=0,
    )

    mesh.set_axis_aligned_conditions(
        BCPlane(x_min=True, y_min=True, x_max=True, y_max=True),
        BoundaryType.REFLECTIVE,
        tol=1e-6,
    )
    reflective = [
        (i, d, up)
        for i, b in enumerate(mesh.blocks)
        for d in range(2)
        for up in (False, True)
        if b.get_boundary_info(d, up).type == BoundaryType.REFLECTIVE
    ]
    # Exactly the moderator patches' outer faces (the last four blocks, v = 1)
    assert reflective == [(i, 1, True) for i in range(9, 13)]
