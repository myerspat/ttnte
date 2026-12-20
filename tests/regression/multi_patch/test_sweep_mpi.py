"""Multi-rank sweeps reproduce the single-rank sweeper.

Every rank also solves the whole problem alone (``serial=True``, on
MPI_COMM_SELF) as the reference, then the distributed scalar flux is gathered
by GID and compared.

Run with ``mpirun -n {2,3,4} pytest --with-mpi
tests/regression/multi_patch/test_sweep_mpi.py``.
"""

import mpi4py.MPI
import pytest
import torch
from igakit import cad

from ttnte import mpi_context
from ttnte.cad import Patch
from ttnte.mesh import IGAMesh
from ttnte.physics import BCPlane, BoundaryType
from ttnte.sweep import (
    GroupIteration,
    IGASweepDriver2D,
    InnerSolver,
    LocalSolverType,
    SweepConfig,
)
from ttnte.xs.benchmarks import kaist

from .test_sweep import _qset, _quarter_circle, _xs

CPU = torch.device("cpu")
COMM = mpi4py.MPI.COMM_WORLD


def _lattice(fills, factor, split=False):
    """Quarter circle of fuel surrounded by water (no fixed source), for
    k-eigenvalue runs: reflective on x = 0 and y = 0, vacuum outside."""
    c0 = cad.circle(radius=5, angle=torch.pi / 2)
    c1, c2 = c0.slice(0, 0, 0.5), c0.slice(0, 0.5, 1)
    l0 = cad.line(p0=(0, 0), p1=(0, 0))
    l1 = cad.line(p0=(6, 0), p1=(6, 6))
    l2 = cad.line(p0=(6, 6), p1=(0, 6))
    surfaces = [
        cad.ruled(l0, c1),
        cad.ruled(l0, c2),
        cad.ruled(c1, l1),
        cad.ruled(c2, l2),
    ]
    mesh = IGAMesh(mpi_context)
    for k, surface in enumerate(surfaces):
        patch = Patch.from_igakit(
            cad.refine(surface, factor, 2),
            device=CPU,
            dtype=torch.float64,
            fill=fills[2] if k < 2 else fills[8],
        )
        for block in patch.split_elements() if split else [patch]:
            mesh.add_block(block)
    mesh.connect()
    mesh.set_axis_aligned_conditions(
        BCPlane(x_min=True, y_min=True), BoundaryType.REFLECTIVE, tol=1e-6
    )
    mesh.finalize()
    return mesh


def _solve(mesh, xs, qset, serial, eigen=False, partition=None, **kw):
    """Solve and return ({gid: scalar flux} of this rank's patches, k, driver)."""
    sweeper = IGASweepDriver2D(mesh, xs, mpi_context, serial=serial)
    if partition is not None:
        sweeper.set_partition(partition)
    sweeper.setup(qset, SweepConfig(tol=1e-11, max_iter=5000, verbose=False, **kw))
    if eigen:
        sweeper.solve_eigenvalue(1e-12)
    else:
        sweeper.solve_fixed_source()
    assert sweeper.converged
    gids = [b.gid for b in sweeper.mesh.blocks]
    phi = {g: sweeper.get_scalar_flux(g).clone() for g in gids}
    return phi, sweeper.k_eff, sweeper


def _gather(phi):
    merged = {}
    for part in COMM.allgather({g: p.numpy() for g, p in phi.items()}):
        assert not set(part) & set(merged), "a GID is owned by two ranks"
        merged.update(part)
    return {g: torch.from_numpy(p) for g, p in merged.items()}


def _rel_diff(a, b):
    assert set(a) == set(b)
    num = sum(((a[g] - b[g]) ** 2).sum().item() for g in b)
    return (num / sum((b[g] ** 2).sum().item() for g in b)) ** 0.5


def _round_robin(mesh):
    """GID -> rank cycling over the ranks: maximal cross-rank interfaces."""
    return {b.gid: b.gid % COMM.size for b in mesh.blocks}


@pytest.mark.mpi(min_size=2)
@pytest.mark.parametrize(
    "kw",
    [
        dict(),
        dict(directions_per_task=1, num_threads=4),
        dict(
            group_iteration=GroupIteration.JACOBI,
            inner_solver=InnerSolver.RICHARDSON,
            inner_max_iter=1,
        ),
        dict(store_angular_flux=True, cache_factorizations=True, num_threads=2),
    ],
)
def test_fixed_source_pdg(kw):
    """Curved PDG quarter circle, METIS partition."""
    torch.set_default_dtype(torch.float64)
    fills, xs = _xs()
    qset = _qset(4)
    ref, _, _ = _solve(_quarter_circle(fills, 3, False), xs, qset, True, **kw)
    phi, _, sweeper = _solve(_quarter_circle(fills, 3, False), xs, qset, False, **kw)
    assert len(sweeper.mesh.blocks) < 4  # actually distributed
    assert _rel_diff(_gather(phi), ref) < 1e-10


@pytest.mark.mpi(min_size=2)
@pytest.mark.parametrize("num_threads", [1, 4])
def test_fixed_source_fdg_cyclic_cut(num_threads):
    """FDG elements of the curved geometry partitioned round-robin, so interfaces whose
    upwind graph is cyclic (lagged edges) cross ranks."""
    torch.set_default_dtype(torch.float64)
    fills, xs = _xs()
    qset = _qset(4)
    kw = dict(local_solver=LocalSolverType.DENSE_LU, num_threads=num_threads)
    ref, _, serial = _solve(_quarter_circle(fills, 2, True), xs, qset, True, **kw)
    assert serial.graph.num_weight_lagged + serial.graph.num_cycle_lagged > 0
    mesh = _quarter_circle(fills, 2, True)
    phi, _, _ = _solve(mesh, xs, qset, False, partition=_round_robin(mesh), **kw)
    assert _rel_diff(_gather(phi), ref) < 1e-10


@pytest.mark.mpi(min_size=2)
def test_ghost_traces_are_l2_weighted():
    """converge_traces with lagged edges across ranks: a ghost trace (the remote
    neighbor's face dofs) is weighted by that face's mass factor, received from its
    rank at setup, exactly as the same trace is weighted on one rank, so the
    iterations report the same changes (the iterates are the same)."""
    torch.set_default_dtype(torch.float64)
    fills, xs = _xs()
    qset = _qset(4)
    kw = dict(
        tol=1e-15,
        max_iter=6,
        verbose=False,
        local_solver=LocalSolverType.DENSE_LU,
        inner_solver=InnerSolver.RICHARDSON,
        inner_max_iter=1,
        converge_traces=True,
    )
    errors = {}
    for serial in (True, False):
        mesh = _quarter_circle(fills, 2, True)
        sweeper = IGASweepDriver2D(mesh, xs, mpi_context, serial=serial)
        if not serial:
            sweeper.set_partition(_round_robin(mesh))
        sweeper.setup(qset, SweepConfig(**kw))
        sweeper.solve_fixed_source()
        if serial:
            assert sweeper.graph.num_weight_lagged + sweeper.graph.num_cycle_lagged > 0
        errors[serial] = list(sweeper.errors)
    a, b = torch.tensor(errors[False]), torch.tensor(errors[True])
    assert len(a) == len(b) == 6
    assert ((a - b).abs() / b).max() < 1e-10


@pytest.mark.mpi(min_size=2)
@pytest.mark.parametrize(
    "kw",
    [
        dict(),
        dict(group_set_size=1, num_threads=4, directions_per_task=2),
        dict(group_set_size=3, group_iteration=GroupIteration.JACOBI),
    ],
)
def test_eigenvalue(kw):
    """7-group k-eigenvalue (fuel + water with upscatter), FDG round-robin."""
    torch.set_default_dtype(torch.float64)
    fills, xs = kaist(problem="2B", device=CPU, dtype=torch.float64)
    qset = _qset(2)
    ref, k_ref, _ = _solve(_lattice(fills, 1, True), xs, qset, True, eigen=True, **kw)
    mesh = _lattice(fills, 1, True)
    phi, k, _ = _solve(
        mesh, xs, qset, False, eigen=True, partition=_round_robin(mesh), **kw
    )
    assert abs(k - k_ref) < 1e-10
    assert _rel_diff(_gather(phi), ref) < 1e-9


# Per-patch refinement of the quarter circle making every interface between patches
# non-conforming (non-nested spans on both sides)
NONCONFORMING = [(2, 2), (3, 3), (3, 2), (2, 3)]


def _cull(mesh, partition):
    """This rank's part of the whole mesh, as TransportDriver.distribute() leaves it."""
    keep = [g for g in sorted(partition) if partition[g] == COMM.rank]
    mesh.cull_blocks(torch.tensor(keep, dtype=torch.int64), partition)
    return mesh


@pytest.mark.mpi(min_size=2)
@pytest.mark.parametrize("case", ["pdg", "fdg", "nonconforming"])
def test_distributed_mesh(case):
    """Setup() on a mesh distributed already (each rank holds and discretizes only its
    patches; neighbors on other ranks are read from their faces) builds the single-rank
    sweeper's graph bit for bit (gathered interface weights, lagged edges) and solves
    the same problem.

    Round-robin puts interfaces on rank boundaries with either side first,
    including non-conforming ones, whose shared quadrature and normals the
    second side's rank then builds from the first's face alone.
    """
    torch.set_default_dtype(torch.float64)
    fills, xs = _xs()
    qset = _qset(4)

    def build():
        if case == "nonconforming":
            return _quarter_circle(fills, None, False, factors=NONCONFORMING)
        return _quarter_circle(fills, 2, case == "fdg")

    kw = dict(local_solver=LocalSolverType.DENSE_LU)
    ref, _, serial = _solve(build(), xs, qset, True, **kw)
    whole = build()
    partition = _round_robin(whole)
    if case == "nonconforming":
        conns = [
            c
            for b in whole.blocks
            for d in range(2)
            for up in (False, True)
            for c in b.get_boundary_info(d, up).connections
        ]
        assert conns and not any(c.conforming for c in conns)
    mesh = _cull(build(), partition)
    assert len(mesh.blocks) < whole.global_num_blocks
    phi, _, sweeper = _solve(mesh, xs, qset, False, **kw)
    assert sorted(phi) == sorted(g for g, r in partition.items() if r == COMM.rank)

    a, b = sweeper.graph, serial.graph
    assert a.num_nodes == b.num_nodes
    assert len(a.interfaces) == len(b.interfaces)
    for x, y in zip(a.interfaces, b.interfaces):
        assert (x.first, x.second, x.tolerance) == (y.first, y.second, y.tolerance)
        assert torch.equal(x.forward_weight, y.forward_weight)
        assert torch.equal(x.backward_weight, y.backward_weight)
    for x, y in zip(a.angle_sets, b.angle_sets):
        assert torch.equal(x.directions, y.directions)
        assert list(x.forward) == list(y.forward)
        assert list(x.backward) == list(y.backward)
    assert (a.num_weight_lagged, a.num_cycle_lagged) == (
        b.num_weight_lagged,
        b.num_cycle_lagged,
    )
    assert _rel_diff(_gather(phi), ref) < 1e-10

    # Partitioning the whole mesh in setup() takes the same path. Multi-rank solves are
    # not bitwise reproducible (message arrival order), even on one path: ~1e-15
    phi_whole, _, _ = _solve(build(), xs, qset, False, partition=partition, **kw)
    for g in phi:
        diff = (phi[g] - phi_whole[g]).abs().max() / phi_whole[g].abs().max()
        assert diff < 1e-13


def test_distributed_mesh_needs_every_rank():
    """A distributed mesh cannot be swept by one rank alone."""
    torch.set_default_dtype(torch.float64)
    fills, xs = _xs()
    mesh = _cull(_quarter_circle(fills, 2, False), {g: 1 for g in range(4)} | {0: 0})
    if COMM.rank != 0:
        return
    with pytest.raises(RuntimeError, match="distributed over several ranks"):
        _solve(mesh, xs, _qset(2), True)
