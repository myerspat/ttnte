"""Block-Jacobi AMEn on a mesh distributed coarse and refined (and split) on each rank.

Every rank connects the coarse quarter circle, takes the refinement counts, distributes
it with the driver, then refines (and splits into elements) only its own patches. The
AMEn solution is compared with a single-rank sweep of the same fine mesh, including
non-conforming interfaces on rank boundaries (integrated from the neighbor's face kept
by Mesh.cull_blocks()).

Run with ``mpirun -n 2 pytest --with-mpi
tests/regression/multi_patch/test_distributed_refinement_tt.py``.
"""

import mpi4py.MPI
import pytest
import torch
from igakit import cad

from ttnte import mpi_context
from ttnte.cad import Patch
from ttnte.driver import IGATransportDriver2D
from ttnte.math import ProductQuadrature
from ttnte.mesh import IGAMesh
from ttnte.parallel import IGADofHeuristic
from ttnte.physics import BCPlane, BoundaryType, DGTransportAssemblerConfig, FixedSource
from ttnte.solvers import (
    AMEnSolver,
    BlockJacobiStrategy,
    CommMode,
    DDSolverConfig,
    ExecMode,
    IGADDSolver,
    MemoryPolicy,
)
from ttnte.sweep import IGASweepDriver2D, SweepConfig
from ttnte.xs import Material, Server

CPU = torch.device("cpu")
COMM = mpi4py.MPI.COMM_WORLD
DEGREES = [2, 2]
# Per-patch spans making every interface between patches non-conforming
NONCONFORMING = [(2, 2), (3, 3), (3, 2), (2, 3)]


def _xs():
    server = Server()
    fills = []
    for name, total, scatter in [("Source", 1.0, 0.5), ("Shield", 0.6, 0.3)]:
        m = Material(name)
        m.total = torch.tensor([total])
        m.scatter_gtg = torch.tensor([[[scatter]]])
        m.finalize()
        server.add_material(m)
        fills.append(m)
    server.finalize()
    return fills, server


def _coarse(fills):
    """The coarse quarter circle (one span per direction), connected, with its
    reflective planes."""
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
            cad.refine(surface, 1, 2),
            device=CPU,
            dtype=torch.float64,
            fill=fills[k // 2].label,
        )
        if k < 2:
            patch.source = FixedSource(isotropic_strength=torch.tensor([1.0]))
        mesh.add_block(patch)
    mesh.connect()
    mesh.set_axis_aligned_conditions(
        BCPlane(x_min=True, y_min=True), BoundaryType.REFLECTIVE, tol=1e-6
    )
    return mesh


def _qset():
    qset = ProductQuadrature.gauss_legendre_chebyshev(2, 2, 2)
    qset.to_(CPU, torch.float64)
    return qset


@pytest.mark.mpi(min_size=2)
@pytest.mark.parametrize(
    "case",
    [
        "conforming",
        "nonconforming",
        # TODO: under pytest the 2-rank block-Jacobi solve on this 30-patch FDG mesh
        # never finishes its first Schwarz iteration, also when the whole mesh is
        # refined and split before distribute() (so not caused by local refinement);
        # the same solve as a plain script converges (3e-14 against the sweep)
        pytest.param(
            "fdg", marks=pytest.mark.skip(reason="multi-rank DD hang under pytest")
        ),
    ],
)
def test_amen_on_locally_refined_mesh(case):
    torch.set_default_dtype(torch.float64)
    fills, xs = _xs()
    counts = _coarse(fills).refine_counts(2.0)
    if case == "nonconforming":
        counts = [
            [[f] * len(c) for f, c in zip(NONCONFORMING[g], counts[g])]
            for g in range(len(counts))
        ]
    split = case == "fdg"

    # Reference: the whole fine mesh swept on this rank alone
    whole = _coarse(fills)
    whole.finalize()
    whole.refine_spans(counts, DEGREES)
    if split:
        whole.split_elements()
    sweeper = IGASweepDriver2D(whole, xs, mpi_context, serial=True)
    sweeper.setup(_qset(), SweepConfig(tol=1e-12, max_iter=5000, verbose=False))
    sweeper.solve_fixed_source()
    assert sweeper.converged

    # Distributed coarse, refined (and split) here
    driver = IGATransportDriver2D(_coarse(fills), xs, mpi_context)
    driver.distribute([IGADofHeuristic()])
    driver.mesh.refine_spans(counts, DEGREES)
    if split:
        driver.mesh.split_elements()
    conns = [
        c
        for b in driver.mesh.blocks
        for d in range(2)
        for up in (False, True)
        for c in b.get_boundary_info(d, up).connections
    ]
    remote = [c for c in conns if c.mpi_rank != COMM.rank]
    assert len(driver.mesh.blocks) < whole.global_num_blocks

    cfg = DGTransportAssemblerConfig()
    cfg.rounding.eps = 1e-13
    cfg.cross.eps = 1e-13
    cfg.max_dense_size = int(1e10)
    cfg.cross_jacobian_inverse = False
    qset = _qset()
    driver.assemble(qset, cfg)
    strategy = BlockJacobiStrategy(
        DDSolverConfig(
            tol=1e-11,
            max_iter=5000,
            use_gpu=False,
            memory_policy=MemoryPolicy.RESIDENT,
            exec_mode=ExecMode.ASYNC,
            comm_mode=CommMode.ASYNC,
            verbose=False,
        )
    )
    strategy.set_local_solver(
        AMEnSolver(nswp=4, eps=1e-12, kickrank=4, local_iterations=200, resets=4)
    )
    driver.solve_fixed_source(
        IGADDSolver(driver.mesh, strategy), tol=1e-10, max_iter=300, verbose=False
    )
    qset.to_(CPU, torch.float64)

    num = den = 0.0
    for block in driver.mesh.blocks:
        state = driver.get_system(block.gid).state
        # use_gpu=False keeps the systems on the CPU
        assert state.device.type == "cpu"
        ref = sweeper.get_scalar_flux(block.gid)
        phi = qset.integrate(state, 0.0).as_tt().to_dense().reshape(ref.shape)
        num += ((phi - ref) ** 2).sum().item()
        den += (ref**2).sum().item()
    assert (COMM.allreduce(num) / COMM.allreduce(den)) ** 0.5 < 1e-8
    # Collectives only after the solve
    assert COMM.allreduce(len(remote)) > 0
    if case == "nonconforming":
        assert COMM.allreduce(sum(not c.conforming for c in remote)) > 0
