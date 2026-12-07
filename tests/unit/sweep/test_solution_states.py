"""The sweep solver's angular solution in its own form (store_angular_flux): the full
sweep's dense State per patch; the sampled solvers' low-rank flux_state() as one global
field per group set.

No arithmetic builds it; its fixed-order form equals the dense angular flux, and
the post-processing works on it.
"""

import pytest
import torch

from ttnte import mpi_context
from ttnte.cross import CrossConfig
from ttnte.galerkin import GalerkinConfig
from ttnte.sweep import InnerSolver, SweepConfig, TransportSolve
from ttnte.tensor import Dimension

from .problems import driver, quadrature, quarter_circle

D = Dimension


def solve(transport, **kw):
    if mpi_context.world_size > 1:
        pytest.skip("one rank")
    torch.set_default_dtype(torch.float64)
    mesh, xs = quarter_circle(2)
    sw = driver(2, mesh, xs)
    cfg = SweepConfig(
        tol=1e-8,
        verbose=False,
        transport=transport,
        inner_solver=InnerSolver.RICHARDSON,
        store_angular_flux=True,
        **kw,
    )
    sw.setup(quadrature(2, 3), cfg, {})
    sol = sw.solve_fixed_source()
    assert sw.converged
    return sw, sol


def close(a, b, tol=1e-12):
    a, b = a.reshape(-1), b.reshape(-1)
    assert (a - b).abs().max() <= tol * b.abs().max(), (a - b).abs().max()


@pytest.fixture(scope="module")
def exact():
    return solve(TransportSolve.EXACT)


def test_full_sweep_solution_is_dense(exact):
    sw, sol = exact
    assert not sol.is_global
    for gid in sw.local_gids:
        field = sol.get_local_field(gid)
        assert field.is_dense
        assert [i.dimension for i in field.layout.indices()] == [
            D.POLAR,
            D.AZIMUTHAL,
            D.ENERGY,
            D.SPACE,
        ]
        close(sol.get_canonical_field(gid).to_dense(), sw.get_dense_angular_flux(gid))
        view = sw.get_angular_flux(gid)
        assert view.is_dense
        close(view.to_dense(), field.to_dense(), tol=0)


@pytest.mark.parametrize(
    "transport, kw",
    [
        (TransportSolve.CROSS, {}),
        (TransportSolve.GALERKIN, {"galerkin": GalerkinConfig()}),
    ],
    ids=["cross", "galerkin"],
)
def test_sampled_solution_is_the_samplers_state(transport, kw):
    sw, sol = solve(transport, **kw)
    sampler = (
        sw.get_cross(0) if transport == TransportSolve.CROSS else sw.get_galerkin(0)
    )
    assert sol.is_global and sol.num_global_fields == 1
    assert sol.get_global_groups(0) == [0, 1]
    state = sampler.flux_state()
    assert sol.global_field.layout == state.layout
    close(sol.global_field.to_dense(), state.to_dense(), tol=0)
    for gid in sw.local_gids:
        view = sw.get_angular_flux(gid)
        assert view.is_tt and not view.is_dense
        close(sol.get_canonical_field(gid).to_dense(), sw.get_dense_angular_flux(gid))
    assert "solution" in sw.solve_timings


def test_two_group_sets(exact):
    sw, sol = solve(TransportSolve.CROSS, group_set_size=1, cross=CrossConfig(tol=1e-8))
    assert sol.num_global_fields == 2
    assert [sol.get_global_groups(k) for k in range(2)] == [[0], [1]]
    gid = sw.local_gids[0]
    with pytest.raises(RuntimeError, match="group sets"):
        sw.get_angular_flux(gid)
    with pytest.raises(RuntimeError, match="group sets"):
        sol.get_local_field(gid)
    assert sw.get_angular_flux(gid, 1).is_tt
    for g in sw.local_gids:
        close(sol.get_canonical_field(g).to_dense(), sw.get_dense_angular_flux(g))
    # Group selection takes the set holding the group; the scalar flux is
    # contracted set by set
    one = sol.select_group(1)
    assert one.num_global_fields == 1
    phi = sol.compute_scalar_flux()
    assert phi.num_global_fields == 2
    for g in sw.local_gids:
        close(phi.get_canonical_field(g).to_dense(), sw.get_scalar_flux(g), tol=1e-10)
        close(
            one.get_canonical_field(g).to_dense().reshape(-1),
            sw.get_dense_angular_flux(g)[..., 1].reshape(-1),
        )
    # Post-processing against the full sweep's dense solution
    _, ref = exact
    assert sol.error_norm(ref).max() < 1e-4
    b, rb = sol.global_balance(), ref.global_balance()
    assert ((b.leakage - rb.leakage).abs() / rb.leakage.abs()).max() < 1e-4


def test_angular_state_accessors(exact):
    """num_angular_states / angular_groups: which groups each State covers (the post-
    processing iterates over them)."""
    sw, _ = exact
    assert sw.num_angular_states == 1 and sw.angular_groups(0) == [0, 1]
    with pytest.raises(RuntimeError, match="set 0"):
        sw.angular_groups(1)
    sw, _ = solve(TransportSolve.CROSS)
    assert sw.num_angular_states == 1 and sw.angular_groups(0) == [0, 1]
    sw, _ = solve(TransportSolve.CROSS, group_set_size=1)
    assert sw.num_angular_states == 2
    assert [sw.angular_groups(k) for k in range(2)] == [[0], [1]]
