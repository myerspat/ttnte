"""The stored angular flux of the sampled solvers (store_angular_flux): filled once from
the samplers' flux, at the end of an outer iteration and of a sweep() step, it
integrates to the scalar flux of the same transport solves."""

import pytest
import torch

from ttnte import mpi_context
from ttnte.sweep import InnerSolver, SweepConfig, TransportSolve

from .problems import driver, quadrature, quarter_circle


def integrated(sw, gid):
    psi = sw.get_angular_flux(gid)  # (n_polar, n_azimuthal, *ctrlpts, G)
    w = sw.weights.reshape(psi.shape[0], psi.shape[1])
    return torch.einsum("ab,ab...->...", w, psi)


@pytest.mark.parametrize("transport", [TransportSolve.CROSS, TransportSolve.GALERKIN])
@pytest.mark.parametrize("step", ["sweep", "solve"])
def test_stored_flux_integrates_to_the_scalar_flux(transport, step):
    if mpi_context.world_size > 1:
        pytest.skip("one rank")
    torch.set_default_dtype(torch.float64)
    mesh, xs = quarter_circle(2)
    sw = driver(2, mesh, xs)
    config = SweepConfig(
        tol=1e-6,
        verbose=False,
        transport=transport,
        inner_solver=InnerSolver.RICHARDSON,
        store_angular_flux=True,
    )
    sw.setup(quadrature(2, 3), config, {})
    if step == "sweep":
        sw.sweep()
    else:
        sw.solve_fixed_source()
        assert sw.converged
    assert "angular_flux" in sw.sampling_timings
    for gid in sw.local_gids:
        phi = sw.get_scalar_flux(gid)
        assert phi.abs().max() > 0
        err = (integrated(sw, gid) - phi).abs().max() / phi.abs().max()
        assert err < 1e-10, (gid, err.item())
