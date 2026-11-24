"""SweepConfig.reproducible: on one thread the full sweep can run its chunks in a fixed
order (bitwise reproducible) instead of through the task graph, whose completion order
(and so the order the moments are added) varies with machine load.

Both orders give the same solution to round-off.
"""

import pytest
import torch

from ttnte import mpi_context
from ttnte.sweep import SweepConfig

from .problems import driver, quadrature, quarter_circle


def solve(reproducible):
    mesh, xs = quarter_circle(2)
    sw = driver(2, mesh, xs)
    cfg = SweepConfig(
        tol=1e-10, verbose=False, num_threads=1, reproducible=reproducible
    )
    sw.setup(quadrature(2, 3), cfg, {})
    sw.solve_fixed_source()
    assert sw.converged
    return torch.cat([sw.get_scalar_flux(g).reshape(-1) for g in sw.local_gids])


def test_default_is_off():
    assert SweepConfig().reproducible is False


def test_fixed_order_is_reproducible_and_agrees():
    if mpi_context.world_size > 1:
        pytest.skip("one rank")
    torch.set_default_dtype(torch.float64)
    a, b = solve(True), solve(True)
    assert torch.equal(a, b)
    c = solve(False)
    assert ((a - c).norm() / a.norm()).item() < 1e-13
