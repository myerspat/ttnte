"""The particle balance is the transport equation's: absorption is sigma_t minus the l =
0 scattering out of each group (the scattering matrix's column sum), not the material's
own absorption cross section, which libraries can carry inconsistently (VERA Problem 1's
cladding by 1e-3 of sigma_t) and which the solve never uses.

A converged exact solve then closes the balance summed over groups (source =
absorption + leakage) to round-off, whatever the material's stored absorption.
The per-group balance closes either way, since absorption + scatter_out is
sigma_t phi.
"""

import pytest
import torch

from ttnte import mpi_context
from ttnte.sweep import InnerSolver, SweepConfig, TransportSolve
from ttnte.xs import Material, Server

from .problems import driver, multigroup_xs, quadrature, quarter_circle

G = 3


def _inconsistent_xs(num_groups, fissile=False):
    """problems.multigroup_xs with each material's absorption off by 30%: a library
    whose sigma_a disagrees with sigma_t - sum_g' sigma_s0(g -> g')."""
    materials, _ = multigroup_xs(num_groups, fissile)
    server = Server()
    out = []
    for old in materials:
        m = Material(old.label.to_string())
        m.total = old.total
        m.scatter_gtg = old.scatter_gtg
        consistent = old.total - old.scatter_gtg[0].sum(0)
        m.absorption = 1.3 * consistent
        m.finalize()
        server.add_material(m)
        out.append(m)
    server.finalize()
    return out, server


@pytest.mark.parametrize("reflective", [False, True])
def test_balance_closes_with_inconsistent_absorption(reflective):
    if mpi_context.world_size > 1:
        pytest.skip("one rank")
    torch.set_default_dtype(torch.float64)
    mesh, xs = quarter_circle(G, reflective, xs_factory=_inconsistent_xs)
    sw = driver(2, mesh, xs)
    cfg = SweepConfig(
        tol=1e-13,
        inner_tol=1e-14,
        max_iter=5000,
        inner_max_iter=5000,
        verbose=False,
        transport=TransportSolve.EXACT,
        inner_solver=InnerSolver.GMRES,
        store_angular_flux=True,
    )
    sw.setup(quadrature(2, 3), cfg, {})
    sol = sw.solve_fixed_source()
    assert sw.converged
    b = sol.global_balance()
    gain = b.fixed_source + b.scatter_in
    loss = b.absorption + b.scatter_out + b.leakage
    assert (gain.sum() > 0).item()
    # Every group's balance closes (true with any absorption: absorption +
    # scatter_out is sigma_t phi either way)
    assert ((gain - loss).abs().max() / gain.sum()).item() < 1e-10
    # Scattering only moves particles between groups, so summed over groups the
    # source is absorbed or leaks: this needs the transport equation's
    # absorption (the stored one would leave about 0.3 times the absorption)
    assert abs((b.scatter_in.sum() - b.scatter_out.sum()) / gain.sum()).item() < 1e-10
    total = b.fixed_source.sum() - b.absorption.sum() - b.leakage.sum()
    assert abs(total / b.fixed_source.sum()).item() < 1e-10
