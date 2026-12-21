"""The sweep solver stores the flux moments weighted, z = L^T phi / sqrt(du) (L the
patch mass matrix's Cholesky factor, du the lethargy widths), so that its convergence
tests are relative L2 changes: in space (mass matrix), per unit lethargy in energy,
over the flux moments of orders up to convergence_order (all by default) and, with
converge_traces (off by default), the lagged face traces, whose own relative L2 change counts too
(the test is the larger of the two).

The getters return physical fluxes unless asked for the weighted coordinates.
"""

import math

import pytest
import torch

from ttnte.sweep import InnerSolver, SweepConfig

from .problems import BUILDERS, boxes, driver, quadrature
from .test_angular_galerkin import _anisotropic_xs

G = 4
WIDTHS = [0.5, 1.0, 2.0, 4.0]
W = torch.tensor([1.0 / du for du in WIDTHS], dtype=torch.float64)


def _bounds(widths=WIDTHS, top=2.0e7):
    bounds = [top]
    for du in widths:
        bounds.append(bounds[-1] * math.exp(-du))
    return bounds


def _l2sq(phi, mass, w=W):
    """sum_{m,g} w_g phi_{m,g}^T M phi_{m,g} of (M, G, N) moments."""
    return (w[None, :, None] * phi * torch.einsum("ij,mgj->mgi", mass, phi)).sum()


def _solver(build, num_dim, snapshots=None, **kw):
    mesh, xs = build()
    xs.group_bounds = _bounds()
    sw = driver(num_dim, mesh, xs)
    if snapshots is not None:
        sw.set_callback(
            lambda d: snapshots.append(
                {g: d.get_moments(g).clone() for g in d.local_gids}
            )
        )
    cfg = dict(tol=1e-15, inner_tol=1e-15, max_iter=5, inner_max_iter=1, verbose=False)
    cfg.update(kw)
    sw.setup(quadrature(num_dim), SweepConfig(**cfg))
    sw.solve_fixed_source()
    return sw


def _mass(sw):
    return {g: sw.get_discretization(g).mass.to(torch.float64) for g in sw.local_gids}


BUILDS = {
    "quarter_circle": (lambda: BUILDERS[2](G), 2),
    "boxes": (lambda: boxes(2, G), 2),
    "slab": (lambda: BUILDERS[1](G), 1),
    "anisotropic": (lambda: BUILDERS[2](G, xs_factory=_anisotropic_xs), 2),
}


@pytest.mark.parametrize("name", list(BUILDS))
def test_weighted_norm_is_l2(name):
    build, nd = BUILDS[name]
    sw = _solver(build, nd, max_iter=2)
    mass = _mass(sw)
    for g in sw.local_gids:
        phi, z = sw.get_moments(g), sw.get_moments(g, weighted=True)
        assert (z**2).sum().item() == pytest.approx(
            _l2sq(phi, mass[g]).item(), rel=1e-11
        )
        # The scalar flux getter is moment 0 of the same, in the grid layout
        s = sw.get_scalar_flux(g).reshape(-1, G).T
        assert torch.allclose(s, phi[0], rtol=1e-12, atol=1e-14)
        sz = sw.get_scalar_flux(g, weighted=True).reshape(-1, G).T
        assert torch.allclose(sz, z[0], rtol=1e-12, atol=1e-14)


def _expected(new, old, mass, orders, moment_order):
    keep = torch.tensor([int(l) <= orders or orders < 0 for l in moment_order])
    num = sum(_l2sq((new[g] - old[g])[keep], mass[g]) for g in new)
    den = sum(_l2sq(new[g][keep], mass[g]) for g in new)
    return math.sqrt(num / den)


@pytest.mark.parametrize("name", list(BUILDS))
@pytest.mark.parametrize("orders", [-1, 0])
def test_outer_change_is_relative_l2_of_the_moments(name, orders):
    build, nd = BUILDS[name]
    snaps = []
    # Traces off: the moments' change alone (traces: test below)
    sw = _solver(build, nd, snaps, convergence_order=orders, converge_traces=False)
    errors, mass = list(sw.errors), _mass(sw)
    assert len(snaps) == len(errors) >= 3
    for k in range(1, len(errors)):
        expect = _expected(snaps[k], snaps[k - 1], mass, orders, sw.moment_order)
        assert errors[k] == pytest.approx(expect, rel=1e-9)


def test_convergence_order_selects_moments():
    build, nd = BUILDS["anisotropic"]
    every = list(_solver(build, nd, convergence_order=-1, converge_traces=False).errors)
    scalar = list(_solver(build, nd, convergence_order=0, converge_traces=False).errors)
    # Same iterates (no test stops them), different norms
    assert any(abs(a - b) > 1e-6 * a for a, b in zip(every[1:], scalar[1:]))


def test_traces_enter_the_test_on_reflective_faces():
    # The reflective quarter circle's lagged traces set the change at some outers
    build = lambda: BUILDERS[2](G, reflective=True)  # noqa: E731
    kw = dict(inner_solver=InnerSolver.RICHARDSON)
    with_traces = list(_solver(build, 2, converge_traces=True, **kw).errors)
    without = list(_solver(build, 2, converge_traces=False, **kw).errors)
    # max(moments, traces) >= moments, the iterates being the same
    assert all(a >= b * (1 - 1e-12) for a, b in zip(with_traces, without))
    assert any(a > b * (1 + 1e-6) for a, b in zip(with_traces[1:], without[1:]))


def test_gmres_with_weighted_traces_reaches_the_richardson_solution():
    # GMRES packs the lagged traces weighted and unpacks them: the same fixed point
    build = lambda: BUILDERS[2](G, reflective=True)  # noqa: E731
    kw = dict(tol=1e-11, inner_tol=1e-12, max_iter=2000, inner_max_iter=2000)
    phi = {}
    for solver in (InnerSolver.RICHARDSON, InnerSolver.GMRES):
        sw = _solver(build, 2, inner_solver=solver, **kw)
        assert sw.errors[-1] < 1e-10
        phi[solver] = torch.cat(
            [sw.get_scalar_flux(g).flatten() for g in sw.local_gids]
        )
    a, b = phi[InnerSolver.GMRES], phi[InnerSolver.RICHARDSON]
    assert ((a - b).norm() / b.norm()).item() < 1e-8


@pytest.mark.parametrize("nd", [1, 2])
def test_harmonics_orthogonal_under_quadrature(nd):
    # Equal norms make the sum over moments the L2 norm of the scattered part of psi
    mesh, xs = BUILDERS[nd](G, xs_factory=_anisotropic_xs)  # P1: several moments
    sw = driver(nd, mesh, xs)
    sw.setup(quadrature(nd, 4), SweepConfig(verbose=False))
    assert sw.harmonics.shape[1] > 1
    Y, w = sw.harmonics.to(torch.float64), sw.weights.to(torch.float64)
    gram = Y.T @ (w[:, None] * Y)
    assert torch.allclose(gram, gram[0, 0] * torch.eye(gram.shape[0]), atol=1e-12)


def test_traces_off_by_default():
    # Sampled transport's traces are evaluated from the low-rank flux, controlled in
    # the volume L2 norm only: their change can stall above the tolerance
    assert SweepConfig().converge_traces is False
    assert SweepConfig().convergence_order == -1


# ----------------------------------------------------------------------------
# Weighted angular flux on request: sqrt(w_d) L^T psi / sqrt(du_g)


def _order():
    from ttnte.tensor import Dimension

    return [Dimension.POLAR, Dimension.AZIMUTHAL, Dimension.SPACE, Dimension.ENERGY]


def _weigh(sw, gid, psi):
    """(polar, azimuthal, N, G) physical -> weighted, by hand."""
    L = torch.linalg.cholesky(sw.get_discretization(gid).mass.to(torch.float64))
    w = sw.weights.to(torch.float64).reshape(psi.shape[0], psi.shape[1])
    z = torch.einsum("ij,pajg->paig", L.T, psi)
    return z * w.sqrt()[:, :, None, None] * W.sqrt()[None, None, None, :]


def _angular_solver(**kw):
    mesh, xs = BUILDERS[2](G)
    xs.group_bounds = _bounds()
    sw = driver(2, mesh, xs)
    cfg = dict(tol=1e-8, verbose=False, store_angular_flux=True)
    cfg.update(kw)
    sw.setup(quadrature(2), SweepConfig(**cfg))
    sw.solve_fixed_source()
    return sw


def test_weighted_angular_flux_full_sweep():
    sw = _angular_solver()
    for g in sw.local_gids:
        mass = sw.get_discretization(g).mass.to(torch.float64)
        psi = sw.get_angular_flux(g).to_dense(_order())
        z = sw.get_angular_flux(g, weighted=True).to_dense(_order())
        assert torch.allclose(z, _weigh(sw, g, psi), rtol=1e-12, atol=1e-14)
        # Its Frobenius norm is the paper's L2 norm of psi
        w = sw.weights.to(torch.float64).reshape(psi.shape[0], psi.shape[1])
        l2 = torch.einsum("pa,g,paig,ij,pajg->", w, W, psi, mass, psi)
        assert (z**2).sum().item() == pytest.approx(l2.item(), rel=1e-11)
        # The dense getter: (*angular, *grid, G) of the same weighted values
        dense = sw.get_dense_angular_flux(g, weighted=True)
        assert torch.allclose(dense.reshape(z.shape), z, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize(
    "layout",
    [
        "polar|azimuthal|space|energy",
        "polar,azimuthal|space|energy",
        "energy|space|azimuthal,polar",
        "polar|azimuthal,space|energy",
    ],
)
def test_weighted_angular_flux_cross(layout):
    from ttnte.cross import CrossConfig
    from ttnte.sweep import TransportSolve

    sw = _angular_solver(
        transport=TransportSolve.CROSS, cross=CrossConfig(layout=layout, tol=1e-6)
    )
    for g in sw.local_gids:
        psi = sw.get_angular_flux(g).to_dense(_order())
        z = sw.get_angular_flux(g, weighted=True)
        assert z.is_tt
        assert torch.allclose(
            z.to_dense(_order()), _weigh(sw, g, psi), rtol=1e-10, atol=1e-13
        )


def test_without_group_bounds_energy_is_unweighted():
    # No lethargy widths: the energy factors are 1, the norm mass-weighted only
    mesh, xs = BUILDERS[2](G)
    assert list(xs.lethargy_widths) == []
    sw = driver(2, mesh, xs)
    sw.setup(quadrature(2), SweepConfig(tol=1e-8, verbose=False))
    sw.solve_fixed_source()
    assert sw.converged
    ones = torch.ones(G, dtype=torch.float64)
    for g in sw.local_gids:
        mass = sw.get_discretization(g).mass.to(torch.float64)
        phi, z = sw.get_moments(g), sw.get_moments(g, weighted=True)
        assert (z**2).sum().item() == pytest.approx(
            _l2sq(phi, mass, ones).item(), rel=1e-12
        )


@pytest.mark.parametrize("nd", [1, 2])
def test_eigenvalue_outer_change_is_relative_to_the_new_iterate(nd):
    # The same test as fixed source: ||phi^(n+1) - phi^(n)|| / ||phi^(n+1)||
    mesh, xs = BUILDERS[nd](G, True, True)  # reflective, fissile
    xs.group_bounds = _bounds()
    sw = driver(nd, mesh, xs)
    snaps = []
    sw.set_callback(
        lambda d: snaps.append({g: d.get_moments(g).clone() for g in d.local_gids})
    )
    sw.setup(
        quadrature(nd),
        SweepConfig(
            tol=1e-15,
            inner_tol=1e-15,
            max_iter=5,
            inner_max_iter=2,
            verbose=False,
            inner_solver=InnerSolver.RICHARDSON,
        ),
    )
    sw.solve_eigenvalue(1e-15)
    errors, mass = list(sw.errors), _mass(sw)
    assert len(snaps) == len(errors) >= 3
    for k in range(1, len(errors)):
        new = _expected(snaps[k], snaps[k - 1], mass, -1, sw.moment_order)
        assert errors[k] == pytest.approx(new, rel=1e-9)
        # ... and not relative to the old iterate
        old_den = sum(_l2sq(snaps[k - 1][g], mass[g]) for g in mass)
        new_den = sum(_l2sq(snaps[k][g], mass[g]) for g in mass)
        if abs(old_den / new_den - 1) > 1e-6:
            assert errors[k] != pytest.approx(
                new * (new_den / old_den) ** 0.5, rel=1e-9
            )
