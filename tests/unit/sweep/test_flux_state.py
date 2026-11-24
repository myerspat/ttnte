"""SampledTransport.flux_state(): the sampler's held flux as a laid-out State in its own
low-rank form (the cross's cores in its solver layout, Galerkin's C and X), whose dense
values are the sampler's own evaluate() at every (direction, group, space)."""

import pytest
import torch

from ttnte import mpi_context
from ttnte.cross import CrossConfig
from ttnte.galerkin import GalerkinConfig, GalerkinSample
from ttnte.sweep import InnerSolver, SweepConfig, TransportSolve
from ttnte.tensor import Dimension, Layout

from .problems import BUILDERS, driver, quadrature

D = Dimension


def solved(num_dim, transport, step="solve", **kw):
    if mpi_context.world_size > 1:
        pytest.skip("one rank")
    torch.set_default_dtype(torch.float64)
    mesh, xs = BUILDERS[num_dim](2)
    sw = driver(num_dim, mesh, xs)
    cfg = SweepConfig(
        tol=1e-6,
        verbose=False,
        transport=transport,
        inner_solver=InnerSolver.RICHARDSON,
        **kw,
    )
    sw.setup(quadrature(num_dim, 3 if num_dim == 2 else 4), cfg, {})
    if step == "sweep":
        sw.sweep()
    else:
        sw.solve_fixed_source()
    return sw


def dense(state, num_dim):
    """(directions, groups, space) of a flux state, directions polar major."""
    order = [D.POLAR] + ([D.AZIMUTHAL] if num_dim >= 2 else []) + [D.ENERGY, D.SPACE]
    x = state.to_dense(order)
    G, N = x.shape[-2], x.shape[-1]
    return x.reshape(-1, G, N)


def everything(sampler, sw, state):
    D_ = sw.ordinates.shape[0]
    sizes = {i.dimension: i.size for i in state.layout.indices()}
    return sampler.evaluate(
        list(range(D_)), list(range(sizes[D.ENERGY])), list(range(sizes[D.SPACE]))
    )


def close(a, b, tol=1e-12):
    assert (a - b).abs().max() <= tol * b.abs().max(), (a - b).abs().max()


@pytest.mark.parametrize("num_dim", [1, 2])
@pytest.mark.parametrize(
    "layout",
    [
        None,
        "polar|azimuthal,space,energy",
        "polar|azimuthal|space,energy",
        "energy|polar|azimuthal|space",
    ],
)
def test_cross_state_is_its_tt(num_dim, layout):
    if num_dim == 1 and layout is not None:
        layout = layout.replace("azimuthal,", "").replace("|azimuthal", "")
    cross = CrossConfig(keep_angular_flux=True)
    if layout is not None:
        cross.layout = Layout(layout)
    sw = solved(num_dim, TransportSolve.CROSS, cross=cross)
    c = sw.get_cross(0)
    state = c.flux_state()
    # The solver layout: the configured one, space merged
    if layout is not None:
        assert state.layout == Layout(layout).merge_space().with_sizes(
            {i.dimension: i.size for i in state.layout.indices()}
        )
    assert [t.shape[3] for t in state.as_tt().cores] == list(c.ranks)[1:]
    close(dense(state, num_dim), everything(c, sw, state))


@pytest.mark.parametrize("num_dim", [1, 2])
@pytest.mark.parametrize("sample", [GalerkinSample.DIRECTION, GalerkinSample.PAIR])
@pytest.mark.parametrize("svd_tol", [0.0, 1e-3])
def test_galerkin_state_is_c_and_x(num_dim, sample, svd_tol):
    g_cfg = GalerkinConfig(sample=sample, svd_tol=svd_tol, keep_angular_flux=True)
    sw = solved(num_dim, TransportSolve.GALERKIN, galerkin=g_cfg)
    g = sw.get_galerkin(0)
    state = g.flux_state()
    first = [i.dimension for i in state.layout.cores[0]]
    assert (D.ENERGY in first) == (sample == GalerkinSample.PAIR)
    assert state.as_tt().cores[0].shape[3] == g.ranks[0] or svd_tol > 0
    # Kept with svd_tol: compress() cut the held flux, evaluate() reads it
    close(dense(state, num_dim), everything(g, sw, state))


def test_galerkin_state_is_always_cut():
    """After a step (no compress(): the flux is not kept), the state is the eps_SVD-cut
    flux, within svd_tol of the held one, at the recorded rank."""
    svd_tol = 1e-2
    sw = solved(
        2,
        TransportSolve.GALERKIN,
        step="sweep",
        galerkin=GalerkinConfig(svd_tol=svd_tol),
    )
    g = sw.get_galerkin(0)
    state = g.flux_state()
    held = everything(g, sw, state)
    cut = dense(state, 2)
    assert state.as_tt().cores[0].shape[3] == g.truncated_rank < g.ranks[0]
    rel = ((cut - held).norm() / held.norm()).item()
    assert 0 < rel < 10 * svd_tol


def test_no_flux_held_raises():
    sw = solved(2, TransportSolve.CROSS)  # keep_angular_flux off: released
    with pytest.raises(RuntimeError, match="No TT held"):
        sw.get_cross(0).flux_state()
    sw = solved(2, TransportSolve.GALERKIN)
    with pytest.raises(RuntimeError, match="No flux held"):
        sw.get_galerkin(0).flux_state()
