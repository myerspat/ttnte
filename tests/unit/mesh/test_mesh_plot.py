"""IGAMesh.plot coloured by a solution (matplotlib): one colour scale over every patch,
taken from the field unless the style sets one -- by vmin/vmax or by a norm (log or
symmetric log scales; matplotlib refuses a norm together with vmin/vmax)."""

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402
from matplotlib import colors  # noqa: E402
from matplotlib import pyplot as plt  # noqa: E402

from ttnte import mpi_context  # noqa: E402
from ttnte.driver import IGATransportSolution  # noqa: E402
from ttnte.linalg import DenseEngine, State  # noqa: E402
from ttnte.visualization.style import get_patch_style  # noqa: E402

from ..sweep.problems import quadrature, quarter_circle  # noqa: E402


@pytest.fixture(scope="module")
def solution():
    """A positive field on the quarter circle's four patches, spanning 1e-3..1."""
    if mpi_context.world_size > 1:
        pytest.skip("one rank")
    torch.set_default_dtype(torch.float64)
    mesh, xs = quarter_circle(1)
    sol = IGATransportSolution.create(mesh, quadrature(2, 2), xs)
    torch.manual_seed(0)
    for block in mesh.blocks:
        sizes = list(block.ctrlpts_sizes)[:-1]
        field = 10.0 ** (-3 * torch.rand(*sizes))
        sol.add_local_patch(int(block.gid), State(DenseEngine(field)))
    return mesh, sol


def mappables(ax):
    return [c for c in ax.collections if c.get_array() is not None]


def draw(mesh, sol, style):
    fig, ax = plt.subplots()
    mesh.plot(
        resolution=4,
        backend="matplotlib",
        style=style,
        solution=sol,
        gather=True,
        ax=ax,
    )
    drawn = mappables(ax)
    plt.close(fig)
    return drawn


def test_shared_scale_from_the_field(solution):
    mesh, sol = solution
    style = get_patch_style("matplotlib")
    drawn = draw(mesh, sol, style)
    assert len(drawn) == len(mesh.blocks)
    lo = min(c.norm.vmin for c in drawn)
    assert all(
        (c.norm.vmin, c.norm.vmax) == (drawn[0].norm.vmin, drawn[0].norm.vmax)
        for c in drawn
    )
    assert 0 < lo < 1e-2
    # The caller's style is restored
    assert style.mesh.vmin is None and style.mesh.vmax is None


@pytest.mark.parametrize(
    "norm",
    [
        colors.LogNorm(vmin=1e-3, vmax=1.0),
        colors.SymLogNorm(linthresh=1e-3, vmin=-1.0, vmax=1.0),
    ],
    ids=["log", "symlog"],
)
def test_a_norm_sets_the_scale(solution, norm):
    mesh, sol = solution
    style = get_patch_style("matplotlib")
    style.mesh.norm = norm
    drawn = draw(mesh, sol, style)
    assert len(drawn) == len(mesh.blocks)
    for c in drawn:
        assert type(c.norm) is type(norm)
        assert (c.norm.vmin, c.norm.vmax) == (norm.vmin, norm.vmax)
    assert style.mesh.vmin is None and style.mesh.vmax is None


def test_open_norm_limits_come_from_the_field(solution):
    """A LogNorm() without limits gets one range over every patch, from the field's
    positive values; the caller's norm stays open."""
    mesh, sol = solution
    style = get_patch_style("matplotlib")
    norm = colors.LogNorm()
    style.mesh.norm = norm
    drawn = draw(mesh, sol, style)
    lo = min(
        sol.get_local_field(int(b.gid)).to_dense().min().item() for b in mesh.blocks
    )
    assert {(c.norm.vmin, c.norm.vmax) for c in drawn} == {(lo, drawn[0].norm.vmax)}
    assert drawn[0].norm.vmax <= 1.0
    assert style.mesh.norm is norm and norm.vmin is None and norm.vmax is None


def test_log_norm_draws_non_positive_values(solution):
    """Values <= 0 under a LogNorm are raised to its vmin, not masked (blank)."""
    mesh, _ = solution
    sol = IGATransportSolution.create(mesh, quadrature(2, 2), quarter_circle(1)[1])
    for block in mesh.blocks:
        sizes = list(block.ctrlpts_sizes)[:-1]
        field = torch.linspace(-0.5, 1.0, torch.Size(sizes).numel()).reshape(sizes)
        sol.add_local_patch(int(block.gid), State(DenseEngine(field.contiguous())))
    style = get_patch_style("matplotlib")
    style.mesh.norm = colors.LogNorm(vmin=1e-3, vmax=1.0)
    for c in draw(mesh, sol, style):
        values = np.ma.asarray(c.get_array())
        assert not np.ma.is_masked(c.norm(values))
        assert values.min() >= 1e-3
