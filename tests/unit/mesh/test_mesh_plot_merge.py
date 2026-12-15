"""IGAMesh.plot with PyVista in 3-D: per-label opacity (style.mesh.opacity as a dict)
and style.merge, which draws the patches sharing a label as one surface without the
faces they share."""

import numpy as np
import pytest
import pyvista as pv
import torch
from igakit import cad

from ttnte import mpi_context
from ttnte.cad import Patch
from ttnte.mesh import IGAMesh
from ttnte.visualization.style import get_patch_style

from ..sweep.problems import multigroup_xs

pv.OFF_SCREEN = True


def box(x0, x1, fill, resolution_elements=1):
    """The box [x0, x1] x [0, 1] x [0, 1] as one trilinear patch."""
    points = np.empty((2, 2, 2, 3))
    for i, x in enumerate((x0, x1)):
        for j, y in enumerate((0.0, 1.0)):
            for k, z in enumerate((0.0, 1.0)):
                points[i, j, k] = (x, y, z)
    return Patch.from_igakit(
        cad.refine(cad.trilinear(points), resolution_elements, 1),
        device=torch.device("cpu"),
        dtype=torch.float64,
        fill=fill.label,
    )


@pytest.fixture(scope="module")
def mesh():
    """Three unit boxes along x: material A, A, B."""
    if mpi_context.world_size > 1:
        pytest.skip("one rank")
    torch.set_default_dtype(torch.float64)
    fills, _ = multigroup_xs(1)
    m = IGAMesh(mpi_context)
    for k, fill in enumerate([fills[0], fills[0], fills[1]]):
        m.add_block(box(float(k), float(k + 1), fill))
    labels = [fills[0].label.to_string(), fills[1].label.to_string()]
    return m, labels


def draw(mesh, style, resolution=2):
    plotter = pv.Plotter(off_screen=True)
    _, actors = mesh.plot(
        resolution=resolution, backend="pyvista", style=style, plotter=plotter
    )
    return plotter, actors


def test_merge_draws_one_surface_per_label(mesh):
    m, (a, b) = mesh
    style = get_patch_style("pyvista")
    style.merge = True
    style.mesh.cmap = {a: "red", b: "blue"}
    plotter, actors = draw(m, style)
    assert len(actors) == 2
    faces = sorted(int(act.patch.mapper.dataset.n_cells) for act in actors)
    # A: two boxes sharing one face -> 2 * 6 - 2 = 10 outer faces; B: 6
    assert faces == [6, 10]
    plotter.close()


def test_merge_removes_shared_faces_at_any_resolution(mesh):
    m, (a, b) = mesh
    style = get_patch_style("pyvista")
    style.merge = True
    plotter, actors = draw(m, style, resolution=4)
    # 3 x 3 cells per patch face: A's 2 x 1 x 1 box has 10 faces of 9 quads
    faces = sorted(int(act.patch.mapper.dataset.n_cells) for act in actors)
    assert faces == [6 * 9, 10 * 9]
    plotter.close()


def test_opacity_dict_per_label_merged(mesh):
    m, (a, b) = mesh
    style = get_patch_style("pyvista")
    style.merge = True
    opacity = {a: 0.2}  # b missing: opaque
    style.mesh.opacity = opacity
    style.mesh.cmap = {a: "red", b: "blue"}
    plotter, actors = draw(m, style)
    by_faces = {
        int(act.patch.mapper.dataset.n_cells): act.patch.prop.opacity for act in actors
    }
    assert by_faces[10] == pytest.approx(0.2)
    assert by_faces[6] == pytest.approx(1.0)
    # The caller's style is restored
    assert style.mesh.opacity is opacity
    plotter.close()


def test_opacity_dict_per_patch_without_merge(mesh):
    m, (a, b) = mesh
    style = get_patch_style("pyvista")
    style.mesh.opacity = {a: 0.3, b: 0.7}
    plotter, actors = draw(m, style)
    assert len(actors) == 3  # one actor per patch
    assert [act.patch.prop.opacity for act in actors] == pytest.approx([0.3, 0.3, 0.7])
    plotter.close()


def test_merge_keeps_label_colors(mesh):
    m, (a, b) = mesh
    style = get_patch_style("pyvista")
    style.merge = True
    style.mesh.cmap = {a: "red", b: "blue"}
    plotter, actors = draw(m, style)
    colors = {
        int(act.patch.mapper.dataset.n_cells): tuple(act.patch.prop.color.float_rgb)
        for act in actors
    }
    assert colors[10] == pytest.approx((1.0, 0.0, 0.0))
    assert colors[6] == pytest.approx((0.0, 0.0, 1.0))
    plotter.close()
