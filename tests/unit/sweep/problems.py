"""Small multigroup, multi-patch problems in 1, 2 and 3 dimensions, with vacuum or
reflective boundaries, shared by the fiber-sweep and cross tests."""

import sys
from pathlib import Path

import torch
from igakit import cad

from ttnte import mpi_context
from ttnte.cad import Patch
from ttnte.math import ProductQuadrature, QuadratureSet1D
from ttnte.mesh import IGAMesh
from ttnte.physics import BCPlane, BoundaryType, FixedSource
from ttnte.sweep import IGASweepDriver1D, IGASweepDriver2D, IGASweepDriver3D
from ttnte.xs import Material, Server

sys.path.insert(0, str(Path(__file__).parents[2] / "regression" / "single_patch"))
from test_eighth_sphere import create_solid_octant_sphere  # noqa: E402

CPU = torch.device("cpu")
DRIVERS = {1: IGASweepDriver1D, 2: IGASweepDriver2D, 3: IGASweepDriver3D}


def multigroup_xs(num_groups, fissile=False):
    """A scattering (optionally fissile) fuel and a moderator with downscatter and weak
    upscatter, scattering ratio below one.

    The transfer is built from source to sink and stored [to, from], ttnte's
    order (group g's equation gets sum_h S[g, h] phi_h).
    """
    G = num_groups
    g = torch.arange(G, dtype=torch.float64)
    materials = []
    server = Server()
    for name, base, ratio in [("Fuel", 1.0, 0.7), ("Moderator", 0.6, 0.9)]:
        m = Material(name)
        total = base * (1.0 + 0.15 * g)
        m.total = total
        scatter = torch.zeros(1, G, G, dtype=torch.float64)
        for src in range(G):
            out = ratio * total[src]
            for dst in range(G):
                if dst >= src:
                    scatter[0, src, dst] = 0.6 ** (dst - src)
                elif dst == src - 1:
                    scatter[0, src, dst] = 0.05
            scatter[0, src] *= out / scatter[0, src].sum()
        # Built [from, to] (row src sums to its out-scatter); stored [to, from]
        m.scatter_gtg = scatter.transpose(1, 2).contiguous()
        if fissile and name == "Fuel":
            chi = torch.exp(-g)
            m.chi = chi / chi.sum()
            m.nu_fission = 0.4 * total
            m.fission = m.nu_fission / 2.5
            m.absorption = total - scatter[0].sum(1)
        m.finalize()
        server.add_material(m)
        materials.append(m)
    server.finalize()
    return materials, server


def quadrature(num_dim, n=2):
    if num_dim == 1:
        qset = QuadratureSet1D.gauss_legendre(2 * n)
    else:
        qset = ProductQuadrature.gauss_legendre_chebyshev(n, n, num_dim)
    qset.to_(CPU, torch.float64)
    return qset


def _source(num_groups):
    return FixedSource(
        isotropic_strength=torch.linspace(1.0, 0.2, num_groups, dtype=torch.float64)
    )


def _finish(mesh, num_dim, reflective):
    mesh.connect()
    if reflective:
        planes = [
            BCPlane(x_min=True),
            BCPlane(x_min=True, y_min=True),
            BCPlane(x_min=True, y_min=True, z_min=True),
        ][num_dim - 1]
        mesh.set_axis_aligned_conditions(planes, BoundaryType.REFLECTIVE, tol=1e-6)
    mesh.finalize()
    return mesh


def slab(num_groups, reflective=False, fissile=False, xs_factory=None):
    """Three patches on [0, 3]: fuel with a source, then moderator twice."""
    fills, xs = (xs_factory or multigroup_xs)(num_groups, fissile)
    mesh = IGAMesh(mpi_context)
    for k, (x0, x1) in enumerate([(0.0, 1.0), (1.0, 2.0), (2.0, 3.0)]):
        patch = Patch.from_igakit(
            cad.refine(cad.line((x0, 0), (x1, 0)), 3, 2),
            device=CPU,
            dtype=torch.float64,
            fill=fills[0 if k == 0 else 1].label,
        )
        if k == 0 and not fissile:
            patch.source = _source(num_groups)
        mesh.add_block(patch)
    return _finish(mesh, 1, reflective), xs


def quarter_circle(
    num_groups, reflective=False, fissile=False, factor=2, split=False, xs_factory=None
):
    """Four curved patches (the mc27 shielded quarter circle, multigroup), optionally
    split into their Bezier elements (FDG: the upwind graph has cycles)."""
    fills, xs = (xs_factory or multigroup_xs)(num_groups, fissile)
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
            fill=fills[0 if k < 2 else 1].label,
        )
        if k < 2 and not fissile:
            patch.source = _source(num_groups)
        for block in patch.split_elements() if split else [patch]:
            mesh.add_block(block)
    return _finish(mesh, 2, reflective), xs


def octant_sphere(
    num_groups, reflective=False, fissile=False, split=True, xs_factory=None
):
    """A solid octant sphere, split into its Bezier elements (several units)."""
    fills, xs = (xs_factory or multigroup_xs)(num_groups, fissile)
    patch = Patch.from_igakit(
        cad.refine(create_solid_octant_sphere(2.0), 1, 2),
        device=CPU,
        dtype=torch.float64,
        fill=fills[0].label,
    )
    if not fissile:
        patch.source = _source(num_groups)
    mesh = IGAMesh(mpi_context)
    for block in patch.split_elements() if split else [patch]:
        mesh.add_block(block)
    return _finish(mesh, 3, reflective), xs


def boxes(num_dim, num_groups, reflective=False, fissile=False, xs_factory=None):
    """Axis-aligned rectangular patches (Kronecker-sum operators): a fueled corner box
    and moderator boxes, 2 x 2 in 2-D and 2 x 1 x 2 in 3-D."""
    if num_dim == 1:
        return slab(num_groups, reflective, fissile, xs_factory)
    import numpy as np

    fills, xs = (xs_factory or multigroup_xs)(num_groups, fissile)
    mesh = IGAMesh(mpi_context)
    counts = [2, 2] if num_dim == 2 else [2, 1, 2]
    sizes = [1.0, 1.5, 1.2][:num_dim]
    for index in np.ndindex(*counts):
        lo = [i * h for i, h in zip(index, sizes)]
        hi = [(i + 1) * h for i, h in zip(index, sizes)]
        corners = np.zeros((2,) * num_dim + (3,))
        for c in np.ndindex(*(2,) * num_dim):
            corners[c][:num_dim] = [hi[k] if c[k] else lo[k] for k in range(num_dim)]
        shape = cad.bilinear(corners) if num_dim == 2 else cad.trilinear(corners)
        patch = Patch.from_igakit(
            cad.refine(shape, 3, 2),
            device=CPU,
            dtype=torch.float64,
            fill=fills[0 if sum(index) == 0 else 1].label,
        )
        if sum(index) == 0 and not fissile:
            patch.source = _source(num_groups)
        mesh.add_block(patch)
    return _finish(mesh, num_dim, reflective), xs


BUILDERS = {1: slab, 2: quarter_circle, 3: octant_sphere}


def driver(num_dim, mesh, xs):
    return DRIVERS[num_dim](mesh, xs, mpi_context)


# Every builder takes xs_factory(num_groups, fissile) -> (materials, server): the
# cross sections in place of multigroup_xs (e.g. anisotropic scattering)


def rel(a, b):
    """Relative L2 error ||a - b|| / ||b||."""
    return ((a - b).norm() / b.norm()).item()


def mid_solve(mesh, xs, num_dim, n=2, **kw):
    """A sweeper mid-solve: a few source iterations at an unreachable tolerance, so
    the sources and lagged traces are nonzero and not converged."""
    from ttnte.sweep import SweepConfig

    sw = driver(num_dim, mesh, xs)
    sw.setup(
        quadrature(num_dim, n), SweepConfig(tol=1e-14, max_iter=3, verbose=False, **kw)
    )
    sw.solve_fixed_source()
    return sw


def mixed_basis(sw, groups, rank=5, seed=0):
    """A basis of group-set fluxes: two swept fibers (realistic) and random vectors
    (every dof exercised)."""
    nd = sw.ordinates.shape[0]
    dirs = list(range(0, nd, max(1, nd // 3)))[:2]
    fibers = sw.sweep_fibers([(dirs, groups)]).reshape(len(dirs), len(groups), -1)
    gen = torch.Generator().manual_seed(seed)
    noise = torch.randn(rank - len(dirs), len(groups), sw.fiber_length, generator=gen)
    return torch.cat([fibers, noise])


def scalar_flux(sw):
    """The local patches' scalar flux, concatenated."""
    parts = [sw.get_scalar_flux(g).flatten() for g in sw.local_gids]
    return torch.cat(parts) if parts else torch.zeros(0, dtype=torch.float64)
