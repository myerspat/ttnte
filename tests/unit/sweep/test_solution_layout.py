"""TransportSolution with laid-out fields: per patch in any layout, or one global
State over every local patch (the sweep solvers' low-rank form). Every
post-processing result must equal the one from the sweep's own fixed-order
solution of the same flux."""

import pytest
import torch

from ttnte import mpi_context
from ttnte.driver import IGATransportSolution
from ttnte.linalg import DenseEngine, State, TTEngine
from ttnte.sweep import SweepConfig
from ttnte.tensor import Dimension, Layout

from .problems import boxes, driver, quadrature, quarter_circle

D = Dimension


def make_solved(problem: str, num_groups: int):
    """A converged 2-D sweep with its angular flux, its fixed-order solution, and the
    dense flux per patch as (directions, groups, dofs)."""
    if mpi_context.world_size > 1:
        pytest.skip("one rank")
    torch.set_default_dtype(torch.float64)
    if problem == "boxes":
        mesh, xs = boxes(2, num_groups)
    else:
        mesh, xs = quarter_circle(num_groups)
    qset = quadrature(2, 2)
    sw = driver(2, mesh, xs)
    sw.setup(qset, SweepConfig(tol=1e-10, store_angular_flux=True, verbose=False), {})
    sw.solve_fixed_source()
    reference = sw.build_solution()
    gids = reference.local_gids()
    psi, canonical, modes = {}, {}, None
    for gid in gids:
        p = sw.get_dense_angular_flux(gid)  # (n_polar, n_azimuthal, *ctrlpts, G)
        canonical[gid] = p.clone()
        modes = list(p.shape[:2])
        G = p.shape[-1]
        psi[gid] = p.reshape(modes[0] * modes[1], -1, G).transpose(1, 2)
    return dict(
        mesh=mesh,
        xs=xs,
        qset=qset,
        ref=reference,
        gids=gids,
        psi=psi,
        canonical=canonical,
        modes=modes,
    )


@pytest.fixture(scope="module", params=["boxes", "quarter_circle"])
def solved(request):
    """Two groups."""
    return make_solved(request.param, 2)


def sizes(s, n_space):
    n_p, n_a = s["modes"]
    G = next(iter(s["psi"].values())).shape[1]
    return {D.POLAR: n_p, D.AZIMUTHAL: n_a, D.ENERGY: G, D.SPACE: n_space}


def empty(s):
    return IGATransportSolution.create(s["mesh"], s["qset"], s["xs"])


def per_patch_dense(s):
    """Each patch as one dense core, layout polar,azimuthal,energy,space."""
    sol = empty(s)
    for gid in s["gids"]:
        f = s["psi"][gid]  # (D, G, N): polar-major directions, then energy, space
        layout = Layout("polar,azimuthal,energy,space").with_sizes(sizes(s, f.shape[2]))
        sol.add_local_patch(
            gid, State(TTEngine([f.reshape(1, -1, 1, 1)]), layout=layout)
        )
    return sol


def global_field(s, spec):
    """Every patch's flux in one global State in layout `spec`, exact (SVD)."""
    F = torch.cat([s["psi"][g] for g in s["gids"]], dim=2)  # (D, G, N_total)
    n_p, n_a = s["modes"]
    Dn, G, N = F.shape
    ranges, first = [], 0
    for g in s["gids"]:
        n = s["psi"][g].shape[2]
        ranges.append((g, first, n))
        first += n
    if spec == "polar,azimuthal|energy,space":  # Galerkin's C and X
        U, S, Vh = torch.linalg.svd(F.reshape(Dn, G * N), full_matrices=False)
        cores = [(U * S).reshape(1, Dn, 1, -1), Vh.reshape(-1, G * N, 1, 1)]
    elif spec == "polar|azimuthal,space,energy":  # the cross's polar|rest
        A = F.reshape(n_p, n_a, G, N).permute(0, 1, 3, 2).reshape(n_p, -1)
        U, S, Vh = torch.linalg.svd(A, full_matrices=False)
        cores = [(U * S).reshape(1, n_p, 1, -1), Vh.reshape(-1, n_a * N * G, 1, 1)]
    else:
        raise ValueError(spec)
    layout = Layout(spec).with_sizes(sizes(s, N))
    sol = empty(s)
    sol.set_global_field(State(TTEngine(cores), layout=layout), ranges)
    return sol


DENSE_SPEC = "polar,azimuthal|energy|space"


def dense_engine_patches(s):
    """Each patch as a DenseEngine, axes (directions, groups, dofs)."""
    sol = empty(s)
    for gid in s["gids"]:
        f = s["psi"][gid]
        layout = Layout(DENSE_SPEC).with_sizes(sizes(s, f.shape[2]))
        sol.add_local_patch(gid, State(DenseEngine(f.contiguous()), layout=layout))
    return sol


def dense_engine_global(s):
    """One DenseEngine over every patch, axes (directions, groups, dofs)."""
    F = torch.cat([s["psi"][g] for g in s["gids"]], dim=2).contiguous()
    ranges, first = [], 0
    for g in s["gids"]:
        n = s["psi"][g].shape[2]
        ranges.append((g, first, n))
        first += n
    layout = Layout(DENSE_SPEC).with_sizes(sizes(s, F.shape[2]))
    sol = empty(s)
    sol.set_global_field(State(DenseEngine(F), layout=layout), ranges)
    return sol


def fixed_order_dense(s):
    """Each patch dense in ttnte's fixed order, no layout (the sweep's own
    array: polar, azimuthal, *ctrlpts, energy)."""
    sol = empty(s)
    for gid in s["gids"]:
        sol.add_local_patch(gid, State(DenseEngine(s["canonical"][gid].contiguous())))
    return sol


def laid_out(s):
    return {
        "per-patch dense": per_patch_dense(s),
        "global galerkin": global_field(s, "polar,azimuthal|energy,space"),
        "global cross": global_field(s, "polar|azimuthal,space,energy"),
        "per-patch dense engine": dense_engine_patches(s),
        "global dense engine": dense_engine_global(s),
        "fixed-order dense engine": fixed_order_dense(s),
    }


def flat(state):
    return state.to_dense().reshape(-1)


def close(a, b, tol=1e-12):
    """Equal to `tol` relative to b's largest entry (round-off of the SVD-built global
    fields is relative to the whole field, not to each entry)."""
    a, b = a.reshape(-1), b.reshape(-1)
    assert (a - b).abs().max() <= tol * b.abs().max(), (a - b).abs().max()


def test_patch_views_and_canonical_fields(solved):
    s = solved
    for name, sol in laid_out(s).items():
        assert sol.local_gids() == s["gids"]
        assert sol.is_global == name.startswith("global")
        for gid in s["gids"]:
            view = sol.get_local_field(gid)
            assert view.is_dense == ("engine" in name)
            if view.layout is not None:
                got = view.to_dense([D.POLAR, D.AZIMUTHAL, D.ENERGY, D.SPACE])
                close(got, s["psi"][gid])
            # A dense field stays dense in the fixed order too
            assert sol.get_canonical_field(gid).is_dense == ("engine" in name)
            close(
                flat(sol.get_canonical_field(gid)),
                flat(s["ref"].get_canonical_field(gid)),
            )


def test_scalar_flux_and_group_selection(solved):
    s = solved
    phi_ref = s["ref"].compute_scalar_flux()
    g1_ref = s["ref"].select_group(1)
    for name, sol in laid_out(s).items():
        phi = sol.compute_scalar_flux()
        g1 = sol.select_group(1)
        # A global field stays global
        assert phi.is_global == sol.is_global and g1.is_global == sol.is_global
        for gid in s["gids"]:
            close(
                flat(phi.get_canonical_field(gid)),
                flat(phi_ref.get_canonical_field(gid)),
            )
            close(
                flat(g1.get_canonical_field(gid)), flat(g1_ref.get_canonical_field(gid))
            )


def test_error_norms_against_the_fixed_order_solution(solved):
    """error_norm works on laid-out solutions in both directions, down to.

    round-off: the difference is TT-rounded before it is squared (unrounded,
    the square's a^2 - 2ab + b^2 cancelled to a floor of ~sqrt(eps): 3e-9 for
    the reference against itself).
    """
    s = solved
    phi_ref = s["ref"].compute_scalar_flux()
    assert s["ref"].error_norm(s["ref"]).max() < 1e-14
    for name, sol in laid_out(s).items():
        assert sol.error_norm(s["ref"]).max() < 1e-13, name
        assert s["ref"].error_norm(sol).max() < 1e-13, name
        assert sol.compute_scalar_flux().error_norm(phi_ref).max() < 1e-13, name


@pytest.mark.parametrize("delta", [1e-12, 1e-6, 1e-2])
def test_error_norm_resolves_known_differences(solved, delta):
    """A flux scaled by (1 + delta) is delta away from the reference in every group,
    from 1e-12 (below the old sqrt(eps) floor) to 1e-2."""
    s = solved
    scaled = dict(s, psi={g: (1 + delta) * f for g, f in s["psi"].items()})
    err = per_patch_dense(scaled).error_norm(s["ref"])
    # atol: error_norm's own floor (~1e-15, test_error_norms_against_the_fixed_order
    # _solution); at delta = 1e-12 a relative 1e-3 alone would ask for less
    torch.testing.assert_close(err, torch.full_like(err, delta), rtol=1e-3, atol=5e-15)


def test_balance_and_mesh_average(solved):
    s = solved
    ref_balance = s["ref"].global_balance()
    # Two groups: the balance closes (it used to fail for G > 1, with a (G, G)
    # absorption from Material.finalize())
    b = ref_balance
    gain = b.fixed_source + b.scatter_in + b.fission_source
    loss = b.absorption + b.scatter_out + b.leakage
    assert ((gain - loss).abs().sum() / b.fixed_source.sum()).item() < 1e-6
    ref_avg = s["ref"].compute_scalar_flux().regular_mesh_average([4, 4], [3, 3])
    for name, sol in laid_out(s).items():
        b = sol.global_balance()
        for term in ("fixed_source", "absorption", "leakage", "scatter_in"):
            torch.testing.assert_close(
                getattr(b, term), getattr(ref_balance, term), rtol=1e-10, atol=1e-12
            )
        avg = sol.compute_scalar_flux().regular_mesh_average([4, 4], [3, 3])
        torch.testing.assert_close(avg, ref_avg, rtol=1e-10, atol=1e-12)


def test_global_field_is_validated(solved):
    s = solved
    sol = global_field(s, "polar|azimuthal,space,energy")
    field = sol.global_field
    gid = s["gids"][0]
    n = s["psi"][gid].shape[2]
    with pytest.raises(RuntimeError, match="global field"):
        sol.add_local_patch(gid, field)
    with pytest.raises(RuntimeError, match="overlap"):
        empty(s).set_global_field(field, [(gid, 0, n), (s["gids"][1], n - 1, n)])
    with pytest.raises(RuntimeError, match="Bad or repeated"):
        empty(s).set_global_field(field, [(gid, 0, 10**9)])
    no_space = State(
        TTEngine([torch.ones(1, 2, 1, 1)]),
        layout=Layout("energy").with_sizes({D.ENERGY: 2}),
    )
    with pytest.raises(RuntimeError, match="space"):
        empty(s).set_global_field(no_space, [])
    with pytest.raises(RuntimeError, match="not local"):
        sol.get_local_field(10**6)
