from itertools import product

import pytest
import torch
import numpy as np
from igakit.cad import refine, line

from ttnte.cad.surfaces import circle
from ttnte.cad import Patch, BSplineBasis
from ttnte.physics import BoundaryType

test_params = [
    ("cpu", torch.float32),
    ("cpu", torch.float64),
    # ("cuda", torch.float32),
    # ("cuda", torch.float64),
]


def _expected_local_basis(patch, coords):
    basis_values = []
    spans = []

    for axis, values in enumerate(coords):
        basis = patch.basis[axis]
        axis_spans = basis.find_spans(values)
        spans.append(axis_spans)
        basis_values.append(basis.evaluate(values, axis_spans))

    result = torch.einsum("ip,jq->ijpq", basis_values[0], basis_values[1])

    if patch.is_rational():
        degree_u = patch.basis[0].degree
        degree_v = patch.basis[1].degree
        weights = patch.weights
        local_weights = torch.stack(
            [
                torch.stack(
                    [
                        weights[
                            spans[0][i] - degree_u : spans[0][i] + 1,
                            spans[1][j] - degree_v : spans[1][j] + 1,
                        ]
                        for j in range(coords[1].numel())
                    ],
                    dim=0,
                )
                for i in range(coords[0].numel())
            ],
            dim=0,
        )
        result = result * local_weights
        result = result / result.sum(dim=(-2, -1), keepdim=True)

    return result


@pytest.mark.parametrize("device, dtype", test_params)
def test_patch(device, dtype):
    # Skip if GPU is requested but not available
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    # Create test circle
    c_exact = refine(circle(2), factor=[3, 1], degree=[2, 3])

    # Control points and weights
    ctrlpts = torch.tensor(
        c_exact.control[..., :-1] / c_exact.control[..., [-1]],
        device=device,
        dtype=dtype,
    )
    weights = torch.tensor(c_exact.control[..., -1], device=device, dtype=dtype)
    device = ctrlpts.device
    dtype = ctrlpts.dtype

    # Create NURBS
    c = Patch.from_igakit(c_exact, device=device, dtype=dtype)

    # Checks
    assert c.is_finalized() == True
    assert c.is_rational() == True
    assert c.device == device
    assert c.dtype == dtype
    torch.testing.assert_close(c.ctrlpts, ctrlpts[..., :-1])
    torch.testing.assert_close(c.weights, weights)

    for i, b in enumerate(c.basis):
        assert b.degree == c_exact.degree[i]
        torch.testing.assert_close(
            b.knotvector, torch.tensor(c_exact.knots[i], device=device, dtype=dtype)
        )

    for i, dim, is_upper in zip([0, 1, 2, 3], [0, 0, 1, 1], [False, True, False, True]):
        binfo = c.get_boundary_info(dim, is_upper)
        assert binfo.fid == i
        assert binfo.type == BoundaryType.UNKNOWN
        assert binfo.connections == []

    # Test evaluate
    u = np.linspace(0, 1, 5)
    v = np.linspace(0, 1, 5)
    local_coords = np.stack(
        [x.flatten() for x in np.meshgrid(u, v, indexing="ij")], axis=-1
    )

    torch.testing.assert_close(
        # Actual
        c.evaluate(
            torch.tensor(local_coords, device=device, dtype=dtype),
        ),
        # Expected
        torch.tensor(
            c_exact(u, v)[..., :-1].reshape((-1, 2)), device=device, dtype=dtype
        ),
    )
    torch.testing.assert_close(
        # Actual
        c.evaluate(
            [
                torch.tensor(u, device=device, dtype=dtype),
                torch.tensor(v, device=device, dtype=dtype),
            ],
        ),
        # Expected
        torch.tensor(c_exact(u, v)[..., :-1], device=device, dtype=dtype),
    )


@pytest.mark.parametrize("device, dtype", test_params)
def test_patch_evaluate_all_basis(device, dtype):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    atol = 1e-3 if dtype == torch.float32 else 5e-12
    rtol = 1e-3 if dtype == torch.float32 else 5e-12

    # ======================================================
    # Test the partition of unity
    c_exact = refine(circle(2), factor=[3, 1], degree=[2, 3])
    c_exact = c_exact.insert(0, c_exact.knots[0][4], 1)

    # Create NURBS
    c = Patch.from_igakit(c_exact, device=device, dtype=dtype)

    u = torch.linspace(0, 1, 4, device=device, dtype=dtype)
    v = torch.linspace(0, 1, 3, device=device, dtype=dtype)

    actual = c.evaluate_all_basis([u, v], 3, True)
    assert actual.shape == (4, 3, 3, 4, 6, 4)

    actual = torch.sum(actual, (-2, -1))

    for i, j in product(range(3), range(4)):
        actual_ij = actual[..., i, j]

        if i == 0 and j == 0:
            torch.testing.assert_close(
                actual_ij, torch.ones_like(actual_ij), atol=atol, rtol=rtol
            )
        else:
            torch.testing.assert_close(
                actual_ij, torch.zeros_like(actual_ij), atol=atol, rtol=rtol
            )

    # Case when we don't want cross derivatives
    actual = c.evaluate_all_basis([u, v], 3, False)

    # K_flat = 1 (zeroth) + min(3, degree_u) + min(3, degree_v)
    # Degree of u is 2 -> min(3, 2) = 2 pure u derivatives
    # Degree of v is 3 -> min(3, 3) = 3 pure v derivatives
    # K_flat = 1 + 2 + 3 = 6
    assert actual.shape == (4, 3, 6, 6, 4)

    actual = torch.sum(actual, (-2, -1))

    for k in range(6):
        actual_k = actual[..., k]

        if k == 0:  # Zeroth derivative should sum to 1
            torch.testing.assert_close(
                actual_k, torch.ones_like(actual_k), atol=atol, rtol=rtol
            )
        else:  # All pure higher-order derivatives should sum to 0
            torch.testing.assert_close(
                actual_k, torch.zeros_like(actual_k), atol=atol, rtol=rtol
            )

    # ======================================================
    # Test analytic B-spline example

    # Create test B-Splines
    basis = [
        BSplineBasis(torch.tensor([0, 0, 1, 1], device=device, dtype=dtype), 1),
        BSplineBasis(torch.tensor([0, 0, 0, 1, 1, 1], device=device, dtype=dtype), 2),
    ]
    ctrlpts = torch.cat(
        [
            ctrl.unsqueeze(-1)
            for ctrl in torch.meshgrid(
                torch.linspace(0, 1, 2), torch.linspace(0, 1, 3), indexing="ij"
            )
        ],
        -1,
    ).to(device, dtype)
    c = Patch(ctrlpts, basis, False)
    c.finalize()

    # Test points
    u = torch.linspace(0, 1, 4, device=device, dtype=dtype)
    v = torch.linspace(0, 1, 5, device=device, dtype=dtype)

    # Evaluate up to the 1st derivative (which gives us d^2/dudv)
    # Expected shape: (u_pts=4, v_pts=5, u_deriv=2, v_deriv=2, u_basis=2, v_basis=3)
    actual = c.evaluate_all_basis([u, v], 1, True)

    # U-direction (Degree 1)
    N_u = torch.stack([1.0 - u, u], dim=-1)  # Shape: (4, 2)
    dN_u = torch.stack([-torch.ones_like(u), torch.ones_like(u)], dim=-1)

    # V-direction (Degree 2)
    M_v = torch.stack(
        [(1.0 - v) ** 2, 2.0 * v * (1.0 - v), v**2], dim=-1
    )  # Shape: (5, 3)
    dM_v = torch.stack([2.0 * v - 2.0, 2.0 - 4.0 * v, 2.0 * v], dim=-1)

    # Updated to layout: (u_pts, v_pts, u_deriv, v_deriv, u_basis, v_basis)
    expected = torch.zeros((4, 5, 2, 2, 2, 3), device=device, dtype=dtype)

    # Reshape for broadcasting (this part stays exactly the same,
    # it creates the (4, 5, 2, 3) block we will inject into the slices)
    # U components: (4, 1, 2, 1) -> unsqueeze v_pts and v_basis dims
    # V components: (1, 5, 1, 3) -> unsqueeze u_pts and u_basis dims
    N_u_b = N_u.view(4, 1, 2, 1)
    dN_u_b = dN_u.view(4, 1, 2, 1)

    M_v_b = M_v.view(1, 5, 1, 3)
    dM_v_b = dM_v.view(1, 5, 1, 3)

    # Now assign to the proper derivative dimensions (middle dims 2 and 3)
    # Base values (0th deriv u, 0th deriv v)
    expected[:, :, 0, 0, :, :] = N_u_b * M_v_b

    # d/du (1st deriv u, 0th deriv v)
    expected[:, :, 1, 0, :, :] = dN_u_b * M_v_b

    # d/dv (0th deriv u, 1st deriv v)
    expected[:, :, 0, 1, :, :] = N_u_b * dM_v_b

    # d^2 / dudv (1st deriv u, 1st deriv v) -- THE CROSS DERIVATIVE!
    expected[:, :, 1, 1, :, :] = dN_u_b * dM_v_b

    # Tight tolerance because this is a non-rational pure polynomial
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)

    # Case when we want no cross derivatives
    # Evaluate up to the 1st derivative
    actual = c.evaluate_all_basis([u, v], 1, False)

    # Orders are min(1, 1) = 1 for u, and min(1, 2) = 1 for v.
    # K_flat = 1 (base) + 1 (u) + 1 (v) = 3
    # Expected shape: (u_pts=4, v_pts=5, K_flat=3, u_basis=2, v_basis=3)
    assert actual.shape == (4, 5, 3, 2, 3)

    # U-direction (Degree 1)
    N_u = torch.stack([1.0 - u, u], dim=-1)  # Shape: (4, 2)
    dN_u = torch.stack([-torch.ones_like(u), torch.ones_like(u)], dim=-1)

    # V-direction (Degree 2)
    M_v = torch.stack(
        [(1.0 - v) ** 2, 2.0 * v * (1.0 - v), v**2], dim=-1
    )  # Shape: (5, 3)
    dM_v = torch.stack([2.0 * v - 2.0, 2.0 - 4.0 * v, 2.0 * v], dim=-1)

    expected = torch.zeros((4, 5, 3, 2, 3), device=device, dtype=dtype)

    # Reshape for broadcasting
    N_u_b = N_u.view(4, 1, 2, 1)
    dN_u_b = dN_u.view(4, 1, 2, 1)

    M_v_b = M_v.view(1, 5, 1, 3)
    dM_v_b = dM_v.view(1, 5, 1, 3)

    # Now assign to the proper K_flat indices (dimension 2)

    # Index 0: Base values (0th deriv u, 0th deriv v)
    expected[:, :, 0, :, :] = N_u_b * M_v_b

    # Index 1: d/du (1st deriv u, 0th deriv v)
    expected[:, :, 1, :, :] = dN_u_b * M_v_b

    # Index 2: d/dv (0th deriv u, 1st deriv v)
    expected[:, :, 2, :, :] = N_u_b * dM_v_b

    # Tight tolerance because this is a non-rational pure polynomial
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)


@pytest.mark.parametrize("device, dtype", test_params)
def test_patch_evaluate_basis(device, dtype):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    c_exact = refine(circle(2), factor=[3, 1], degree=[2, 3])
    c_exact = c_exact.insert(0, c_exact.knots[0][4], 1)

    # Create NURBS
    c = Patch.from_igakit(c_exact, device=device, dtype=dtype)

    u = torch.linspace(0, 1, 4, device=device, dtype=dtype)
    v = torch.linspace(0, 1, 3, device=device, dtype=dtype)

    actual = c.evaluate_basis([u, v])
    expected = _expected_local_basis(c, [u, v])

    assert actual.shape == (
        u.numel(),
        v.numel(),
        c.basis[0].degree + 1,
        c.basis[1].degree + 1,
    )
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        actual.sum(dim=(-2, -1)), torch.ones_like(actual[..., 0, 0])
    )


@pytest.mark.parametrize("device, dtype", test_params)
def test_patch_evaluate_basis_checks(device, dtype):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    basis = [
        BSplineBasis(torch.tensor([0, 0, 0, 1, 1, 1], device=device, dtype=dtype), 2),
        BSplineBasis(torch.tensor([0, 0, 1, 1], device=device, dtype=dtype), 1),
    ]
    ctrlpts = torch.cat(
        [
            ctrl.unsqueeze(-1)
            for ctrl in torch.meshgrid(
                torch.linspace(0, 1, 3), torch.linspace(0, 1, 2), indexing="ij"
            )
        ],
        -1,
    ).to(device, dtype)
    patch = Patch(ctrlpts, basis)
    patch.finalize()

    with pytest.raises(RuntimeError, match="1D"):
        patch.evaluate_basis(
            [
                torch.zeros((2, 2), device=device, dtype=dtype),
                torch.zeros(2, device=device, dtype=dtype),
            ]
        )

    mismatch_dtype = torch.float64 if dtype == torch.float32 else torch.float32
    with pytest.raises(RuntimeError, match="same dtype and device"):
        patch.evaluate_basis(
            [
                torch.zeros(2, device=device, dtype=dtype),
                torch.zeros(2, device=device, dtype=mismatch_dtype),
            ]
        )


# =======================================
# Test Knot Refinement Methods
# =======================================

# =======================================
# Test Knot Insertion Methods


# Test Knot Insertion in First Parametric Dimension
@pytest.mark.parametrize("device, dtype", test_params)
def test_patch_knot_insert_dir0(device, dtype):
    """Non-in-place knot insertion along direction 0 preserves geometry."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    # Create circle to test insertion methods on
    c_exact = refine(circle(2), factor=[3, 1], degree=[2, 3])
    c = Patch.from_igakit(c_exact, device=device, dtype=dtype)

    new_knot = 0.25
    original_kv0 = torch.tensor(c_exact.knots[0], device=device, dtype=dtype)
    original_kv1 = torch.tensor(c_exact.knots[1], device=device, dtype=dtype)
    c_ref = c_exact.insert(0, new_knot, 1)

    new_knots = [
        torch.tensor([new_knot], device=device, dtype=dtype),
        torch.tensor([], device=device, dtype=dtype),
    ]
    c_inserted = c.knot_insert(new_knots)

    # Original patch is unchanged
    torch.testing.assert_close(c.basis[0].knotvector, original_kv0)

    # Knot vector updated correctly
    torch.testing.assert_close(
        c_inserted.basis[0].knotvector,
        torch.tensor(c_ref.knots[0], device=device, dtype=dtype),
    )
    # Direction 1 is unchanged
    torch.testing.assert_close(c_inserted.basis[1].knotvector, original_kv1)

    # Check geometry preservation
    u = torch.linspace(0, 1, 7, device=device, dtype=dtype)
    v = torch.linspace(0, 1, 7, device=device, dtype=dtype)
    torch.testing.assert_close(c.evaluate([u, v]), c_inserted.evaluate([u, v]))


# Test Knot Insertion in Second Parametric Dimension
@pytest.mark.parametrize("device, dtype", test_params)
def test_patch_knot_insert_dir1(device, dtype):
    """Non-in-place knot insertion along direction 1 preserves geometry."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    # Create circle to test insertion methods on
    c_exact = refine(circle(2), factor=[3, 1], degree=[2, 3])
    c = Patch.from_igakit(c_exact, device=device, dtype=dtype)

    new_knot = 0.6
    c_ref = c_exact.insert(1, new_knot, 1)

    new_knots = [
        torch.tensor([], device=device, dtype=dtype),
        torch.tensor([new_knot], device=device, dtype=dtype),
    ]
    c_inserted = c.knot_insert(new_knots)

    # Direction 1 is unchanged
    torch.testing.assert_close(
        c_inserted.basis[1].knotvector,
        torch.tensor(c_ref.knots[1], device=device, dtype=dtype),
    )

    # Check geometry preservation
    u = torch.linspace(0, 1, 7, device=device, dtype=dtype)
    v = torch.linspace(0, 1, 7, device=device, dtype=dtype)
    torch.testing.assert_close(c.evaluate([u, v]), c_inserted.evaluate([u, v]))


# Test Multiple Insertion of The Same Knots
@pytest.mark.parametrize("device, dtype", test_params)
def test_patch_knot_insert_reps(device, dtype):
    """Reps > 1 inserts the same knots multiple times."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    # Create circle to test insertion methods on
    c_exact = refine(circle(2), factor=[3, 1], degree=[2, 3])
    c = Patch.from_igakit(c_exact, device=device, dtype=dtype)

    new_knot = 0.25
    reps = 2
    # igakit reference: insert the same knot `reps` times
    c_ref = c_exact
    for _ in range(reps):
        c_ref = c_ref.insert(0, new_knot, 1)

    new_knots = [
        torch.tensor([new_knot], device=device, dtype=dtype),
        torch.tensor([], device=device, dtype=dtype),
    ]
    c_inserted = c.knot_insert(new_knots, reps=reps)

    # Knots in first dimension and control points match igakit reference
    torch.testing.assert_close(
        c_inserted.basis[0].knotvector,
        torch.tensor(c_ref.knots[0], device=device, dtype=dtype),
    )

    # Check geometry preservation
    u = torch.linspace(0, 1, 7, device=device, dtype=dtype)
    v = torch.linspace(0, 1, 7, device=device, dtype=dtype)
    torch.testing.assert_close(c.evaluate([u, v]), c_inserted.evaluate([u, v]))


# Test Knot Insertion In-Place Method
@pytest.mark.parametrize("device, dtype", test_params)
def test_patch_knot_insert_inplace(device, dtype):
    """In-place knot insertion matches the non-in-place result."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    # Create circle to test insertion methods on
    c_exact = refine(circle(2), factor=[3, 1], degree=[2, 3])

    new_knots = [
        torch.tensor([0.25], device=device, dtype=dtype),
        torch.tensor([], device=device, dtype=dtype),
    ]

    c_out_of_place = Patch.from_igakit(c_exact, device=device, dtype=dtype)
    c_inplace = Patch.from_igakit(c_exact, device=device, dtype=dtype)

    result = c_out_of_place.knot_insert(new_knots)
    c_inplace.knot_insert_(new_knots)

    # First Dimension knot vectors match igakit reference
    torch.testing.assert_close(
        c_inplace.basis[0].knotvector,
        result.basis[0].knotvector,
    )

    # Check geometry preservation
    u = torch.linspace(0, 1, 7, device=device, dtype=dtype)
    v = torch.linspace(0, 1, 7, device=device, dtype=dtype)
    torch.testing.assert_close(
        c_inplace.evaluate([u, v]),
        result.evaluate([u, v]),
    )


def _rational_2d_patch(device, dtype):
    rc = 4.279960
    return Patch.from_igakit(
        refine(circle(rc), 10, 4), device=torch.device(device), dtype=dtype
    )


def _bspline_1d_patch(device, dtype):
    return Patch.from_igakit(
        refine(line((0, 0), (3, 1)), 6, 3), device=torch.device(device), dtype=dtype
    )


def _bspline_2d_patch(device, dtype):
    nu, nv, p = 6, 5, 2
    kv_u = torch.cat([torch.zeros(p), torch.linspace(0, 1, nu - p + 1), torch.ones(p)])
    kv_v = torch.cat([torch.zeros(p), torch.linspace(0, 1, nv - p + 1), torch.ones(p)])
    xs = torch.linspace(0, 3, nu)
    ys = torch.linspace(0, 2, nv)
    X, Y = torch.meshgrid(xs, ys, indexing="ij")
    Z = 0.3 * torch.sin(X) * torch.cos(Y)
    ctrlpts = torch.stack([X, Y, Z], dim=-1).to(device=device, dtype=dtype)

    patch = Patch(
        ctrlpts,
        [
            BSplineBasis(kv_u.to(device=device, dtype=dtype), p),
            BSplineBasis(kv_v.to(device=device, dtype=dtype), p),
        ],
        is_rational=False,
    )
    patch.finalize()
    return patch


def _tols(dtype):
    """(atol, rtol, inverse_map tol) scaled for the dtype's native precision."""
    if dtype == torch.float32:
        return 1e-4, 1e-4, 1e-4
    return 1e-8, 1e-8, 1e-8


def _check_jacobian(patch, ndim, device, dtype):
    atol, rtol, _ = _tols(dtype)
    torch.manual_seed(0)
    n = 6
    u = torch.rand(n, ndim, device=device, dtype=dtype) * 0.8 + 0.1

    # evaluate(coords, 0) must agree with the existing evaluate(coords).
    torch.testing.assert_close(
        patch.evaluate(u), patch.evaluate(u, 0), atol=atol, rtol=rtol
    )

    jac_batch = patch.evaluate_jacobian(u)
    assert jac_batch.shape[0] == n

    # Cross-check against the tensor-product evaluate_all_jacobian() per point.
    for i in range(n):
        pt = [u[i, d : d + 1] for d in range(ndim)]
        jac_grid = patch.evaluate_all_jacobian(pt).reshape(jac_batch.shape[1:])
        torch.testing.assert_close(jac_batch[i], jac_grid, atol=atol, rtol=rtol)

    # Cross-check against a central finite difference (float32 forward-mode
    # finite differences are inherently noisier, so use a looser tolerance
    # than the analytic-vs-analytic checks above).
    eps = 1e-6 if dtype == torch.float64 else 1e-3
    fd_atol = atol if dtype == torch.float64 else 1e-2
    fd_jac = torch.zeros_like(jac_batch)
    for d in range(ndim):
        up = u.clone()
        up[:, d] += eps
        um = u.clone()
        um[:, d] -= eps
        fd_jac[:, :, d] = (patch.evaluate(up) - patch.evaluate(um)) / (2 * eps)
    torch.testing.assert_close(jac_batch, fd_jac, atol=fd_atol, rtol=fd_atol)


@pytest.mark.parametrize("device, dtype", test_params)
def test_evaluate_jacobian_rational_2d(device, dtype):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    patch = _rational_2d_patch(device, dtype)
    assert patch.is_rational()
    _check_jacobian(patch, 2, device, dtype)


@pytest.mark.parametrize("device, dtype", test_params)
def test_evaluate_jacobian_bspline_1d(device, dtype):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    patch = _bspline_1d_patch(device, dtype)
    assert not patch.is_rational()
    _check_jacobian(patch, 1, device, dtype)


@pytest.mark.parametrize("device, dtype", test_params)
def test_evaluate_jacobian_bspline_2d(device, dtype):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    patch = _bspline_2d_patch(device, dtype)
    assert not patch.is_rational()
    _check_jacobian(patch, 2, device, dtype)


@pytest.mark.parametrize("device, dtype", test_params)
def test_inverse_map_round_trip(device, dtype):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    patch = _rational_2d_patch(device, dtype)
    torch.manual_seed(42)
    atol, rtol, tol = _tols(dtype)

    n = 25
    u_true = torch.rand(n, 2, device=device, dtype=dtype) * 0.9 + 0.05
    targets = patch.evaluate(u_true)

    result = patch.inverse_map(targets, tol=tol)
    assert bool(result.converged.all())

    recovered = patch.evaluate(result.coords)
    torch.testing.assert_close(recovered, targets, atol=atol, rtol=rtol)


@pytest.mark.parametrize("device, dtype", test_params)
def test_inverse_map_out_of_domain_does_not_converge(device, dtype):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    patch = _rational_2d_patch(device, dtype)
    far_target = torch.tensor([[1e4, 1e4]], device=device, dtype=dtype)

    result = patch.inverse_map(far_target, max_iter=50)
    assert not bool(result.converged.item())


def _wedge_patch(device, dtype):
    """A pie-slice patch ruled off a degenerate (zero-length) line, exactly
    the construction used for the source patches in the quarter-circle DD
    benchmark: one whole parametric edge (v=0) collapses to a single
    physical point (the origin), so the Jacobian is exactly singular there.
    """
    from igakit.cad import circle as igakit_circle
    from igakit.cad import ruled

    arc = igakit_circle(radius=5, angle=torch.pi / 2).slice(0, 0, 0.5)
    apex = line(p0=(0, 0), p1=(0, 0))
    return Patch.from_igakit(
        refine(ruled(apex, arc), 13, 3), device=torch.device(device), dtype=dtype
    )


@pytest.mark.parametrize("device, dtype", test_params)
def test_inverse_map_near_collapsed_edge(device, dtype):
    """Regression test: a target physical point close to (but not on) a
    collapsed parametric edge must still converge to a tight tolerance.
    Seeding the coarse closest-point search AT the collapsed edge (where the
    Jacobian is exactly singular) traps Newton-Raphson there permanently --
    see the seed-grid endpoint exclusion in Patch::inverse_map()."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    patch = _wedge_patch(device, dtype)
    atol, rtol, tol = _tols(dtype)

    torch.manual_seed(0)
    u_true = torch.stack(
        [
            torch.rand(200, device=device, dtype=dtype),
            torch.rand(200, device=device, dtype=dtype) * 0.05,
        ],
        dim=-1,
    )
    targets = patch.evaluate(u_true)[:, :2]

    result = patch.inverse_map(targets, tol=tol)
    assert bool(result.converged.all())

    recovered = patch.evaluate(result.coords)[:, :2]
    torch.testing.assert_close(recovered, targets, atol=atol, rtol=rtol)


def _check_evaluate_field_matches_geometry(patch, device, dtype, seed):
    """evaluate_field() applied to this patch's OWN (unweighted) control points must
    recover exactly what evaluate() gives -- the strongest available correctness check,
    since it exercises the full basis contraction (and, for rational patches, the NURBS
    quotient rule) against genuinely varying per-channel coefficients rather than a
    synthetic field."""
    atol, rtol, _ = _tols(dtype)
    torch.manual_seed(seed)
    u = torch.rand(8, patch.ndim, device=device, dtype=dtype) * 0.8 + 0.1

    direct = patch.evaluate(u)
    via_field = patch.evaluate_field(patch.ctrlpts, u)
    torch.testing.assert_close(via_field, direct, atol=atol, rtol=rtol)


@pytest.mark.parametrize("device, dtype", test_params)
def test_evaluate_field_matches_geometry_rational_2d(device, dtype):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    patch = _rational_2d_patch(device, dtype)
    assert patch.is_rational()
    _check_evaluate_field_matches_geometry(patch, device, dtype, seed=10)


@pytest.mark.parametrize("device, dtype", test_params)
def test_evaluate_field_matches_geometry_bspline_1d(device, dtype):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    patch = _bspline_1d_patch(device, dtype)
    assert not patch.is_rational()
    _check_evaluate_field_matches_geometry(patch, device, dtype, seed=11)


@pytest.mark.parametrize("device, dtype", test_params)
def test_evaluate_field_matches_geometry_bspline_2d(device, dtype):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    patch = _bspline_2d_patch(device, dtype)
    assert not patch.is_rational()
    _check_evaluate_field_matches_geometry(patch, device, dtype, seed=12)


@pytest.mark.parametrize("device, dtype", test_params)
def test_evaluate_field_reproduces_constant(device, dtype):
    """A constant field should evaluate to that same constant everywhere -- for a
    rational patch this specifically exercises that the NURBS quotient's
    numerator/denominator correctly cancel the shared weight factor (partition of
    unity)."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    patch = _rational_2d_patch(device, dtype)
    atol, rtol, _ = _tols(dtype)

    ctrlpts_shape = [patch.get_ctrlpts_size(d) for d in range(patch.ndim)]
    field = torch.full((*ctrlpts_shape, 1), 3.5, device=device, dtype=dtype)

    torch.manual_seed(13)
    u = torch.rand(6, patch.ndim, device=device, dtype=dtype) * 0.8 + 0.1
    result = patch.evaluate_field(field, u)
    expected = torch.full((6, 1), 3.5, device=device, dtype=dtype)
    torch.testing.assert_close(result, expected, atol=atol, rtol=rtol)


# =============================================================================
# Uniform refinement (Patch.refine) and what refinement carries over


def _igakit_shapes():
    """Igakit shapes of the Big Ten builder (ruled quarter annulus and quarter circle,
    both NURBS, and an extruded annulus volume), a NURBS arc, and a patch with several
    unequal knot spans."""
    from igakit import cad

    annulus = cad.ruled(
        cad.circle(radius=1.0, angle=np.pi / 2), cad.circle(radius=3.0, angle=np.pi / 2)
    )
    disk = cad.ruled(
        cad.line(p0=(0, 0, 0), p1=(0, 0, 0)), cad.circle(radius=2.0, angle=np.pi / 2)
    )
    return {
        "arc": cad.circle(radius=2.0, angle=np.pi / 2),
        "quarter_annulus": annulus,
        "quarter_disk": disk,
        "extruded_annulus": cad.extrude(annulus, -4.0, 2),
        "multi_span": cad.refine(circle(2), factor=[3, 1], degree=[2, 3]).insert(
            0, 0.1, 1
        ),
    }


@pytest.mark.parametrize("device, dtype", test_params)
@pytest.mark.parametrize("shape", list(_igakit_shapes()))
def test_patch_refine_matches_igakit(device, dtype, shape):
    """Refine(factors) equals igakit's cad.refine(nrb, factor) at unchanged degree
    (knots, control points, weights) and preserves the geometry."""
    from igakit import cad

    nrb = _igakit_shapes()[shape]
    factors = [2, 3, 4][: nrb.dim]
    patch = Patch.from_igakit(nrb, device=device, dtype=dtype)
    refined = patch.refine(factors)
    expected = Patch.from_igakit(
        cad.refine(nrb, factor=factors), device=device, dtype=dtype
    )

    assert refined.is_rational() == expected.is_rational()
    for d in range(nrb.dim):
        assert refined.basis[d].degree == patch.basis[d].degree
        torch.testing.assert_close(
            refined.basis[d].knotvector, expected.basis[d].knotvector
        )
    torch.testing.assert_close(refined.ctrlptsw, expected.ctrlptsw)

    # Geometry unchanged at random parametric points (to round-off)
    atol = rtol = 1e-12 if dtype == torch.float64 else 1e-5
    g = torch.Generator().manual_seed(0)
    coords = [
        torch.rand(5, generator=g).to(device=device, dtype=dtype) for _ in factors
    ]
    torch.testing.assert_close(
        refined.evaluate(coords), patch.evaluate(coords), atol=atol, rtol=rtol
    )


@pytest.mark.parametrize("device, dtype", test_params)
def test_patch_refine_unit_factors_and_checks(device, dtype):
    """Unit factors change nothing; a wrong length or a factor below one throws."""
    patch = Patch.from_igakit(
        refine(circle(2), factor=[3, 1], degree=[2, 3]), device=device, dtype=dtype
    )
    same = patch.refine([1, 1])
    for d in range(2):
        torch.testing.assert_close(same.basis[d].knotvector, patch.basis[d].knotvector)
    torch.testing.assert_close(same.ctrlptsw, patch.ctrlptsw)

    with pytest.raises(RuntimeError, match="one entry per parametric dimension"):
        patch.refine([2])
    with pytest.raises(RuntimeError, match="at least one"):
        patch.refine([2, 0])


@pytest.mark.parametrize("device, dtype", test_params)
@pytest.mark.parametrize("method", ["knot_insert", "knot_insert_", "refine"])
def test_patch_refinement_keeps_fill_and_source(device, dtype, method):
    """Refined patches fill the same region: they keep the fill and a fixed
    source; a projected source (tied to the basis) throws."""
    from ttnte.physics import FixedSource

    def make():
        patch = Patch.from_igakit(
            refine(circle(2), factor=[3, 1], degree=[2, 3]), device=device, dtype=dtype
        )
        patch.fill_id = 12345
        return patch

    def apply(patch):
        if method == "refine":
            return patch.refine([2, 2])
        new_knots = [
            torch.tensor([0.25], device=device, dtype=dtype),
            torch.tensor([0.5], device=device, dtype=dtype),
        ]
        if method == "knot_insert":
            return patch.knot_insert(new_knots)
        patch.knot_insert_(new_knots)
        return patch

    strength = torch.tensor([1.0, 2.0], dtype=dtype)
    patch = make()
    patch.source = FixedSource(isotropic_strength=strength)
    result = apply(patch)
    assert result.fill_id == 12345
    assert result.label == patch.label
    torch.testing.assert_close(result.source.isotropic_strength, strength)

    patch = make()
    patch.source = FixedSource(
        projected_isotropic_source=torch.ones(*patch.ctrlpts_sizes, 2, dtype=dtype)
    )
    with pytest.raises(RuntimeError, match="projected fixed source"):
        apply(patch)


# =============================================================================
# Degree elevation (Patch.elevate_degree)


def _elevation_shapes():
    """The refinement shapes, plus a full circle (double interior knots) and a.

    cubic patch with single interior knots (A5.9's knot removal runs only
    when p - multiplicity > 1).
    """
    from igakit import cad

    shapes = _igakit_shapes()
    shapes["full_circle"] = cad.circle(radius=1.5)
    shapes["cubic_multi_span"] = cad.refine(circle(2), factor=[3, 3], degree=[3, 3])
    return shapes


def _assert_same_patch(a, b, ndim):
    assert a.is_rational() == b.is_rational()
    for d in range(ndim):
        assert a.basis[d].degree == b.basis[d].degree
        torch.testing.assert_close(a.basis[d].knotvector, b.basis[d].knotvector)
    torch.testing.assert_close(a.ctrlptsw, b.ctrlptsw)


@pytest.mark.parametrize("device, dtype", test_params)
@pytest.mark.parametrize("shape", list(_elevation_shapes()))
def test_patch_elevate_degree_matches_igakit(device, dtype, shape):
    """elevate_degree equals igakit's elevate, preserves the geometry, and
    elevate_degree(p).refine(f) equals cad.refine(nrb, factor=f, degree=p)."""
    from igakit import cad

    nrb = _elevation_shapes()[shape]
    degrees = [p + t for p, t in zip(nrb.degree, [1, 2, 1])]
    patch = Patch.from_igakit(nrb, device=device, dtype=dtype)
    elevated = patch.elevate_degree(degrees)

    ref = nrb.clone()
    for axis, (p, q) in enumerate(zip(nrb.degree, degrees)):
        ref.elevate(axis, q - p)
    _assert_same_patch(
        elevated, Patch.from_igakit(ref, device=device, dtype=dtype), nrb.dim
    )

    # Geometry unchanged at random parametric points (to round-off)
    atol = rtol = 1e-12 if dtype == torch.float64 else 1e-5
    g = torch.Generator().manual_seed(1)
    coords = [
        torch.rand(5, generator=g).to(device=device, dtype=dtype) for _ in degrees
    ]
    torch.testing.assert_close(
        elevated.evaluate(coords), patch.evaluate(coords), atol=atol, rtol=rtol
    )

    # igakit's cad.refine elevates first, then inserts the knots
    factors = [2, 3, 2][: nrb.dim]
    _assert_same_patch(
        elevated.refine(factors),
        Patch.from_igakit(
            cad.refine(nrb, factor=factors, degree=degrees), device=device, dtype=dtype
        ),
        nrb.dim,
    )


@pytest.mark.parametrize("device, dtype", test_params)
def test_patch_elevate_degree_checks_and_carry_over(device, dtype):
    """Unchanged degrees change nothing; bad degrees throw; the fill and a fixed source
    are kept, a projected source throws."""
    from ttnte.physics import FixedSource

    patch = Patch.from_igakit(
        refine(circle(2), factor=[3, 1], degree=[2, 3]), device=device, dtype=dtype
    )
    _assert_same_patch(patch.elevate_degree([2, 3]), patch, 2)
    with pytest.raises(RuntimeError, match="one entry per parametric dimension"):
        patch.elevate_degree([3])
    with pytest.raises(RuntimeError, match="below the current degree"):
        patch.elevate_degree([1, 3])

    patch.fill_id = 12345
    strength = torch.tensor([1.0, 2.0], dtype=dtype)
    patch.source = FixedSource(isotropic_strength=strength)
    elevated = patch.elevate_degree([3, 4])
    assert elevated.fill_id == 12345
    torch.testing.assert_close(elevated.source.isotropic_strength, strength)

    patch.source = FixedSource(
        projected_isotropic_source=torch.ones(*patch.ctrlpts_sizes, 2, dtype=dtype)
    )
    with pytest.raises(RuntimeError, match="projected fixed source"):
        patch.elevate_degree([3, 3])


# =============================================================================
# Refinement to a target size (Patch.span_lengths, Patch.refine_to_size)


def _span_tols(dtype):
    return (1e-12, 1e-12) if dtype == torch.float64 else (1e-5, 1e-5)


@pytest.mark.parametrize("device, dtype", test_params)
def test_patch_span_lengths(device, dtype):
    """Span lengths are the longest boundary edge along each direction: exact
    for arcs (NURBS) and straight edges, per span for several spans."""
    from igakit import cad

    shapes = _igakit_shapes()
    atol, rtol = _span_tols(dtype)

    def lengths(nrb):
        patch = Patch.from_igakit(nrb, device=device, dtype=dtype)
        return [t.cpu().double() for t in patch.span_lengths()]

    def check(actual, expected):
        torch.testing.assert_close(
            actual, torch.tensor(expected, dtype=torch.float64), atol=atol, rtol=rtol
        )

    # Quarter arc of radius 2
    check(lengths(shapes["arc"])[0], [np.pi])
    # Quarter annulus r in [1, 3]: the outer arc, and the radial edge
    angle, radial = lengths(shapes["quarter_annulus"])
    check(angle, [1.5 * np.pi])
    check(radial, [2.0])
    # Quarter disk of radius 2 (one edge collapses to the center)
    angle, radial = lengths(shapes["quarter_disk"])
    check(angle, [np.pi])
    check(radial, [2.0])
    # Extruded by -4 (downward, as the Big Ten levels)
    angle, radial, axial = lengths(shapes["extruded_annulus"])
    check(angle, [1.5 * np.pi])
    check(radial, [2.0])
    check(axial, [4.0])
    # Full circle of radius 1.5: four quarter spans
    check(lengths(cad.circle(radius=1.5))[0], [0.75 * np.pi] * 4)
    # Unequal spans of a straight line: knots 0, 0.1, 0.5, 1 on length 10
    line_ = cad.line((0, 0), (10, 0)).elevate(0, 1).refine(0, [0.1, 0.5])
    check(lengths(line_)[0], [1.0, 4.0, 5.0])


@pytest.mark.parametrize("device, dtype", test_params)
@pytest.mark.parametrize("h", [0.7, 1.0, 1.3, 2.5])
def test_patch_refine_to_size_matches_big_ten_rule(device, dtype, h):
    """refine_to_size(h, degrees) is the Big Ten builder's
    cad.refine(v, factor=ceil(extent / h - 1e-9), degree): angle by the outer
    arc, radius and height by their extents (h = 1 divides the radial and
    axial extents exactly, which must not gain a piece)."""
    from igakit import cad

    nrb = _igakit_shapes()["extruded_annulus"]  # r in [1, 3], height 4
    factor = [
        max(1, int(np.ceil(extent / h - 1e-9))) for extent in (1.5 * np.pi, 2.0, 4.0)
    ]
    patch = Patch.from_igakit(nrb, device=device, dtype=dtype)
    patch.fill_id = 12345
    refined = patch.refine_to_size(h, [2, 2, 2])
    _assert_same_patch(
        refined,
        Patch.from_igakit(
            cad.refine(nrb, factor=factor, degree=2), device=device, dtype=dtype
        ),
        3,
    )
    assert refined.fill_id == 12345

    # Without degrees the degree is kept
    kept = patch.refine_to_size(h)
    assert [kept.basis[d].degree for d in range(3)] == list(nrb.degree)


@pytest.mark.parametrize("device, dtype", test_params)
def test_patch_refine_to_size_per_span(device, dtype):
    """Each knot span gets its own factor (igakit's per-span factor arrays)."""
    from igakit import cad

    nrb = cad.line((0, 0), (10, 0)).elevate(0, 1).refine(0, [0.1, 0.5])  # 1, 4, 5
    patch = Patch.from_igakit(nrb, device=device, dtype=dtype)
    refined = patch.refine_to_size(2.0)
    expected = cad.refine(nrb, factor=[np.array([1, 2, 3])])
    _assert_same_patch(
        refined, Patch.from_igakit(expected, device=device, dtype=dtype), 1
    )

    with pytest.raises(RuntimeError, match="must be positive"):
        patch.refine_to_size(0.0)
    with pytest.raises(RuntimeError, match="must be positive"):
        patch.refine_to_size(-1.0)


@pytest.mark.parametrize("device, dtype", test_params)
def test_patch_refine_spans_and_size_factors(device, dtype):
    """refine_spans() takes one factor per knot span (igakit's per-span factor arrays);
    size_factors() are refine_to_size()'s, so the two compose to it."""
    from igakit import cad

    nrb = cad.line((0, 0), (10, 0)).elevate(0, 1).refine(0, [0.1, 0.5])  # 1, 4, 5
    patch = Patch.from_igakit(nrb, device=device, dtype=dtype)
    expected = Patch.from_igakit(
        cad.refine(nrb, factor=[np.array([3, 1, 2])]), device=device, dtype=dtype
    )
    _assert_same_patch(patch.refine_spans([[3, 1, 2]]), expected, 1)

    assert patch.size_factors(2.0) == [[1, 2, 3]]
    _assert_same_patch(
        patch.refine_spans(patch.size_factors(2.0)), patch.refine_to_size(2.0), 1
    )
    # Multiple directions, with the uniform refine() as the special case
    nrb = _igakit_shapes()["quarter_annulus"]
    patch = Patch.from_igakit(nrb, device=device, dtype=dtype)
    _assert_same_patch(patch.refine_spans([[3], [2]]), patch.refine([3, 2]), 2)
    _assert_same_patch(
        patch.refine_spans(patch.size_factors(0.7)), patch.refine_to_size(0.7), 2
    )

    with pytest.raises(RuntimeError, match="one entry per parametric dimension"):
        patch.refine_spans([[2]])
    with pytest.raises(RuntimeError, match="one factor per knot span"):
        patch.refine_spans([[2, 2], [2]])
    with pytest.raises(RuntimeError, match="at least one"):
        patch.refine_spans([[2], [0]])
    with pytest.raises(RuntimeError, match="must be positive"):
        patch.size_factors(0.0)


@pytest.mark.parametrize("device, dtype", test_params)
def test_patch_refine_to_size_never_lowers_degree(device, dtype):
    """Degrees are least degrees, as igakit's cad.refine: a quadratic arc asked for
    degree 1 stays quadratic, the linear directions are kept."""
    from igakit import cad

    nrb = _igakit_shapes()["extruded_annulus"]  # degrees (2, 1, 1)
    patch = Patch.from_igakit(nrb, device=device, dtype=dtype)
    _assert_same_patch(
        patch.refine_to_size(1.0, [1, 1, 1]),
        Patch.from_igakit(
            cad.refine(nrb, factor=[5, 2, 4], degree=1), device=device, dtype=dtype
        ),
        3,
    )
    with pytest.raises(RuntimeError, match="one entry per parametric dimension"):
        patch.refine_to_size(1.0, [2, 2])
