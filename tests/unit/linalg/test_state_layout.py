"""State with a tensor::Layout: the indices of each core named, so a state can
be narrowed, contracted and densified by dimension whatever its core order and
grouping (the sweep solvers' low-rank fluxes keep their own layouts)."""

import pytest
import torch

from ttnte.linalg import State, TTEngine
from ttnte.tensor import Dimension, Layout

D = Dimension
SIZES = {"polar": 3, "azimuthal": 4, "x": 2, "y": 3, "space": 5, "energy": 2}
NAME = {
    "polar": D.POLAR,
    "azimuthal": D.AZIMUTHAL,
    "x": D.X,
    "y": D.Y,
    "space": D.SPACE,
    "energy": D.ENERGY,
}


def sized(spec: str) -> Layout:
    return Layout(spec).with_sizes({NAME[k]: v for k, v in SIZES.items()})


def random_state(spec: str, rank: int = 3, four: bool = True, seed: int = 0):
    """A random TT whose cores follow `spec`, and its dense tensor with one axis per
    index (layout order) plus the list of dimensions."""
    g = torch.Generator().manual_seed(seed)
    layout = sized(spec)
    cores = []
    K = layout.num_cores
    for k in range(K):
        m = layout.core_size(k)
        rl = 1 if k == 0 else rank
        rr = 1 if k == K - 1 else rank
        shape = (rl, m, 1, rr) if four else (rl, m, rr)
        cores.append(torch.randn(shape, generator=g, dtype=torch.float64))
    state = State(TTEngine(cores), layout=layout)
    dims = [idx.dimension for idx in layout.indices()]
    dense = state.to_dense(dims)
    return state, dense, dims


LAYOUTS = [
    "polar|azimuthal|x|y|energy",  # ttnte's fixed order
    "polar|azimuthal,space,energy",  # the cross's polar|rest
    "polar|azimuthal|space,energy",
    "polar,azimuthal|energy,space",  # Galerkin, direction sampling
    "polar,azimuthal,energy|space",  # Galerkin, pair sampling
    "polar,azimuthal,energy,space",  # the full sweep: one dense core
    "energy|space,polar|azimuthal",
    "space,polar|azimuthal,energy",
]


def test_no_layout_by_default():
    s = State(TTEngine([torch.ones(1, 4, 1, dtype=torch.float64)]))
    assert s.layout is None


def test_layout_is_checked():
    cores = [torch.ones(1, 3, 1, 2), torch.ones(2, 8, 1, 1)]
    with pytest.raises(RuntimeError, match="size"):
        State(TTEngine(cores), layout=sized("polar|azimuthal,energy,x"))
    with pytest.raises(RuntimeError, match="cores"):
        State(TTEngine(cores), layout=sized("polar,azimuthal,energy"))
    with pytest.raises(RuntimeError, match="no size"):
        State(TTEngine(cores), layout=Layout("polar|azimuthal,energy"))
    s = State(TTEngine(cores), layout=sized("polar|azimuthal,energy"))
    assert str(s.layout) == "polar|azimuthal,energy"


@pytest.mark.parametrize("spec", LAYOUTS)
@pytest.mark.parametrize("four", [True, False])
def test_to_dense_in_any_order(spec, four):
    s, dense, dims = random_state(spec, four=four)
    order = list(reversed(dims))
    torch.testing.assert_close(
        s.to_dense(order), dense.permute(*reversed(range(len(dims))))
    )
    with pytest.raises(RuntimeError):
        s.to_dense(dims[:-1])


@pytest.mark.parametrize("spec", LAYOUTS)
def test_narrow_by_dimension(spec):
    s, dense, dims = random_state(spec)
    for axis, d in enumerate(dims):
        n = dense.shape[axis]
        out = s.narrow(d, 1, n - 1)
        torch.testing.assert_close(out.to_dense(dims), dense.narrow(axis, 1, n - 1))
        assert out.layout == s.layout.with_sizes({d: n - 1})
        # Negative start counts from the end
        torch.testing.assert_close(
            s.narrow(d, -1).to_dense(dims), dense.narrow(axis, n - 1, 1)
        )
    with pytest.raises(RuntimeError, match="out of bounds"):
        s.narrow(dims[0], 0, dense.shape[0] + 1)
    missing = next(d for d in (D.Z, D.X, D.SPACE) if d not in dims)
    with pytest.raises(RuntimeError, match="not in layout"):
        s.narrow(missing, 0)


def test_narrow_single_index_core_is_a_view():
    s, _, _ = random_state("polar|azimuthal|space,energy")
    out = s.narrow(D.AZIMUTHAL, 1, 2)
    a, b = s.as_tt().cores[1], out.as_tt().cores[1]
    assert a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()


def test_narrow_in_place_updates_shared_handles():
    s, dense, dims = random_state("polar|azimuthal,space,energy")
    alias = State(s)
    s.narrow_(D.SPACE, 2, 2)
    assert alias.layout == s.layout
    torch.testing.assert_close(
        alias.to_dense(dims), dense.narrow(dims.index(D.SPACE), 2, 2)
    )


CONTRACTIONS = [
    # (layout, dims contracted)
    ("polar|azimuthal|x|y|energy", [D.POLAR, D.AZIMUTHAL]),  # absorbed right
    ("polar|azimuthal,space,energy", [D.POLAR, D.AZIMUTHAL]),
    ("polar|azimuthal|space,energy", [D.AZIMUTHAL, D.POLAR]),  # weights reordered
    ("polar,azimuthal|energy,space", [D.POLAR, D.AZIMUTHAL]),  # one core
    ("polar,azimuthal,energy|space", [D.POLAR, D.AZIMUTHAL]),
    ("polar,azimuthal,energy,space", [D.POLAR, D.AZIMUTHAL]),
    ("energy|space,polar|azimuthal", [D.POLAR, D.AZIMUTHAL]),  # absorbed left
    ("space,polar|azimuthal,energy", [D.POLAR, D.AZIMUTHAL]),  # kept on both ends
    ("polar|azimuthal|x|y|energy", [D.ENERGY]),
    ("polar|azimuthal,space,energy", [D.SPACE]),
    ("polar|azimuthal|x|y|energy", [D.AZIMUTHAL, D.X, D.Y]),
    # Kept indices between contracted cores
    ("polar|azimuthal|space,energy", [D.POLAR, D.SPACE]),
    ("polar|energy|azimuthal,space", [D.POLAR, D.AZIMUTHAL, D.SPACE]),  # balance
    ("polar|energy|azimuthal,space", [D.POLAR, D.AZIMUTHAL]),
    ("azimuthal|energy|polar,space", [D.AZIMUTHAL, D.POLAR]),  # left to right
    ("polar|space|azimuthal|energy", [D.AZIMUTHAL, D.POLAR]),  # right to left
    ("polar|x|energy|azimuthal,y", [D.POLAR, D.AZIMUTHAL, D.Y]),  # two between
    ("energy,polar|x|azimuthal,y", [D.Y, D.POLAR]),  # kept on every core
]


@pytest.mark.parametrize("spec, cdims", CONTRACTIONS)
@pytest.mark.parametrize("four", [True, False])
def test_contract_matches_dense(spec, cdims, four):
    s, dense, dims = random_state(spec, four=four)
    g = torch.Generator().manual_seed(1)
    shape = [dense.shape[dims.index(d)] for d in cdims]
    w = torch.randn(shape, generator=g, dtype=torch.float64)
    out = s.contract(cdims, w)
    kept = [d for d in dims if d not in cdims]
    ref = torch.tensordot(
        dense, w, dims=([dims.index(d) for d in cdims], list(range(len(cdims))))
    )
    # tensordot leaves the kept axes in layout order
    torch.testing.assert_close(out.to_dense(kept), ref)
    assert [i.dimension for i in out.layout.indices()] == kept
    assert all(c.dim() == 4 for c in out.as_tt().cores)  # the engine's form


def test_contract_scalar_flux_of_a_galerkin_like_state():
    # psi(d, g, s) = sum_r C[d, r] X[r, g, s]: phi = sum_d w_d psi
    n_p, n_a, G, N, r = 3, 4, 2, 5, 3
    C = torch.randn(n_p * n_a, r, dtype=torch.float64)
    X = torch.randn(r, G, N, dtype=torch.float64)
    cores = [C.reshape(1, n_p * n_a, 1, r), X.reshape(r, G * N, 1, 1)]
    layout = Layout("polar,azimuthal|energy,space").with_sizes(
        {D.POLAR: n_p, D.AZIMUTHAL: n_a, D.ENERGY: G, D.SPACE: N}
    )
    s = State(TTEngine(cores), layout=layout)
    w = torch.rand(n_p, n_a, dtype=torch.float64)
    phi = s.contract([D.POLAR, D.AZIMUTHAL], w)
    ref = torch.einsum("d,dr,rgs->gs", w.reshape(-1), C, X)
    torch.testing.assert_close(phi.to_dense([D.ENERGY, D.SPACE]), ref)


def test_contract_rejects_bad_input():
    s, _, _ = random_state("polar|azimuthal|space,energy")
    with pytest.raises(RuntimeError, match="twice"):
        s.contract([D.POLAR, D.POLAR], torch.ones(3, 3))
    with pytest.raises(RuntimeError, match="axis"):
        s.contract([D.POLAR], torch.ones(4))
    with pytest.raises(RuntimeError, match="Every index"):
        s.contract([D.POLAR, D.AZIMUTHAL, D.SPACE, D.ENERGY], torch.ones(3, 4, 5, 2))
    bare = State(TTEngine([torch.ones(1, 4, 1, 1, dtype=torch.float64)]))
    with pytest.raises(RuntimeError, match="no layout"):
        bare.contract([D.POLAR], torch.ones(4))


def test_layout_follows_operations():
    s, dense, dims = random_state("polar|azimuthal|space,energy")
    for out in (
        s.to(torch.float32),
        s.round(1e-12),
        -s,
        s * 2.0,
        2.0 * s,
        s + s,
        s - s,
    ):
        assert out.layout == s.layout
    torch.testing.assert_close((s + s).to_dense(dims), 2 * dense)
    t = s * 1.0  # independent data (State(s) would share s's)
    t += s
    assert t.layout == s.layout
    p = s.permute([1, 0, 2])
    assert str(p.layout) == "azimuthal|polar|space,energy"
    torch.testing.assert_close(p.to_dense(dims), dense)
    # Positional narrow: single-index cores only
    torch.testing.assert_close(s.narrow(1, 0, 2).to_dense(dims), dense.narrow(1, 0, 2))
    with pytest.raises(RuntimeError, match="single index"):
        s.narrow(2, 0, 1)


def test_different_layouts_do_not_mix():
    a, _, _ = random_state("polar|azimuthal|space,energy")
    cores = a.as_tt().cores
    b = State(TTEngine(list(cores)), layout=sized("polar|azimuthal|energy,space"))
    with pytest.raises(RuntimeError, match="different layouts"):
        a + b
    # A state without a layout adopts the other's
    c = State(TTEngine(list(cores)))
    assert (c + a).layout == a.layout


def test_pack_refuses_a_layout_and_works_without():
    s, dense, _ = random_state("polar|azimuthal|space,energy")
    with pytest.raises(RuntimeError, match="not serialized"):
        s.pack()
    s.layout = None
    torch.testing.assert_close(State.unpack(s.pack()).to_dense(), s.to_dense())
