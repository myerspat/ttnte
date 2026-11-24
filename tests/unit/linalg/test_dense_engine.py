"""DenseEngine: a State held as one dense tensor (a field that is not low rank),
with the TT-vector's operations and layouts, and TT operators applied to it."""

import pytest
import torch

from ttnte.linalg import DenseEngine, Operator, State, TTEngine, mv
from ttnte.tensor import Dimension

from .test_state_layout import CONTRACTIONS, LAYOUTS, random_state

D = Dimension


def tt_and_dense(spec="polar|azimuthal|space,energy", seed=0):
    """The same field as a TT state and as a dense state, both laid out."""
    s, dense, dims = random_state(spec, seed=seed)
    d = State(DenseEngine(s.to_dense().reshape(s.as_tt().m_modes)), layout=s.layout)
    return s, d, dense, dims


def test_dense_state_basics():
    x = torch.randn(3, 4, 5, dtype=torch.float64)
    s = State(DenseEngine(x))
    assert s.is_dense and not s.is_tt and s.layout is None
    assert s.numel == 60
    torch.testing.assert_close(s.to_dense(), x)
    torch.testing.assert_close(s.as_dense().tensor, x)
    assert s.as_dense().m_modes == [3, 4, 5]
    with pytest.raises(RuntimeError, match="TTEngine"):
        s.as_tt()
    assert s.to(torch.float32).dtype == torch.float32
    torch.testing.assert_close((-s).to_dense(), -x)
    torch.testing.assert_close((2.0 * s + 1.0).to_dense(), 2 * x + 1)
    torch.testing.assert_close((s * s).to_dense(), x * x)
    torch.testing.assert_close(s.round(1e-3).to_dense(), x)  # nothing to round
    torch.testing.assert_close(s.narrow(1, 1, 2).to_dense(), x.narrow(1, 1, 2))
    torch.testing.assert_close(s.flip([0, 2]).to_dense(), x.flip([0, 2]))
    torch.testing.assert_close(s.permute([2, 0, 1]).to_dense(), x.permute(2, 0, 1))


def test_pack_and_buffers():
    x = torch.randn(3, 4, dtype=torch.float64)
    s = State(DenseEngine(x))
    u = State.unpack(s.pack())
    assert u.is_dense
    torch.testing.assert_close(u.to_dense(), x)
    buf = torch.empty(12, dtype=torch.float64)
    s.to_buffer(buf)
    torch.testing.assert_close(buf, x.reshape(-1))
    s.from_buffer(2 * buf)
    torch.testing.assert_close(s.to_dense(), 2 * x)


def test_mixed_arithmetic_is_dense():
    t, d, dense, dims = tt_and_dense()
    for out in (t + d, d + t, t - d, t * d, d / (t * t + 1.0)):
        assert out.is_dense and out.layout == t.layout
    torch.testing.assert_close((t + d).to_dense(dims), 2 * dense)
    torch.testing.assert_close((t - d).to_dense(dims), torch.zeros_like(dense))
    # In place: a TT meeting a dense state becomes dense, for every handle
    alias = State(t)
    t += d
    assert t.is_dense and alias.is_dense
    torch.testing.assert_close(alias.to_dense(dims), 2 * dense)


@pytest.mark.parametrize("spec", LAYOUTS)
def test_dense_layout_operations_match_tt(spec):
    t, d, dense, dims = tt_and_dense(spec)
    torch.testing.assert_close(
        d.to_dense(list(reversed(dims))), t.to_dense(list(reversed(dims)))
    )
    for axis, dim in enumerate(dims):
        n = dense.shape[axis]
        a, b = t.narrow(dim, 1, n - 1), d.narrow(dim, 1, n - 1)
        assert b.is_dense and b.layout == a.layout
        torch.testing.assert_close(b.to_dense(dims), a.to_dense(dims))


@pytest.mark.parametrize("spec, cdims", CONTRACTIONS)
def test_dense_contract_matches_tt(spec, cdims):
    t, d, dense, dims = tt_and_dense(spec)
    shape = [dense.shape[dims.index(x)] for x in cdims]
    w = torch.randn(
        shape, generator=torch.Generator().manual_seed(2), dtype=torch.float64
    )
    a, b = t.contract(cdims, w), d.contract(cdims, w)
    assert b.is_dense
    kept = [x for x in dims if x not in cdims]
    assert [i.dimension for i in b.layout.indices()] == kept
    torch.testing.assert_close(b.to_dense(kept), a.to_dense(kept))


def test_tt_operator_on_dense_state():
    g = torch.Generator().manual_seed(3)
    ms, ns, r = [3, 4, 2], [2, 5, 3], 3
    cores = []
    for k in range(3):
        rl, rr = (1 if k == 0 else r), (1 if k == 2 else r)
        cores.append(
            torch.randn(rl, ms[k], ns[k], rr, generator=g, dtype=torch.float64)
        )
    A = Operator(TTEngine(cores))
    x = torch.randn(*ns, generator=g, dtype=torch.float64)
    y = mv(A, State(DenseEngine(x)))
    assert y.is_dense
    full = A.as_tt().to_dense()  # (m0, m1, m2, n0, n1, n2)
    ref = torch.tensordot(full, x, dims=([3, 4, 5], [0, 1, 2]))
    torch.testing.assert_close(y.to_dense(), ref)
    # The same as the TT product of the TT form of x
    xt = State(TTEngine.from_dense(x, 1e-14))
    torch.testing.assert_close(mv(A, xt).to_dense().reshape(ref.shape), ref)
