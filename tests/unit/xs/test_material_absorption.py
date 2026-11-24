"""Material.finalize() derives absorption = total - out-scatter (P0, [to, from]),
all removal (fission included)."""

import torch

from ttnte.xs import Material


def scattering(G, L=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    S = 0.1 * torch.rand(L, G, G, generator=g, dtype=torch.float64)
    total = 1.0 + torch.rand(G, generator=g, dtype=torch.float64)
    return total, S


def test_absorption_is_total_minus_p0_out_scatter():
    for G in (1, 2, 5):
        total, S = scattering(G)
        m = Material("m")
        m.total = total
        m.scatter_gtg = S
        m.finalize()
        assert m.absorption.shape == (G,)
        # [to, from]: group h's out-scatter is the column sum of the P0 block,
        # the higher moments take no part
        torch.testing.assert_close(m.absorption, total - S[0].sum(0))


def test_fissile_absorption_includes_fission():
    """Absorption is all removal (capture + fission): the balance takes
    scatter_out = total - absorption, so fission must stay in absorption."""
    G = 3
    total, S = scattering(G)
    m = Material("f")
    m.total = total
    m.scatter_gtg = S
    m.chi = torch.tensor([0.7, 0.3, 0.0], dtype=torch.float64)
    m.nu_fission = 0.05 * total
    m.fission = m.nu_fission / 2.5
    m.finalize()
    torch.testing.assert_close(m.absorption, total - S[0].sum(0))
    torch.testing.assert_close(m.total - m.absorption, S[0].sum(0))


def test_given_absorption_is_kept():
    total, S = scattering(3)
    m = Material("a")
    m.total = total
    m.scatter_gtg = S
    m.absorption = torch.full((3,), 0.25, dtype=torch.float64)
    m.finalize()
    torch.testing.assert_close(
        m.absorption, torch.full((3,), 0.25, dtype=torch.float64)
    )
