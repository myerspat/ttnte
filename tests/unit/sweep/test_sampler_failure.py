"""SweepConfig.stop_on_sampler_failure: a sampled transport solve that ends without
meeting its tolerance raises instead of being used (its approximation is only as good as
the pass budget left it)."""

import pytest

from ttnte.sweep import SweepConfig, TransportSolve

from .problems import BUILDERS, driver, quadrature

G = 3


def _setup(stop: bool):
    mesh, xs = BUILDERS[1](G, True)
    sw = driver(1, mesh, xs)
    cfg = SweepConfig(
        tol=1e-6, max_iter=50, verbose=False, transport=TransportSolve.CROSS
    )
    # One pass, accepted only at a hold-out error of 1e-12 * tol: never met
    cfg.cross.max_sweeps = 1
    cfg.cross.holdout_factor = 1e-12
    cfg.stop_on_sampler_failure = stop
    sw.setup(quadrature(1), cfg)
    return sw


def _solve(stop: bool):
    sw = _setup(stop)
    sw.solve_fixed_source()
    return sw


def test_unconverged_sampler_raises_when_asked():
    sw = _setup(True)
    with pytest.raises(RuntimeError, match="did not meet its tolerance"):
        sw.solve_fixed_source()
    # The failed solve's record is kept for diagnosis
    records = sw.sampling_records
    assert records and not records[-1].converged


def test_unconverged_sampler_is_used_by_default():
    sw = _solve(False)
    assert any(not r.converged for r in sw.sampling_records)
