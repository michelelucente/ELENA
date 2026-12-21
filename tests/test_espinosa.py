"""Tests of ``espinosa.Vt_vec`` and ``espinosa.find_extrema`` on potentials with a known bounce action.

Reference actions: the reduced quartic U(v) = v^2/2 - v^3/3 + mu v^4/4 (false vacuum v = 0, true vacuum
v = (1 + sqrt(1 - 4 mu))/(2 mu) for 0 < mu < 2/9) and U(v) = v^2/2 + (b/4) v^4 ln v^2, solved with an independent
overshoot/undershoot integration of the bounce equation in multiple precision (20 significant digits; the values
below are rounded to 14).  The quartic ansatz of the tunnelling potential (Espinosa, arXiv:1805.03680, eqs. 17-20)
gives an upper bound of the action: with the conditions of the right dimension it lies 0.1-0.7 % above the exact
value in d = 3 and 0.2-1.0 % above it in d = 4.
"""
import warnings

import numpy as np
import pytest

import espinosa
from espinosa import Vt_vec, find_extrema

# settings used by temperatures.Temperatures.action_over_T
SCAN = dict(step_phi=1e-3, precision=1e-2)

S3_QUARTIC = {0.02: 47.321557087764, 0.05: 54.369528627726, 0.1: 73.890848145806, 0.15: 123.61549997736,
              0.2: 541.80318851301}
S4_QUARTIC = {0.05: 298.32959546681, 0.1: 514.34623222419, 0.15: 1299.5855680751, 0.2: 16065.422861503}
S3_LOG_B8 = 3.7109039196881


def quartic(mu):
    """(V, dV, vev) of the reduced quartic, with the calling convention of ELENA: phi of shape (n, 1), V of shape
    (n,), dV of shape (n, 1); the temperature is ignored."""
    U = lambda v: v * v / 2 - v**3 / 3 + mu * v**4 / 4
    dU = lambda v: v - v * v + mu * v**3
    V = lambda phi, T: U(np.asarray(phi, float).reshape(-1))
    dV = lambda phi, T: dU(np.asarray(phi, float).reshape(-1)).reshape(-1, 1)
    vev = (1 + np.sqrt(1 - 4 * mu)) / (2 * mu) if mu > 0 else None
    return V, dV, vev


def quartic_log(b):
    """U = v^2/2 + (b/4) v^4 ln v^2, written literally: it is NaN at v = 0 (0 times -inf), where its limit is 0."""
    U = lambda v: v * v / 2 + b / 4 * v**4 * np.log(v * v)
    dU = lambda v: v + b * v**3 * np.log(v * v) + b / 2 * v**3
    V = lambda phi, T: U(np.asarray(phi, float).reshape(-1))
    dV = lambda phi, T: dU(np.asarray(phi, float).reshape(-1)).reshape(-1, 1)
    lo, hi = np.exp(-0.75), np.exp(-0.25)                    # the true vacuum: 1 + b v^2 (ln v^2 + 1/2) = 0
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if 1 + b * mid * mid * (np.log(mid * mid) + 0.5) > 0 else (lo, mid)
    return V, dV, (lo + hi) / 2


def test_action_is_computed_with_the_installed_numpy():
    """NumPy 2.4 removed ``np.trapz``, which the module used for the final integral."""
    V, dV, vev = quartic(0.1)
    inst = Vt_vec(1.0, V, dV, d=3, vev0=vev, **SCAN)
    assert inst.barrier
    assert np.isfinite(inst.action) and inst.action > 0


@pytest.mark.parametrize("mu", sorted(S3_QUARTIC))
def test_action_in_three_dimensions(mu):
    """With the ansatz conditions of d = 4 used in d = 3 the action was 0.7-3.3 % too large; with those of d = 3 it
    is an upper bound within 0.8 % of the exact value, already at the settings of the temperature scan."""
    V, dV, vev = quartic(mu)
    inst = Vt_vec(1.0, V, dV, d=3, vev0=vev, **SCAN)
    err = inst.action / S3_QUARTIC[mu] - 1
    assert 0 <= err < 8e-3, err


@pytest.mark.parametrize("mu", sorted(S4_QUARTIC))
def test_action_in_four_dimensions(mu):
    """In d = 4 the integrand contains V_t'^3 with V_t' < 0: without the absolute value the sums were negative
    (ValueError, or actions of order 1e9)."""
    V, dV, vev = quartic(mu)
    inst = Vt_vec(1.0, V, dV, d=4, vev0=vev, **SCAN)
    err = inst.action / S4_QUARTIC[mu] - 1
    assert 0 <= err < 1.2e-2, err


def test_ansatz_in_four_dimensions_is_the_published_one():
    """The coefficients written for a general d reduce, for d = 4, to the expressions of arXiv:1805.03680 that the
    module contained before."""
    V, dV, vev = quartic(0.1)
    inst = Vt_vec(1.0, V, dV, d=4, vev0=vev, **SCAN)
    phi0, V0, dV0 = inst.phi0_old, inst.V0, inst.dV0         # the phi_0 grid of the last pass
    phi = np.linspace(0.1, 0.9, 5) * phi0[0]
    p = phi[:, np.newaxis]
    vt1 = (V0 / phi0) * p
    vt2 = vt1 + p * (3 * phi0 * dV0 - 4 * V0) * (p - phi0) / (4 * phi0**2)
    vt3 = vt2 + p * (3 * phi0 * dV0 - 8 * V0) * (p - phi0)**2 / (4 * phi0**3)
    d1 = 3 * p * (dV0 * (3 * p - 2 * phi0) * phi0 + 8 * (phi0 - p) * V0) / (4 * phi0**3)
    d2 = 3 * (dV0 * (3 * p - phi0) * phi0 + 4 * (phi0 - 2 * p) * V0) / (2 * phi0**3)
    assert np.allclose(inst.Vt2(phi, phi0), vt2.T, rtol=1e-12, atol=0)
    assert np.allclose(inst.Vt3(phi, phi0), vt3.T, rtol=1e-12, atol=0)
    assert np.allclose(inst.d1Vt3(phi, phi0), d1, rtol=1e-12, atol=0)
    assert np.allclose(inst.d2Vt3(phi, phi0), d2, rtol=1e-12, atol=0)
    phiT, phi0T, VT = inst.phiT, phi0 - inst.phiT, inst.VT
    c = 4 * phiT**2 * phi0T**2 * (phi0**2 + 2 * phi0T * phiT)
    U = 4 * inst.d1Vt3T**2 + 6 * (VT - inst.Vt3T) * inst.d2Vt3T
    a0 = (-6 * (VT - inst.Vt3T) * (phi0**2 - 6 * phi0T * phiT) - 8 * phiT * (phi0T - phiT) * phi0T * inst.d1Vt3T
          + 3 * phiT**2 * phi0T**2 * inst.d2Vt3T)
    assert np.allclose(inst.c, c, rtol=1e-12, atol=0)
    assert np.allclose(inst.Ut3T, U, rtol=1e-10, atol=0)
    assert np.allclose(inst.a0T, a0, rtol=1e-10, atol=0)


def test_false_vacuum_at_the_origin_is_the_origin_of_the_grid():
    """The field grid starts at step_phi.  When the false vacuum is phi = 0 the module took the first grid point as
    the false vacuum and subtracted V(step_phi): the barrier was lowered and the action was too small by an amount
    proportional to step_phi (7 % with 40 grid points up to the exit point, 18 % with 20)."""
    V, dV, vev = quartic(0.02)
    inst = Vt_vec(1.0, V, dV, d=3, vev0=vev, **SCAN)
    assert inst.phi_shift == 0.0 and inst.V_shift == 0.0 and inst.phi_original_false_vev == 0.0
    assert inst.phi[0] == pytest.approx(inst.step_phi)


def test_action_does_not_depend_on_the_field_step_at_first_order():
    """Halving a coarse field step must change the action by a few parts in a thousand, not by per cent."""
    V, dV, vev = quartic(0.02)
    coarse = Vt_vec(1.0, V, dV, d=3, vev0=vev, step_phi=2e-3, precision=1e-2).action
    fine = Vt_vec(1.0, V, dV, d=3, vev0=vev, step_phi=1e-3, precision=1e-2).action
    assert abs(coarse / fine - 1) < 3e-3
    assert 0 <= coarse / S3_QUARTIC[0.02] - 1 < 8e-3


def test_potential_not_defined_at_the_origin():
    """v^4 ln v^2 is NaN at v = 0 in floating point: the value of the potential at the false vacuum is then taken
    from the first grid points."""
    V, dV, vev = quartic_log(8.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)       # 0 * log(0) inside the test potential
        assert np.isnan(V(np.zeros((1, 1)), 1.0)[0])
        inst = Vt_vec(1.0, V, dV, d=3, vev0=vev, **SCAN)
    assert inst.barrier
    assert 0 <= inst.action / S3_LOG_B8 - 1 < 8e-3


class GridTooLarge(AssertionError):
    pass


def unbounded_quartic(max_points=5_000_000):
    """Quartic with mu = -1: no true vacuum, V -> -infinity.  The potential refuses grids beyond ``max_points``, so
    that a search that keeps doubling its grid fails here instead of filling the memory."""
    V0, dV0, _ = quartic(-1.0)

    def V(phi, T):
        if np.size(phi) > max_points:
            raise GridTooLarge(f"potential evaluated on {np.size(phi)} points")
        return V0(phi, T)
    return V, dV0


def test_find_extrema_stops_on_a_potential_unbounded_below():
    """The search doubled the field range until the potential rose again at large field: on a potential that never
    does it did not return, and the grid doubled at every pass."""
    V, dV = unbounded_quartic()
    with pytest.warns(RuntimeWarning, match="unbounded"):
        kind, loc, val = find_extrema(V, dV, 1.0, Phimax=6.0, step=3e-3)
    assert (kind, loc, val) == ([], [], [])


def test_vt_vec_reports_no_barrier_on_a_potential_unbounded_below():
    V, dV = unbounded_quartic()
    with pytest.warns(RuntimeWarning, match="unbounded"):
        inst = Vt_vec(1.0, V, dV, d=3, vev0=3.0, **SCAN)
    assert inst.barrier is False


def test_find_extrema_of_a_bounded_potential_is_unchanged():
    V, dV, vev = quartic(0.1)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        kind, loc, val = find_extrema(V, dV, 1.0, Phimax=2 * vev, step=vev * 1e-3)
    assert kind == ["max", "min"]
    assert loc[0] == pytest.approx((1 - np.sqrt(0.6)) / 0.2, rel=1e-5)
    assert loc[1] == pytest.approx(vev, rel=1e-5)
