"""Tests of ``model.model`` (need cosmoTransitions) and of the copy of ``find_extrema`` in ``temperatures``."""
import warnings

import numpy as np
import pytest

pytest.importorskip("cosmoTransitions")

from model import model                                     # noqa: E402
import temperatures                                         # noqa: E402

X = np.array([[1.0], [50.0], [300.0], [500.0]])
T = 15.27
# DVtot(X, T) of model(500, 1.65e-3, 0.54, xstep=0.5, Tstep=0.5, daisyType=k), computed before the correction of
# the condition in boson_massSq: the potential must not change.
DVTOT = {
    0: [4.05195483132411, -15331.064517926003, -5273253.268071696, -13132015.731687378],
    1: [3.3640750260383356, -15483.527997954712, -5273364.571775124, -13132167.503399651],
    2: [3.290177793802286, -15501.940129537987, -5273278.216809283, -13132302.457252312],
    3: [3.290177793802286, -15501.940129537987, -5273278.216809283, -13132302.457252312],
}


def make(daisy):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return model(500.0, 1.65e-3, 0.54, xstep=0.5, Tstep=0.5, daisyType=daisy)


@pytest.mark.parametrize("daisy", sorted(DVTOT))
def test_potential_is_unchanged(daisy):
    m = make(daisy)
    assert np.allclose(m.DVtot(X, T), DVTOT[daisy], rtol=1e-9, atol=0)


@pytest.mark.parametrize("daisy", [0, 3])
def test_boson_masses_without_thermal_corrections(daisy):
    """``if self.daisyResum == 1 or 2`` was always true: the thermal masses were returned for every daisy scheme.
    Schemes 0 (no resummation) and 3 (daisy term added separately) use the zero-temperature masses."""
    m = make(daisy)
    hot, cold = m.boson_massSq(X, T)[0], m.boson_massSq(X, 0.0)[0]
    assert np.array_equal(hot, cold)


@pytest.mark.parametrize("daisy", [1, 2])
def test_boson_masses_with_thermal_corrections(daisy):
    m = make(daisy)
    hot, cold = m.boson_massSq(X, T)[0], m.boson_massSq(X, 0.0)[0]
    assert np.all(hot[..., 0] > cold[..., 0])               # c_S T^2 added to the scalar mass


def test_find_extrema_of_temperatures_stops_on_a_potential_unbounded_below():
    U = lambda v: v * v / 2 - v**3 / 3 - v**4 / 4

    def V(phi, T):
        if np.size(phi) > 5_000_000:
            raise AssertionError(f"potential evaluated on {np.size(phi)} points")
        return U(np.asarray(phi, float).reshape(-1))
    dV = lambda phi, T: (lambda v: v - v * v - v**3)(np.asarray(phi, float).reshape(-1)).reshape(-1, 1)
    with pytest.warns(RuntimeWarning, match="unbounded"):
        assert temperatures.find_extrema(V, dV, 1.0, Phimax=6.0, step=3e-3) == ([], [], [])
