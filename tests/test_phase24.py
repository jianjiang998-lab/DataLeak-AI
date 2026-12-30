import numpy as np

from dataleak import guard


def test_distinguish_concentrated_and_supported_matches():
    f = np.zeros(15)
    f[0] = np.log1p(28)
    f[1:4] = [0.95, 0.38, 0.28]
    assert guard.concentrated(f, 0.2, 1)
    f[2] = 0.81
    assert not guard.concentrated(f, 0.2, 1)
    assert guard.concentrated(f, 0.999, 1)
    f[3] = 0.70
    assert not guard.concentrated(f, 0.999, 1)
    f[13] = 0.25
    assert guard.concentrated(f, 0.94, 6)
    f[0] = np.log1p(52)
    assert not guard.concentrated(f, 0.94, 6)
