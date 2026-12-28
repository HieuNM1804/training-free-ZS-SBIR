"""Run with python -B ket-qua/p85-evaluator/test_crossings.py. Synthetic data only."""
from time import perf_counter
import numpy as np
from crossings import measure


def exhaustive(k, y):
    out = np.zeros((2, 10), np.int64)
    for p in np.flatnonzero(y):
        delta = k[:16, p, None].astype(float) - k[:16, ~y]
        for row, d in enumerate((delta, -delta)):
            valid = (d[:4] > 0).all(0) & (d[4:7] < 0).all(0)
            for v in d[7:, valid].T:
                out[row, 9] += 1
                ll, sl, ls = (v.reshape(3, 3) > 0).all(1)
                code = int(ll) + 2 * int(sl) + 4 * int(ls)
                out[row, 8 if 0 in v else code] += 1
    return out


def test_masks():
    for mask in range(8):
        k = np.zeros((16, 2), 'f')
        k[:, 0] = 1
        k[4:7, 0] = -1
        for i in range(3):
            if not mask & (1 << i):
                k[7+3*i, 0] = -1
        for row in (0, 1):
            y = np.array([row == 0, row == 1])
            for tie in range(-1, 16):
                x = k.copy()
                expected = np.zeros((2, 10), np.int64)
                if tie >= 0:
                    x[tie] = 0
                if tie < 0 or tie >= 7:
                    expected[row, [mask if tie < 0 else 8, 9]] = 1
                np.testing.assert_array_equal(measure(x, y), expected)


def test_random():
    rng = np.random.default_rng(42)
    for n in range(100):
        k = rng.random((18, n), dtype=np.float32)
        if n % 2:
            k = np.round(k, 1)
        y = rng.random(n) < 0.4
        want = exhaustive(k, y)
        idx = rng.permutation(n)
        for a, b in [(k, y), (k[:, idx], y[idx]), (k[:, ::-1], y[::-1])]:
            got = measure(a, b)
            assert got.dtype == np.int64
            np.testing.assert_array_equal(got, want)


if __name__ == '__main__':
    test_masks()
    test_random()
    print('272 directed checks and 100 exhaustive tables in 3 orders passed')
    rng = np.random.default_rng(42)
    y = rng.permutation(np.arange(17100) < 684)
    for noise in (0.01, 0.1, 1.):
        k = rng.random((16, len(y)), dtype=np.float32)
        k[6] = (1-noise)*k[1] + noise*k[6]
        times = []
        for _ in range(11):
            start = perf_counter()
            counts = measure(k, y)
            times.append(1000 * (perf_counter() - start))
        print('noise', noise, 'median ms', round(np.median(times), 3), 'totals', counts[:, 9])
