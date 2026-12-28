"""Run with python -B test_strict86.py (synthetic data only)."""
from time import perf_counter
import unittest

import numpy as np
from strict86 import measure


def brute(scores, rel):
    negatives = scores[:2, ~rel]
    out = np.zeros((rel.sum(), 3, 3), np.int64)
    for row, i in enumerate(np.flatnonzero(rel)):
        q = scores[:2, i, None]
        signs = (q > negatives).astype(np.int8) + (q >= negatives)
        np.add.at(out[row], tuple(signs), 1)
    return out


class TestStrict(unittest.TestCase):
    def check(self, scores, rel):
        expected = brute(scores, rel)
        result = measure(scores, rel)
        self.assertEqual(result.dtype, np.int64)
        np.testing.assert_array_equal(result, expected)
        np.testing.assert_array_equal(result.sum((1, 2)), (~rel).sum())
        order = np.random.default_rng(43).permutation(rel.size)
        moved = measure(scores[:, order], rel[order])
        np.testing.assert_array_equal(moved[np.argsort(order[rel[order]])], expected)

    def test_cells(self):
        # Unequal multiplicities catch transposition and sign reversals.
        pairs = [(1-i, 1-j) for i in range(3) for j in range(3)
                 for _ in range(3*i+j+1)]
        scores = np.array([(0, -0.)] + pairs, np.float32).T
        rel = np.arange(scores.shape[1]) == 0
        np.testing.assert_array_equal(measure(scores, rel), np.arange(1, 10).reshape(1, 3, 3))
        self.check(scores, rel)
    def test_edges(self):
        for n in (0, 1, 128, 129, 257, 514):
            for p in (0, min(1, n), n//2, n):
                self.check(np.zeros((2, n), np.float32), np.arange(n) < p)
        x = np.float32(1)
        v = np.array([0., -0., x, np.nextafter(x, np.float32(2)),
                      np.finfo(np.float32).max, np.finfo(np.float32).min], np.float32)
        self.check(np.stack((v, v[::-1])), np.arange(v.size) % 2 == 0)

    def test_ties(self):
        rng = np.random.default_rng(42)
        for k in (1, 2, 7, 256):
            scores = rng.integers(-k, k, (3, 1027)).astype(np.float32)
            scores[2] = np.nan
            scores.flags.writeable = False
            self.check(scores[:, ::-1], rng.random(1027) < .25)

    def test_invalid(self):
        scores = np.zeros((2, 3), np.float32)
        rel = np.array([True, False, False])
        for s, r in ((scores[:1], rel), (scores.astype(float), rel), (scores, rel[:1]),
                     (scores, rel.astype(int)), (scores, rel[:, None])):
            with self.assertRaises(ValueError):
                measure(s, r)
        for value in (np.nan, np.inf, -np.inf):
            scores[1, 0] = value
            with self.assertRaises(ValueError):
                measure(scores, rel)

    def test_synthetic_size(self):
        rng = np.random.default_rng(42)
        rel = rng.permutation(17100) < 684
        scores = rng.standard_normal((2, rel.size), dtype=np.float32)
        for s in (scores, scores.round(1)):
            self.check(s, rel)
            timings = []
            for _ in range(21):
                start = perf_counter()
                measure(s, rel)
                timings.append(1000 * (perf_counter() - start))
            print(f'synthetic N=17100 P=684 seed=42 rounded={s is not scores} '
                  f'median of 21 calls {np.median(timings):.3f} ms')


if __name__ == '__main__':
    unittest.main()
