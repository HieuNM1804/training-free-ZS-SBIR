"""Analytic cases and numerical invariance under additive row/column effects."""
import torch as t
from .role_addresspair import check_class


def test():
    gen = t.Generator().manual_seed(42)
    counts = t.randint(1, 8, (100,), generator=gen)
    k = t.repeat_interleave(t.arange(100), counts)
    k = k[t.randperm(len(k), generator=gen)]
    eye = t.eye(100, dtype=t.double)[k]
    columns = (3 * t.arange(100, dtype=t.double))[None, :]
    rows = t.randn(len(k), 1, generator=gen, dtype=t.double)
    for direction in [1, -1]:
        direct = check_class(eye * direction, k)
        success = (1 + direction) / 2
        t.testing.assert_close(direct, t.tensor([success, 0, 1-success, success, success,
                                                  direction*99**.5], dtype=t.double))
        biased = check_class(eye * direction + columns + rows, k)
        t.testing.assert_close(biased[:3], t.tensor([.5, 1, 0], dtype=t.double))
        t.testing.assert_close(biased[3:], direct[3:])
    # Tied decisions have probability one half, with independent tie breaking.
    tied = eye.clone()
    tied[k < 50] = 0
    ties = check_class(tied, k)
    t.testing.assert_close(ties[0], t.tensor(.75, dtype=t.double))
    t.testing.assert_close(ties[3], t.tensor(1 - .5*50*49/9900, dtype=t.double))
    s = t.randn(len(k), 100, generator=gen, dtype=t.double)
    t.testing.assert_close(check_class(s, k)[3:], check_class(s + columns + rows, k)[3:])
    t.testing.assert_close(check_class(s, k), check_class(s.repeat(2, 1), k.repeat(2)))
    print('Pair assignment, held-out centering, unequal counts, ties and additive biases OK')


if __name__ == '__main__':
    test()
