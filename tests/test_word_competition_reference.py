import itertools

import torch

from tf_sbir.word_competition_reference import exposure, expectation


def test_exact_pair_replay_and_expected_score():
    p = torch.tensor([[.7, .2, .1], [.03, .66, .31]], dtype=torch.double)
    y = torch.tensor([[.8, .1, .1], [.2, .55, .25], [.1, .1, .8],
                      [.2, .55, .25], [.2, .5, .3], [.02, .89, .09]], dtype=torch.double)
    g = torch.tensor([[.4, .65, .9, .65, -.1, .4], [.77, .6, .8, .6, .55, 0.]], dtype=torch.double)
    risk, totals = exposure(p, y, g, tile=2)
    assert totals["pivotal"].sum() > 0 and totals["confirm"].sum() > 0
    for h in range(len(p)):
        r, f = p[h], g[h]
        s = f * (y @ r)
        tally = {k: torch.zeros_like(r) for k in totals}
        for i in range(len(y)):
            if f[i] > 0:
                tally["frequency"][(y[i]*r).argmax()] += 1
        for i, j in itertools.permutations(range(len(y)), 2):
            if not (s[i] > s[j] and f[i] > 0 and f[j] > 0 and f[i] != f[j]):
                continue
            k = (y[i] * r).argmax()
            word, flip = ("reverse", "pivotal") if f[i] < f[j] else ("agree", "confirm")
            tally[word][k] += 1
            tmp = r.clone()
            tmp[k] = 0
            if f[i] * (tmp @ y[i]) < f[j] * (tmp @ y[j]):
                tally[flip][k] += 1
        for key, counts in tally.items():
            assert totals[key][h] == counts.sum()
            if key in risk:
                denom = {"pivotal": "reverse", "confirm": "agree"}.get(key, key)
                torch.testing.assert_close(risk[key][h], counts / tally[denom].sum().clamp_min(1))
        v = risk["pivotal"][h]
        expected = (1 - v.sum()) * s
        for k in range(len(r)):
            tmp = r.clone()
            tmp[k] = 0
            expected += v[k] * (f * (y @ tmp))
        torch.testing.assert_close(expected, f * (y @ expectation(r, v)))


def test_abstention_independence_and_reference_permutation():
    gen = torch.Generator().manual_seed(42)
    p = torch.rand(5, 13, generator=gen)
    y = torch.rand(39, 13, generator=gen)
    g = torch.rand(5, 39, generator=gen)
    g[0] = -1.
    g[1] = .4
    r, totals = exposure(p, y, g)
    assert not r["pivotal"][:2].any()
    torch.testing.assert_close(expectation(p, r["pivotal"])[:2], p[:2])
    order = torch.randperm(len(y), generator=gen)
    for i in range(len(p)):
        single, stats = exposure(p[i:i+1], y[order], g[i:i+1, order], tile=7)
        for k in single:
            torch.testing.assert_close(single[k][0], r[k][i])
        for k in stats:
            assert stats[k][0] == totals[k][i]
