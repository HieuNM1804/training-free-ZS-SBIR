from itertools import permutations

import torch

from tf_sbir.source_rank_intervention import contrasts, positions, swap_rank


def test_all_moves_across_partial_and_full_cutoffs():
    orders = list(permutations(range(5)))
    idx = torch.tensor(orders)
    values = torch.zeros(len(orders), 5)
    values.scatter_(1, idx, torch.arange(5).float().neg()[None].expand(len(idx), -1)/5.)
    for k in range(1, 6):
        for source in (0, 3):
            src = torch.full((len(orders),), source)
            actual, old = positions(values, src, k)
            for destination in range(min(5, k+1)):
                got = swap_rank(actual, old, torch.full_like(old, destination))
                alt = []
                for seq in orders:
                    x = [j for j in seq if j != source]
                    x.insert(destination, source)
                    alt.append(x[:k])
                torch.testing.assert_close(got[:, :k], torch.tensor(alt))


def test_shapley_order_identity_and_inert_source_moves():
    x = torch.tensor([[.9, .8, .3, .2, .1], [.2, .8, .2, .1, .1]])
    y = torch.tensor([[.7, .8, .3, .2, .1], [.6, .1, .7, .8, .2]])
    gallery = torch.tensor([1, 0, 1, 1, 0])
    src = torch.tensor([0, 4])
    for k in (2, 3, 5):
        a, b, c, d = contrasts(x, y, src, gallery[src], gallery, k).T
        torch.testing.assert_close(.5*(b-a+d-c)+.5*(c-a+d-b), d-a)
        torch.testing.assert_close(a[0], c[0])
        torch.testing.assert_close(b[0], d[0])
        if k == 2:
            torch.testing.assert_close(a[1], b[1])
            torch.testing.assert_close(d[1], c[1])
