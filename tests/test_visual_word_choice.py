from itertools import product

import torch

from tf_sbir.visual_word_choice import choice, reference, outcomes


def test_winner_equals_enumeration_with_duplicated_photos_and_tied_scores():
    torch.manual_seed(42)
    y = torch.randn(5, 4, dtype=torch.double).softmax(1)
    y[4] = y[0]
    p = torch.randn(3, 4, dtype=torch.double).softmax(1)
    s = torch.tensor([[0, 2, 1, 2, 0], [3, 3, 3, 3, 3], [0, 2, 1, 3, 0]], dtype=torch.double)
    r = reference(y)
    selected, _ = choice(p, r, s)
    hand = torch.zeros_like(p)
    for w, v, i, j in product(range(4), range(4), range(5), range(5)):
        weight = p[:, w]*p[:, v]*r[i, w]*r[j, v]
        result = (s[:, i]>s[:, j]).double()+.5*(s[:, i]==s[:, j])
        hand[:, w] += weight*result
        hand[:, v] += weight*(1-result)
    torch.testing.assert_close(selected, hand)
    torch.testing.assert_close(selected[1], p[1])
    torch.testing.assert_close(choice(p, r, 7*s+1)[0], selected)


def test_mass_conservation_bounds_sign_and_no_query_interactions():
    torch.manual_seed(42)
    y, p = torch.randn(31, 17).softmax(1), torch.randn(4, 17).softmax(1)
    visual, text = torch.randn(2, 4, 31)
    out, probs, stats, distance, error = outcomes(p, y, visual, text)
    assert error.max() < 1e-10 and (distance >= 0).all()
    torch.testing.assert_close(out["visual"]+out["loser"], 2*p)
    torch.testing.assert_close(out["visual"], (2*probs*p).float())
    single = outcomes(p[:1], y, visual[:1], text[:1])[0]
    for key in out:
        torch.testing.assert_close(out[key][:1], single[key])
    y[:, 0] = 0.
    assert outcomes(p, y, visual, text)[-1].max() < 1e-10
