import torch
from torch.nn import functional as F

from tf_sbir.lexical_key_response import logits, tilt, transport, KEYS


def test_zero_sites_same_head_masses_and_minimal_kl_tilt():
    torch.manual_seed(42)
    base = torch.randn(5, 3, 9, dtype=torch.double).flatten(1).softmax(1).view(5, 3, 9)
    base[:, 0] = 0.
    base[:, :, 2] = 0.
    base = base/base.sum((1, 2), keepdim=True)
    field = torch.randn_like(base)
    target = tilt(base, field)
    torch.testing.assert_close(target.sum(2), base.sum(2))
    torch.testing.assert_close(target, tilt(base, field+torch.randn(5, 3, 1)))
    torch.testing.assert_close(tilt(target, -field), base)
    alt = tilt(base, torch.randn_like(base))
    def kl(x, y):
        return (x*(x.clamp_min(1e-30).log()-y.clamp_min(1e-30).log())).sum((1, 2))
    def objective(x):
        return kl(x, base)-(x*field).sum((1, 2))
    torch.testing.assert_close(objective(alt)-objective(target), kl(alt, target))


def test_replay_mean_conservation_and_arbitrary_batch_size():
    torch.manual_seed(42)
    q, k = torch.randn(4, 3, 7), torch.randn(4, 3, 12, 7)
    bank = torch.randn(3, 7), torch.randn(3, 11, 7)
    start = torch.randn(3, 7)
    r, fields = logits(q, k, bank, start)
    native = F.normalize(torch.randn(4, 13))
    prior = torch.randn(4, 17).softmax(1)
    mass = torch.randn(4, 11).softmax(1)
    values = torch.randn(4, 11, 13)
    words = F.normalize(torch.randn(17, 13))
    args = (native, native, prior, mass, torch.rand(4, 1), values)
    outputs, stats, err = transport(*args, words, r, fields)
    assert err.max() < 1e-6 and tuple(outputs) == KEYS
    assert stats[:, 1, 0].min() > 0 and stats[:, -1, 4].min() > 0
    solo = transport(*(x[:1] for x in args), words, *logits(q[:1], k[:1], bank, start))[0]
    for name in KEYS:
        torch.testing.assert_close(outputs[name][:1], solo[name], atol=1e-5, rtol=1e-5)
    no_shift = transport(*args, words, *logits(q, k, bank, bank[0]))[0]
    torch.testing.assert_close(no_shift["native"], no_shift["response"])
