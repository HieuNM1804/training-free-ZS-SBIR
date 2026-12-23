"""Independent sketch 2-DPP marginals for frozen, single-bank Z."""
import torch as t

MODES = ('Z', 'diverse', 'id_only', 'shuffled')


@t.inference_mode()
def marginal(p, words, mode='diverse', tile=1024, seed=42):
    """Return the law of a uniformly chosen member of a size-two set."""
    if mode not in MODES or tile < 1 or words.size(0) != p.size(1):
        raise ValueError('Check mode, tile, or text bank size')
    if mode == 'Z':
        return p
    if mode == 'shuffled':
        gen = t.Generator(device='cpu').manual_seed(seed)
        words = words[t.randperm(len(words), generator=gen).to(words.device)]
    result = t.empty_like(p)
    for i in range(0, len(words), tile):
        sl = slice(i, i + tile)
        if mode == 'id_only':
            d = p.new_ones((len(words[sl]), len(words)))
        else:
            d = (words[sl] @ words.T).square_().neg_().add_(1).clamp_min_(0)
        d[:, sl].fill_diagonal_(0)
        # Explicit off-diagonal sum avoids cancellation for near-one-hot p.
        result[:, sl] = p[:, sl] * (p @ d.T)
        del d
    mass = result.sum(1, keepdim=True)
    if not (mass.isfinite() & (mass > 0)).all():
        raise ValueError('Undefined 2-DPP, check input support and text rank')
    return result.div_(mass)


@t.inference_mode()
def prepare(q, g, T, mode='diverse', tile=1024, seed=42):
    """Unit CLS tensors and normalized role_zsingle.text_bank on one device."""
    if T.shape != (2, 32875, 512) or q.shape[1:] != g.shape[1:] or q.size(1) != 512:
        raise ValueError('Expected single-bank Z and [N,512] CLS rows')
    if any(x.dtype != t.float32 for x in (q, g, T)):
        raise TypeError('Expected float32 for Z replay')
    p = (100 * (q @ T[0].T)).softmax(-1)
    Q = marginal(p, T[0], mode, tile, seed)
    del p
    G = (100 * (g @ T[1].T)).softmax(-1)
    return Q, G


@t.inference_mode()
def blocks(Q, G, batch=64):
    """Yields (first query index, CPU scores) for role_energyclamp.assess."""
    for i in range(0, len(Q), batch):
        yield i, (Q[i:i+batch] @ G.T).cpu()


def score_blocks(q, g, T, mode='diverse', tile=1024, seed=42):
    return blocks(*prepare(q, g, T, mode, tile, seed))
