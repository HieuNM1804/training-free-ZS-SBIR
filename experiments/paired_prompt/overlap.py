"""Per-image overlap across the two fixed CLIP prompts, with a matched null."""
import torch as t

MODES = ('Z', 'overlap', 'geometric', 'shuffle', 'query', 'photo')

def read(x, own, other, mode):
    a = (100 * (x @ own.T)).log_softmax(1)
    if mode == 'Z':
        return a.exp()
    b = (100 * (x @ other.T)).log_softmax(1)
    mid = (a + b) / 2
    if mode == 'geometric':
        return mid.softmax(1)
    # log harmonic mean = mid - log cosh((a-b)/2)
    penalty = t.logaddexp(a, b) - mid
    if mode == 'shuffle':
        rng = t.Generator().manual_seed(42)
        penalty = penalty[:, t.randperm(a.size(1), generator=rng).to(a.device)]
    elif mode != 'overlap':
        raise ValueError(mode)
    return (mid - penalty).softmax(1)

@t.inference_mode()
def prepare(q, g, T, mode):
    if mode not in MODES:
        raise ValueError(mode)
    def descriptors(images, side):
        m = mode
        if mode in ('query', 'photo'):
            m = 'overlap' if side == int(mode == 'photo') else 'Z'
        if m == 'Z':
            return (100 * (images @ T[side].T)).softmax(1)
        return t.cat([read(batch, T[side], T[1-side], m) for batch in images.split(256)])
    return descriptors(q, 0), descriptors(g, 1)
